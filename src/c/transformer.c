/* Piezas para transformers (embedding, normalizacion, atencion causal) y
 * producto de matrices en int8. Todo sobre tensores de 2 dimensiones. */
#include "samytensor.h"
#include "hilos.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define ST_NEON_I8 1
#endif

static const float EPS_NORMA = 1e-5f;

static int apuntar(ST_Context *ctx, ST_OpType op, ST_Tensor *a, ST_Tensor *b,
                   ST_Tensor *out, int p1, int p2) {
    if (ctx->tape_len >= ctx->tape_cap) return 0;
    ctx->nodes[ctx->tape_len++] = (ST_TapeNode){op, a, b, out, p1, p2};
    return 1;
}

/* Elige filas de una tabla (embedding). indices: un tensor de 1 x n. */
ST_Tensor *st_filas(ST_Context *ctx, ST_Tensor *tabla, ST_Tensor *indices) {
    if (!ctx || !tabla || !indices) return NULL;
    int n = (int)indices->size, d = tabla->cols;
    for (int i = 0; i < n; i++) {
        float v = indices->data[i];
        if (!(v >= 0.0f && v < (float)tabla->rows)) return NULL;
    }
    ST_Tensor *out = st_tensor_zeros(ctx, n, d, tabla->requires_grad);
    if (!out) return NULL;
    for (int i = 0; i < n; i++)
        memcpy(out->data + (size_t)i * d, tabla->data + (size_t)indices->data[i] * d,
               (size_t)d * sizeof(float));
    if (tabla->requires_grad && !apuntar(ctx, ST_OP_FILAS, tabla, indices, out, 0, 0)) return NULL;
    return out;
}

static void media_y_escala(const float *x, int d, float *media, float *inv) {
    float m = 0.0f, v = 0.0f;
    for (int j = 0; j < d; j++) m += x[j];
    m /= (float)d;
    for (int j = 0; j < d; j++) v += (x[j] - m) * (x[j] - m);
    *media = m;
    *inv = 1.0f / sqrtf(v / (float)d + EPS_NORMA);
}

/* Normaliza cada fila (LayerNorm sin parametros) */
ST_Tensor *st_norma(ST_Context *ctx, ST_Tensor *a) {
    if (!ctx || !a) return NULL;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, a->requires_grad);
    if (!out) return NULL;
    for (int r = 0; r < a->rows; r++) {
        const float *x = a->data + (size_t)r * a->cols;
        float *y = out->data + (size_t)r * a->cols, m, inv;
        media_y_escala(x, a->cols, &m, &inv);
        for (int j = 0; j < a->cols; j++) y[j] = (x[j] - m) * inv;
    }
    if (a->requires_grad && !apuntar(ctx, ST_OP_NORMA, a, NULL, out, 0, 0)) return NULL;
    return out;
}

/* Multiplica cada columna por un peso (g es 1 x columnas) */
ST_Tensor *st_escalar_columnas(ST_Context *ctx, ST_Tensor *a, ST_Tensor *g) {
    if (!ctx || !a || !g || g->rows != 1 || g->cols != a->cols) return NULL;
    int req = a->requires_grad || g->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    for (size_t i = 0; i < a->size; i++) out->data[i] = a->data[i] * g->data[i % (size_t)a->cols];
    if (req && !apuntar(ctx, ST_OP_ESCALA, a, g, out, 0, 0)) return NULL;
    return out;
}

/* ---- Atencion causal ----
 * qkv: (secuencias*bloque) x (3*d). Cada fila lleva q, k y v seguidos. */
typedef struct {
    const float *qkv, *dout;
    float *out, *dqkv;
    int cabezas, bloque, d;
    int fallo;
} Atencion;

/* Probabilidades causales de una secuencia y una cabeza (bloque x bloque) */
static void probabilidades(const float *q, const float *k, int T, int paso, int hd, float *P) {
    float escala = 1.0f / sqrtf((float)hd);
    for (int i = 0; i < T; i++) {
        float *p = P + (size_t)i * T, max = -INFINITY, suma = 0.0f;
        for (int j = 0; j <= i; j++) {
            float s = 0.0f;
            for (int c = 0; c < hd; c++) s += q[(size_t)i * paso + c] * k[(size_t)j * paso + c];
            p[j] = s * escala;
            if (p[j] > max) max = p[j];
        }
        for (int j = 0; j <= i; j++) { p[j] = expf(p[j] - max); suma += p[j]; }
        for (int j = 0; j <= i; j++) p[j] /= suma;
        for (int j = i + 1; j < T; j++) p[j] = 0.0f;
    }
}

static void atencion_adelante(void *arg, int desde, int hasta) {
    Atencion *a = (Atencion *)arg;
    int T = a->bloque, d = a->d, hd = d / a->cabezas, paso = 3 * d;
    float *P = (float *)malloc((size_t)T * T * sizeof(float));
    if (!P) { a->fallo = 1; return; }
    for (int u = desde; u < hasta; u++) {          /* u = secuencia * cabezas + cabeza */
        int s = u / a->cabezas, h = u % a->cabezas;
        const float *base = a->qkv + (size_t)s * T * paso + h * hd;
        probabilidades(base, base + d, T, paso, hd, P);
        for (int i = 0; i < T; i++) {
            float *o = a->out + ((size_t)s * T + i) * d + h * hd;
            for (int j = 0; j <= i; j++) {
                const float *v = base + 2 * d + (size_t)j * paso;
                for (int c = 0; c < hd; c++) o[c] += P[(size_t)i * T + j] * v[c];
            }
        }
    }
    free(P);
}

static void atencion_atras(void *arg, int desde, int hasta) {
    Atencion *a = (Atencion *)arg;
    int T = a->bloque, d = a->d, hd = d / a->cabezas, paso = 3 * d;
    float escala = 1.0f / sqrtf((float)hd);
    float *P = (float *)malloc((size_t)T * T * sizeof(float));
    float *dP = (float *)malloc((size_t)T * sizeof(float));
    if (!P || !dP) { a->fallo = 1; free(P); free(dP); return; }
    for (int u = desde; u < hasta; u++) {
        int s = u / a->cabezas, h = u % a->cabezas;
        size_t ini = (size_t)s * T * paso + h * hd;
        const float *q = a->qkv + ini, *k = q + d, *v = q + 2 * d;
        float *dq = a->dqkv + ini, *dk = dq + d, *dv = dq + 2 * d;
        probabilidades(q, k, T, paso, hd, P);
        for (int i = 0; i < T; i++) {
            const float *go = a->dout + ((size_t)s * T + i) * d + h * hd;
            const float *p = P + (size_t)i * T;
            float medio = 0.0f;
            for (int j = 0; j <= i; j++) {
                float g = 0.0f;
                for (int c = 0; c < hd; c++) {
                    g += go[c] * v[(size_t)j * paso + c];
                    dv[(size_t)j * paso + c] += p[j] * go[c];
                }
                dP[j] = g;
                medio += g * p[j];
            }
            for (int j = 0; j <= i; j++) {
                float ds = p[j] * (dP[j] - medio) * escala;
                for (int c = 0; c < hd; c++) {
                    dq[(size_t)i * paso + c] += ds * k[(size_t)j * paso + c];
                    dk[(size_t)j * paso + c] += ds * q[(size_t)i * paso + c];
                }
            }
        }
    }
    free(P);
    free(dP);
}

ST_Tensor *st_atencion(ST_Context *ctx, ST_Tensor *qkv, int cabezas, int bloque) {
    if (!ctx || !qkv || cabezas < 1 || bloque < 1 || qkv->cols % 3 || qkv->rows % bloque) return NULL;
    int d = qkv->cols / 3;
    if (d % cabezas) return NULL;
    ST_Tensor *out = st_tensor_zeros(ctx, qkv->rows, d, qkv->requires_grad);
    if (!out) return NULL;
    Atencion a = {qkv->data, NULL, out->data, NULL, cabezas, bloque, d, 0};
    /* Si hay poco que calcular, despertar hilos cuesta mas que hacerlo */
    int trabajos = qkv->rows / bloque * cabezas;
    if ((double)qkv->rows * bloque * d < 100000.0) atencion_adelante(&a, 0, trabajos);
    else st_paralelo(trabajos, 1, atencion_adelante, &a);
    if (a.fallo) return NULL;
    if (qkv->requires_grad && !apuntar(ctx, ST_OP_ATENCION, qkv, NULL, out, cabezas, bloque)) return NULL;
    return out;
}

/* Gradientes de las operaciones de este archivo. 0 si todo fue bien. */
int st_backward_transformer(ST_TapeNode *n) {
    ST_Tensor *a = n->a, *b = n->b, *out = n->out;
    int cols = out->cols;
    switch (n->op) {
    case ST_OP_FILAS:
        for (int i = 0; i < out->rows; i++) {
            float *g = a->grad + (size_t)b->data[i] * cols;
            for (int j = 0; j < cols; j++) g[j] += out->grad[(size_t)i * cols + j];
        }
        break;
    case ST_OP_NORMA:
        for (int r = 0; r < a->rows; r++) {
            size_t o = (size_t)r * cols;
            const float *y = out->data + o, *gy = out->grad + o;
            float m, inv, mg = 0.0f, mgy = 0.0f;
            media_y_escala(a->data + o, cols, &m, &inv);
            for (int j = 0; j < cols; j++) { mg += gy[j]; mgy += gy[j] * y[j]; }
            mg /= (float)cols;
            mgy /= (float)cols;
            for (int j = 0; j < cols; j++) a->grad[o + j] += inv * (gy[j] - mg - y[j] * mgy);
        }
        break;
    case ST_OP_ESCALA:
        for (size_t i = 0; i < out->size; i++) {
            size_t j = i % (size_t)cols;
            if (a->requires_grad) a->grad[i] += out->grad[i] * b->data[j];
            if (b->requires_grad) b->grad[j] += out->grad[i] * a->data[i];
        }
        break;
    case ST_OP_ATENCION: {
        Atencion at = {a->data, out->grad, NULL, a->grad, n->p1, n->p2, cols, 0};
        st_paralelo(a->rows / n->p2 * n->p1, 1, atencion_atras, &at);
        if (at.fallo) return -1;
        break;
    }
    default:
        break;
    }
    return 0;
}

/* ---- int8 (solo para predecir) ----
 * pesos: N x K (ya transpuestos), con una escala por cada salida.
 * La entrada se cuantiza al vuelo, con una escala por fila. */
typedef struct {
    const float *a, *escalas;
    const int8_t *w;
    float *out;
    int N, K;
    int fallo;
} Int8;

static int32_t punto_i8(const int8_t *x, const int8_t *y, int n) {
    int32_t s = 0;
    int i = 0;
#ifdef ST_NEON_I8
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) {
        int8x16_t a = vld1q_s8(x + i), b = vld1q_s8(y + i);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
    }
    s = vgetq_lane_s32(acc, 0) + vgetq_lane_s32(acc, 1) + vgetq_lane_s32(acc, 2) + vgetq_lane_s32(acc, 3);
#endif
    for (; i < n; i++) s += (int32_t)x[i] * y[i];
    return s;
}

static void filas_i8(void *arg, int desde, int hasta) {
    Int8 *m = (Int8 *)arg;
    int8_t *q = (int8_t *)malloc((size_t)m->K);
    if (!q) { m->fallo = 1; return; }
    for (int i = desde; i < hasta; i++) {
        const float *x = m->a + (size_t)i * m->K;
        float max = 0.0f;
        for (int k = 0; k < m->K; k++) if (fabsf(x[k]) > max) max = fabsf(x[k]);
        float escala = max > 0.0f ? max / 127.0f : 1.0f, inv = 1.0f / escala;
        for (int k = 0; k < m->K; k++) q[k] = (int8_t)lrintf(x[k] * inv);
        for (int j = 0; j < m->N; j++)
            m->out[(size_t)i * m->N + j] =
                (float)punto_i8(q, m->w + (size_t)j * m->K, m->K) * escala * m->escalas[j];
    }
    free(q);
}

ST_Tensor *st_matmul_i8(ST_Context *ctx, ST_Tensor *a, const int8_t *pesos,
                        const float *escalas, int k, int n) {
    if (!ctx || !a || !pesos || !escalas || a->cols != k || n < 1) return NULL;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, n, 0);
    if (!out) return NULL;
    Int8 m = {a->data, escalas, pesos, out->data, n, k, 0};
    if ((double)a->rows * k * n < 2000000.0) filas_i8(&m, 0, a->rows);
    else st_paralelo(a->rows, 1, filas_i8, &m);
    return m.fallo ? NULL : out;
}
