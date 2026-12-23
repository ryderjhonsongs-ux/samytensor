#define _POSIX_C_SOURCE 200809L
#include "samytensor.h"
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>

static inline float32x4_t st_fmaq_f32(float32x4_t acc, float32x4_t b, float32x4_t a) {
#if defined(__ARM_FEATURE_FMA)
    return vfmaq_f32(acc, b, a);
#else
    return vmlaq_f32(acc, b, a);
#endif
}

static inline float st_hadd_f32(float32x4_t v) {
    float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
}
#endif

const char *st_backend_name(void) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    return "ARMv7 NEON+VFPv4 (FMA) BLIS-4x8";
#elif defined(__ARM_NEON)
    return "ARMv7 NEON BLIS-4x8";
#else
    return "Scalar C11 (BLIS-pack check)";
#endif
}

int st_has_neon(void) {
#if defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int st_has_fma(void) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

#define ST_MR 4
#define ST_NR 8
#define ST_MC 64
#define ST_NC 128
#define ST_KC 64

static void pack_a_panel(const float *A, int lda, int mc, int kc, float *pa) {
    int i = 0;
    for (; i + ST_MR <= mc; i += ST_MR) {
        const float *a0 = A + (size_t)(i + 0) * (size_t)lda;
        const float *a1 = A + (size_t)(i + 1) * (size_t)lda;
        const float *a2 = A + (size_t)(i + 2) * (size_t)lda;
        const float *a3 = A + (size_t)(i + 3) * (size_t)lda;
        for (int k = 0; k < kc; k++) {
            pa[0] = a0[k]; pa[1] = a1[k]; pa[2] = a2[k]; pa[3] = a3[k];
            pa += ST_MR;
        }
    }
    if (i < mc) {
        int rem = mc - i;
        for (int k = 0; k < kc; k++) {
            int r = 0;
            for (; r < rem; r++) pa[r] = A[(size_t)(i + r) * (size_t)lda + (size_t)k];
            for (; r < ST_MR; r++) pa[r] = 0.0f;
            pa += ST_MR;
        }
    }
}

static void pack_b_panel(const float *B, int ldb, int kc, int nc, float *pb) {
    int j = 0;
    for (; j + ST_NR <= nc; j += ST_NR) {
        for (int k = 0; k < kc; k++) {
            memcpy(pb, B + (size_t)k * (size_t)ldb + (size_t)j, ST_NR * sizeof(float));
            pb += ST_NR;
        }
    }
    if (j < nc) {
        int rem = nc - j;
        for (int k = 0; k < kc; k++) {
            const float *src = B + (size_t)k * (size_t)ldb + (size_t)j;
            memcpy(pb, src, (size_t)rem * sizeof(float));
            memset(pb + rem, 0, (size_t)(ST_NR - rem) * sizeof(float));
            pb += ST_NR;
        }
    }
}

#if defined(__ARM_NEON)
static void ukernel_4x8(int kc, const float *pa, const float *pb, float *C, int ldc) {
    float *c0 = C, *c1 = C + ldc, *c2 = C + 2 * ldc, *c3 = C + 3 * ldc;

    float32x4_t c00 = vld1q_f32(c0),     c01 = vld1q_f32(c0 + 4);
    float32x4_t c10 = vld1q_f32(c1),     c11 = vld1q_f32(c1 + 4);
    float32x4_t c20 = vld1q_f32(c2),     c21 = vld1q_f32(c2 + 4);
    float32x4_t c30 = vld1q_f32(c3),     c31 = vld1q_f32(c3 + 4);

    for (int k = 0; k < kc; k++) {
        float32x4_t vb0 = vld1q_f32(pb);
        float32x4_t vb1 = vld1q_f32(pb + 4);
        float32x4_t va;

        va = vdupq_n_f32(pa[0]);
        c00 = st_fmaq_f32(c00, vb0, va); c01 = st_fmaq_f32(c01, vb1, va);
        va = vdupq_n_f32(pa[1]);
        c10 = st_fmaq_f32(c10, vb0, va); c11 = st_fmaq_f32(c11, vb1, va);
        va = vdupq_n_f32(pa[2]);
        c20 = st_fmaq_f32(c20, vb0, va); c21 = st_fmaq_f32(c21, vb1, va);
        va = vdupq_n_f32(pa[3]);
        c30 = st_fmaq_f32(c30, vb0, va); c31 = st_fmaq_f32(c31, vb1, va);

        pa += ST_MR;
        pb += ST_NR;
    }

    vst1q_f32(c0, c00); vst1q_f32(c0 + 4, c01);
    vst1q_f32(c1, c10); vst1q_f32(c1 + 4, c11);
    vst1q_f32(c2, c20); vst1q_f32(c2 + 4, c21);
    vst1q_f32(c3, c30); vst1q_f32(c3 + 4, c31);
}
#endif

static void ukernel_edge(int mr, int nr, int kc, const float *pa, const float *pb,
                         float *C, int ldc) {
    float tile[ST_MR * ST_NR];
    for (int r = 0; r < mr; r++) {
        memcpy(tile + r * ST_NR, C + (size_t)r * (size_t)ldc, (size_t)nr * sizeof(float));
        for (int c = nr; c < ST_NR; c++) tile[r * ST_NR + c] = 0.0f;
    }
    for (int r = mr; r < ST_MR; r++) memset(tile + r * ST_NR, 0, ST_NR * sizeof(float));

#if defined(__ARM_NEON)
    ukernel_4x8(kc, pa, pb, tile, ST_NR);
#else
    for (int k = 0; k < kc; k++) {
        for (int r = 0; r < mr; r++) {
            float a = pa[r];
            float *tr = tile + r * ST_NR;
            for (int c = 0; c < nr; c++) tr[c] += a * pb[c];
        }
        pa += ST_MR; pb += ST_NR;
    }
#endif

    for (int r = 0; r < mr; r++) {
        memcpy(C + (size_t)r * (size_t)ldc, tile + r * ST_NR, (size_t)nr * sizeof(float));
    }
}

static float *get_pack_buf(size_t bytes, float **slot, size_t *cap) {
    if (*cap < bytes) {
        void *p = NULL;
        if (posix_memalign(&p, 16, bytes) != 0 || !p) return NULL;
        free(*slot);
        *slot = (float *)p;
        *cap  = bytes;
    }
    return *slot;
}

static float *st_pack_a = NULL, *st_pack_b = NULL;
static size_t st_cap_a = 0, st_cap_b = 0;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
#endif
static void st_neon_cleanup_pack_buffers(void) {
    free(st_pack_a);
    free(st_pack_b);
    st_pack_a = NULL;
    st_pack_b = NULL;
    st_cap_a = 0;
    st_cap_b = 0;
}

static void matmul_nn_blis(const float *A, const float *B, float *C,
                           int M, int N, int K, int accum) {
    if ((size_t)M * (size_t)N * (size_t)K < 1024u) {
        st_scalar_matmul(A, B, C, M, N, K, 0, 0, accum);
        return;
    }
    size_t need_a = (size_t)((ST_MC + ST_MR - 1) / ST_MR) * ST_MR * ST_KC * sizeof(float);
    size_t need_b = (size_t)((ST_NC + ST_NR - 1) / ST_NR) * ST_NR * ST_KC * sizeof(float);

    float *pa_buf = get_pack_buf(need_a, &st_pack_a, &st_cap_a);
    float *pb_buf = get_pack_buf(need_b, &st_pack_b, &st_cap_b);
    if (!pa_buf || !pb_buf) { st_scalar_matmul(A, B, C, M, N, K, 0, 0, accum); return; }

    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    for (int jc = 0; jc < N; jc += ST_NC) {
        int nc = (jc + ST_NC <= N) ? ST_NC : (N - jc);
        for (int pc = 0; pc < K; pc += ST_KC) {
            int kc = (pc + ST_KC <= K) ? ST_KC : (K - pc);
            pack_b_panel(B + (size_t)pc * (size_t)N + (size_t)jc, N, kc, nc, pb_buf);

            for (int ic = 0; ic < M; ic += ST_MC) {
                int mc = (ic + ST_MC <= M) ? ST_MC : (M - ic);
                pack_a_panel(A + (size_t)ic * (size_t)K + (size_t)pc, K, mc, kc, pa_buf);

                for (int jr = 0; jr < nc; jr += ST_NR) {
                    int nr = (jr + ST_NR <= nc) ? ST_NR : (nc - jr);
                    const float *pb = pb_buf + (size_t)(jr / ST_NR) * (size_t)kc * ST_NR;

                    for (int ir = 0; ir < mc; ir += ST_MR) {
                        int mr = (ir + ST_MR <= mc) ? ST_MR : (mc - ir);
                        const float *pa = pa_buf + (size_t)(ir / ST_MR) * (size_t)kc * ST_MR;
                        float *c_tile = C + (size_t)(ic + ir) * (size_t)N + (size_t)(jc + jr);
#if defined(__ARM_NEON)
                        if (mr == ST_MR && nr == ST_NR) ukernel_4x8(kc, pa, pb, c_tile, N);
                        else                            ukernel_edge(mr, nr, kc, pa, pb, c_tile, N);
#else
                        ukernel_edge(mr, nr, kc, pa, pb, c_tile, N);
#endif
                    }
                }
            }
        }
    }
}

#if defined(__ARM_NEON)
static void matmul_nt_neon(const float *A, const float *B, float *C,
                           int M, int N, int K, int accum) {
    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
    for (int i = 0; i < M; i++) {
        const float *a_row = A + (size_t)i * (size_t)K;
        for (int j = 0; j < N; j++) {
            const float *b_row = B + (size_t)j * (size_t)K;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) acc = st_fmaq_f32(acc, vld1q_f32(a_row + k), vld1q_f32(b_row + k));
            float sum = st_hadd_f32(acc);
            for (; k < K; k++) sum += a_row[k] * b_row[k];
            C[(size_t)i * (size_t)N + (size_t)j] += sum;
        }
    }
}

static void matmul_tn_neon(const float *A, const float *B, float *C,
                           int M, int N, int K, int accum) {
    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
    for (int k = 0; k < K; k++) {
        const float *a_row = A + (size_t)k * (size_t)M;
        const float *b_row = B + (size_t)k * (size_t)N;
        for (int i = 0; i < M; i++) {
            float a_ki = a_row[i];
            float32x4_t va = vdupq_n_f32(a_ki);
            float *c_row = C + (size_t)i * (size_t)N;
            int j = 0;
            for (; j + 4 <= N; j += 4) {
                vst1q_f32(c_row + j, st_fmaq_f32(vld1q_f32(c_row + j), vld1q_f32(b_row + j), va));
            }
            for (; j < N; j++) c_row[j] += a_ki * b_row[j];
        }
    }
}
#endif

void st_fast_matmul(const float *A, const float *B, float *C,
                    int M, int N, int K, int transA, int transB, int accum) {
    if (!transA && !transB) { matmul_nn_blis(A, B, C, M, N, K, accum); return; }
#if defined(__ARM_NEON)
    if (!transA && transB)  { matmul_nt_neon(A, B, C, M, N, K, accum); return; }
    if (transA && !transB)  { matmul_tn_neon(A, B, C, M, N, K, accum); return; }
#endif
    st_scalar_matmul(A, B, C, M, N, K, transA, transB, accum);
}

void st_fast_add(const float *a, const float *b, float *out, size_t n) {
#if defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) out[i] = a[i] + b[i];
#else
    st_scalar_add(a, b, out, n);
#endif
}

void st_fast_add_bias(const float *a, const float *bias, float *out, int M, int N) {
#if defined(__ARM_NEON)
    for (int i = 0; i < M; i++) {
        const float *ar = a + (size_t)i * (size_t)N;
        float *orow = out + (size_t)i * (size_t)N;
        int j = 0;
        for (; j + 4 <= N; j += 4) vst1q_f32(orow + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(bias + j)));
        for (; j < N; j++) orow[j] = ar[j] + bias[j];
    }
#else
    st_scalar_add_bias(a, bias, out, M, N);
#endif
}

void st_fast_mul(const float *a, const float *b, float *out, size_t n) {
#if defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) out[i] = a[i] * b[i];
#else
    st_scalar_mul(a, b, out, n);
#endif
}

void st_fast_relu(const float *a, float *out, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t zero = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmaxq_f32(vld1q_f32(a + i), zero));
    for (; i < n; i++) out[i] = a[i] > 0.0f ? a[i] : 0.0f;
#else
    st_scalar_relu(a, out, n);
#endif
}

void st_fast_relu_bwd(const float *a, const float *dout, float *da, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t zero = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32x4_t mask = vcgtq_f32(vld1q_f32(a + i), zero);
        float32x4_t g = vbslq_f32(mask, vld1q_f32(dout + i), zero);
        vst1q_f32(da + i, vaddq_f32(vld1q_f32(da + i), g));
    }
    for (; i < n; i++) { if (a[i] > 0.0f) da[i] += dout[i]; }
#else
    st_scalar_relu_bwd(a, dout, da, n);
#endif
}

void st_fast_sgd(float *p, const float *g, float lr, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t vlr = vdupq_n_f32(-lr);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(p + i, st_fmaq_f32(vld1q_f32(p + i), vld1q_f32(g + i), vlr));
    }
    for (; i < n; i++) p[i] -= lr * g[i];
#else
    st_scalar_sgd(p, g, lr, n);
#endif
}

void st_fast_tanh(const float *a, float *out, size_t n) {
    st_scalar_tanh(a, out, n);
}

void st_fast_tanh_bwd(const float *y, const float *dout, float *da, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t vone = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vy = vld1q_f32(y + i);
        float32x4_t vd = vld1q_f32(dout + i);
        float32x4_t va = vld1q_f32(da + i);
        float32x4_t y2 = vmulq_f32(vy, vy);
        float32x4_t deriv = vsubq_f32(vone, y2);
        vst1q_f32(da + i, st_fmaq_f32(va, vd, deriv));
    }
    for (; i < n; i++) da[i] += dout[i] * (1.0f - y[i] * y[i]);
#else
    st_scalar_tanh_bwd(y, dout, da, n);
#endif
}

void st_fast_sigmoid(const float *a, float *out, size_t n) {
    st_scalar_sigmoid(a, out, n);
}

void st_fast_sigmoid_bwd(const float *y, const float *dout, float *da, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t vone = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vy = vld1q_f32(y + i);
        float32x4_t vd = vld1q_f32(dout + i);
        float32x4_t va = vld1q_f32(da + i);
        float32x4_t deriv = vmulq_f32(vy, vsubq_f32(vone, vy));
        vst1q_f32(da + i, st_fmaq_f32(va, vd, deriv));
    }
    for (; i < n; i++) da[i] += dout[i] * y[i] * (1.0f - y[i]);
#else
    st_scalar_sigmoid_bwd(y, dout, da, n);
#endif
}

void st_fast_softmax_row(const float *a, float *out, int rows, int cols) {
    st_scalar_softmax_row(a, out, rows, cols);
}

void st_fast_softmax_bwd(const float *y, const float *dout, float *da, int rows, int cols) {
    st_scalar_softmax_bwd(y, dout, da, rows, cols);
}
