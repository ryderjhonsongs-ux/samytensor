#include "samytensor.h"
#include <math.h>
#include <string.h>

void st_scalar_matmul(const float *A, const float *B, float *C,
                      int M, int N, int K, int transA, int transB, int accum) {
    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    if (!transA && !transB) {
        for (int i = 0; i < M; i++) {
            float *c_row = C + (size_t)i * (size_t)N;
            for (int k = 0; k < K; k++) {
                float a_ik = A[(size_t)i * (size_t)K + (size_t)k];
                const float *b_row = B + (size_t)k * (size_t)N;
                for (int j = 0; j < N; j++) c_row[j] += a_ik * b_row[j];
            }
        }
    } else if (!transA && transB) {
        for (int i = 0; i < M; i++) {
            const float *a_row = A + (size_t)i * (size_t)K;
            for (int j = 0; j < N; j++) {
                const float *b_row = B + (size_t)j * (size_t)K;
                float sum = 0.0f;
                for (int k = 0; k < K; k++) sum += a_row[k] * b_row[k];
                C[(size_t)i * (size_t)N + (size_t)j] += sum;
            }
        }
    } else if (transA && !transB) {
        for (int k = 0; k < K; k++) {
            const float *a_row = A + (size_t)k * (size_t)M;
            const float *b_row = B + (size_t)k * (size_t)N;
            for (int i = 0; i < M; i++) {
                float a_ki = a_row[i];
                float *c_row = C + (size_t)i * (size_t)N;
                for (int j = 0; j < N; j++) c_row[j] += a_ki * b_row[j];
            }
        }
    } else {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[(size_t)k * (size_t)M + (size_t)i] *
                           B[(size_t)j * (size_t)K + (size_t)k];
                }
                C[(size_t)i * (size_t)N + (size_t)j] += sum;
            }
        }
    }
}

void st_scalar_add(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] + b[i];
}

void st_scalar_add_bias(const float *a, const float *bias, float *out, int M, int N) {
    for (int i = 0; i < M; i++) {
        const float *ar = a + (size_t)i * (size_t)N;
        float *orow = out + (size_t)i * (size_t)N;
        for (int j = 0; j < N; j++) orow[j] = ar[j] + bias[j];
    }
}

void st_scalar_mul(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i];
}

void st_scalar_relu(const float *a, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] > 0.0f ? a[i] : 0.0f;
}

void st_scalar_relu_bwd(const float *a, const float *dout, float *da, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] > 0.0f) da[i] += dout[i];
    }
}

void st_scalar_tanh(const float *a, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = tanhf(a[i]);
}

void st_scalar_tanh_bwd(const float *y, const float *dout, float *da, size_t n) {
    for (size_t i = 0; i < n; i++) da[i] += dout[i] * (1.0f - y[i] * y[i]);
}

void st_scalar_sigmoid(const float *a, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float x = a[i];
        out[i] = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x)))
                             : (expf(x) / (1.0f + expf(x)));
    }
}

void st_scalar_sigmoid_bwd(const float *y, const float *dout, float *da, size_t n) {
    for (size_t i = 0; i < n; i++) da[i] += dout[i] * y[i] * (1.0f - y[i]);
}

void st_scalar_softmax_row(const float *a, float *out, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *ar = a + (size_t)r * (size_t)cols;
        float *orow = out + (size_t)r * (size_t)cols;
        float max_v = ar[0];
        for (int c = 1; c < cols; c++) if (ar[c] > max_v) max_v = ar[c];
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            float e = expf(ar[c] - max_v);
            orow[c] = e;
            sum += e;
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int c = 0; c < cols; c++) orow[c] *= inv;
    }
}

void st_scalar_softmax_bwd(const float *y, const float *dout, float *da, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *yr = y + (size_t)r * (size_t)cols;
        const float *dr = dout + (size_t)r * (size_t)cols;
        float *ar = da + (size_t)r * (size_t)cols;
        float dot = 0.0f;
        for (int c = 0; c < cols; c++) dot += yr[c] * dr[c];
        for (int c = 0; c < cols; c++) ar[c] += yr[c] * (dr[c] - dot);
    }
}

void st_scalar_sgd(float *p, const float *g, float lr, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] -= lr * g[i];
}
#if defined(ST_FORCE_SCALAR_FALLBACK) || !(defined(__ARM_NEON__) || defined(__ARM_NEON) || defined(__aarch64__))
#include <stddef.h>

const char *st_backend_name(void) { return "Scalar C11 (fallback)"; }
int st_has_neon(void) { return 0; }
int st_has_fma(void) { return 0; }

void st_fast_matmul(const float *A, const float *B, float *C,
                    int M, int N, int K, int transA, int transB, int accum) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = accum ? C[i * N + j] : 0.0f;
            for (int k = 0; k < K; ++k) {
                float a_val = transA ? A[k * M + i] : A[i * K + k];
                float b_val = transB ? B[j * K + k] : B[k * N + j];
                acc += a_val * b_val;
            }
            C[i * N + j] = acc;
        }
    }
}

void st_fast_add(const float *a, const float *b, float *out, size_t n) { st_scalar_add(a, b, out, n); }
void st_fast_add_bias(const float *a, const float *bias, float *out, int M, int N) { st_scalar_add_bias(a, bias, out, M, N); }
void st_fast_mul(const float *a, const float *b, float *out, size_t n) { st_scalar_mul(a, b, out, n); }
void st_fast_relu(const float *a, float *out, size_t n) { st_scalar_relu(a, out, n); }
void st_fast_relu_bwd(const float *a, const float *dout, float *da, size_t n) { st_scalar_relu_bwd(a, dout, da, n); }
void st_fast_sgd(float *p, const float *g, float lr, size_t n) { st_scalar_sgd(p, g, lr, n); }
void st_fast_tanh(const float *a, float *out, size_t n) { st_scalar_tanh(a, out, n); }
void st_fast_tanh_bwd(const float *y, const float *dout, float *da, size_t n) { st_scalar_tanh_bwd(y, dout, da, n); }
void st_fast_sigmoid(const float *a, float *out, size_t n) { st_scalar_sigmoid(a, out, n); }
void st_fast_sigmoid_bwd(const float *y, const float *dout, float *da, size_t n) { st_scalar_sigmoid_bwd(y, dout, da, n); }
void st_fast_softmax_row(const float *a, float *out, int rows, int cols) { st_scalar_softmax_row(a, out, rows, cols); }
void st_fast_softmax_bwd(const float *y, const float *dout, float *da, int rows, int cols) { st_scalar_softmax_bwd(y, dout, da, rows, cols); }
#endif
