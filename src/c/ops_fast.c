#define _POSIX_C_SOURCE 200809L
#include "samytensor.h"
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
