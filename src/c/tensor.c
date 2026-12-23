#include "samytensor.h"
#include <math.h>
#include <string.h>

static float rng_uniform01(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

static float rng_normal(uint32_t *state) {
    float u1 = rng_uniform01(state);
    float u2 = rng_uniform01(state);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

ST_Tensor *st_tensor_zeros(ST_Context *ctx, int rows, int cols, int requires_grad) {
    if (!ctx || rows <= 0 || cols <= 0) return NULL;
    size_t count = (size_t)rows * (size_t)cols;
    ST_Tensor *t = (ST_Tensor *)st_arena_alloc(ctx->arena, sizeof(ST_Tensor), 16);
    if (!t) return NULL;
    t->data = (float *)st_arena_alloc(ctx->arena, count * sizeof(float), 16);
    if (!t->data) return NULL;
    if (requires_grad) {
        t->grad = (float *)st_arena_alloc(ctx->arena, count * sizeof(float), 16);
        if (!t->grad) return NULL;
    } else {
        t->grad = NULL;
    }
    t->ndim = (rows == 1) ? 1 : 2;
    t->rows = rows;
    t->cols = cols;
    t->size = count;
    t->requires_grad = requires_grad ? 1 : 0;
    return t;
}

ST_Tensor *st_tensor_from_data(ST_Context *ctx, const float *src, int rows, int cols, int requires_grad) {
    ST_Tensor *t = st_tensor_zeros(ctx, rows, cols, requires_grad);
    if (t && src) memcpy(t->data, src, t->size * sizeof(float));
    return t;
}

ST_Tensor *st_tensor_randn(ST_Context *ctx, int rows, int cols, float scale, int requires_grad) {
    ST_Tensor *t = st_tensor_zeros(ctx, rows, cols, requires_grad);
    if (!t) return NULL;
    for (size_t i = 0; i < t->size; i++) t->data[i] = rng_normal(&ctx->rng_state) * scale;
    return t;
}

void st_tensor_fill(ST_Tensor *t, float val) {
    if (!t) return;
    for (size_t i = 0; i < t->size; i++) t->data[i] = val;
}

void st_tensor_zero_grad(ST_Tensor *t) {
    if (t && t->grad) memset(t->grad, 0, t->size * sizeof(float));
}

void st_tensor_copy_data(const ST_Tensor *t, float *dst) {
    if (t && dst) memcpy(dst, t->data, t->size * sizeof(float));
}

void st_tensor_copy_grad(const ST_Tensor *t, float *dst) {
    if (t && t->grad && dst) memcpy(dst, t->grad, t->size * sizeof(float));
}

void st_tensor_set_data(ST_Tensor *t, const float *src) {
    if (t && src) memcpy(t->data, src, t->size * sizeof(float));
}
