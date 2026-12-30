#include "samytensor.h"
#include <math.h>
#include <stdlib.h>

ST_Context *st_ctx_create(size_t arena_bytes, size_t max_ops) {
    if (arena_bytes == 0) arena_bytes = 2u * 1024u * 1024u;
    if (max_ops == 0) max_ops = 4096;

    ST_Context *ctx = (ST_Context *)malloc(sizeof(ST_Context));
    if (!ctx) return NULL;
    ctx->arena = st_arena_create(arena_bytes);
    if (!ctx->arena) { free(ctx); return NULL; }
    ctx->nodes = (ST_TapeNode *)malloc(max_ops * sizeof(ST_TapeNode));
    if (!ctx->nodes) { st_arena_free(ctx->arena); free(ctx); return NULL; }

    ctx->tape_len = 0;
    ctx->tape_cap = max_ops;
    ctx->rng_state = 0x1337BEEFu;
    return ctx;
}

void st_ctx_free(ST_Context *ctx) {
    if (!ctx) return;
    free(ctx->nodes);
    st_arena_free(ctx->arena);
    free(ctx);
}

ST_Mark st_ctx_mark(const ST_Context *ctx) {
    ST_Mark m = {0, 0};
    if (ctx) { m.arena_used = ctx->arena->used; m.tape_len = ctx->tape_len; }
    return m;
}

void st_ctx_rewind(ST_Context *ctx, ST_Mark mark) {
    if (!ctx) return;
    if (mark.arena_used <= ctx->arena->cap) ctx->arena->used = mark.arena_used;
    if (mark.tape_len <= ctx->tape_cap) ctx->tape_len = mark.tape_len;
}

void   st_ctx_seed(ST_Context *ctx, uint32_t seed) { if (ctx) ctx->rng_state = seed ? seed : 1u; }
size_t st_ctx_arena_used(const ST_Context *ctx) { return ctx ? st_arena_used(ctx->arena) : 0; }
size_t st_ctx_arena_cap(const ST_Context *ctx)  { return ctx ? st_arena_cap(ctx->arena) : 0; }
size_t st_ctx_tape_len(const ST_Context *ctx)   { return ctx ? ctx->tape_len : 0; }

static int tape_push(ST_Context *ctx, ST_OpType op, ST_Tensor *a, ST_Tensor *b, ST_Tensor *out) {
    if (ctx->tape_len >= ctx->tape_cap) return 0;
    ctx->nodes[ctx->tape_len++] = (ST_TapeNode){op, a, b, out, 0, 0};
    return 1;
}

ST_Tensor *st_add(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b) {
    if (!ctx || !a || !b || a->rows != b->rows || a->cols != b->cols) return NULL;
    int req = (a->requires_grad || b->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_add(a->data, b->data, out->data, out->size);
    if (req && !tape_push(ctx, ST_OP_ADD, a, b, out)) return NULL;
    return out;
}

ST_Tensor *st_add_bias(ST_Context *ctx, ST_Tensor *a, ST_Tensor *bias) {
    if (!ctx || !a || !bias || bias->rows != 1 || a->cols != bias->cols) return NULL;
    int req = (a->requires_grad || bias->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_add_bias(a->data, bias->data, out->data, a->rows, a->cols);
    if (req && !tape_push(ctx, ST_OP_ADD_BIAS, a, bias, out)) return NULL;
    return out;
}

ST_Tensor *st_mul(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b) {
    if (!ctx || !a || !b || a->rows != b->rows || a->cols != b->cols) return NULL;
    int req = (a->requires_grad || b->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_mul(a->data, b->data, out->data, out->size);
    if (req && !tape_push(ctx, ST_OP_MUL, a, b, out)) return NULL;
    return out;
}

ST_Tensor *st_matmul(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b) {
    if (!ctx || !a || !b || a->cols != b->rows) return NULL;
    int req = (a->requires_grad || b->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, b->cols, req);
    if (!out) return NULL;
    st_fast_matmul(a->data, b->data, out->data, a->rows, b->cols, a->cols, 0, 0, 0);
    if (req && !tape_push(ctx, ST_OP_MATMUL, a, b, out)) return NULL;
    return out;
}

ST_Tensor *st_relu(ST_Context *ctx, ST_Tensor *a) {
    if (!ctx || !a) return NULL;
    int req = a->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_relu(a->data, out->data, out->size);
    if (req && !tape_push(ctx, ST_OP_RELU, a, NULL, out)) return NULL;
    return out;
}

ST_Tensor *st_tanh(ST_Context *ctx, ST_Tensor *a) {
    if (!ctx || !a) return NULL;
    int req = a->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_tanh(a->data, out->data, out->size);
    if (req && !tape_push(ctx, ST_OP_TANH, a, NULL, out)) return NULL;
    return out;
}

ST_Tensor *st_sigmoid(ST_Context *ctx, ST_Tensor *a) {
    if (!ctx || !a) return NULL;
    int req = a->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_sigmoid(a->data, out->data, out->size);
    if (req && !tape_push(ctx, ST_OP_SIGMOID, a, NULL, out)) return NULL;
    return out;
}

ST_Tensor *st_softmax(ST_Context *ctx, ST_Tensor *a) {
    if (!ctx || !a) return NULL;
    int req = a->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, a->rows, a->cols, req);
    if (!out) return NULL;
    st_fast_softmax_row(a->data, out->data, a->rows, a->cols);
    if (req && !tape_push(ctx, ST_OP_SOFTMAX, a, NULL, out)) return NULL;
    return out;
}

ST_Tensor *st_mse_loss(ST_Context *ctx, ST_Tensor *pred, ST_Tensor *target) {
    if (!ctx || !pred || !target || pred->rows != target->rows || pred->cols != target->cols) return NULL;
    int req = (pred->requires_grad || target->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, 1, 1, req);
    if (!out) return NULL;
    float sum = 0.0f;
    for (size_t i = 0; i < pred->size; i++) {
        float d = pred->data[i] - target->data[i];
        sum += d * d;
    }
    out->data[0] = sum / (float)pred->size;
    if (req && !tape_push(ctx, ST_OP_MSE, pred, target, out)) return NULL;
    return out;
}

ST_Tensor *st_cross_entropy_loss(ST_Context *ctx, ST_Tensor *probs, ST_Tensor *target) {
    if (!ctx || !probs || !target || probs->rows != target->rows || probs->cols != target->cols) return NULL;
    int req = (probs->requires_grad || target->requires_grad) ? 1 : 0;
    ST_Tensor *out = st_tensor_zeros(ctx, 1, 1, req);
    if (!out) return NULL;
    const float eps = 1e-7f;
    float loss = 0.0f;
    for (size_t i = 0; i < probs->size; i++) {
        float p = probs->data[i];
        if (p < eps) p = eps;
        if (p > 1.0f - eps) p = 1.0f - eps;
        loss -= target->data[i] * logf(p);
    }
    out->data[0] = loss / (float)probs->rows;
    if (req && !tape_push(ctx, ST_OP_CROSS_ENTROPY, probs, target, out)) return NULL;
    return out;
}

/* Estable numericamente. Cada fila de target puede llevar un peso (REINFORCE). */
ST_Tensor *st_softmax_cross_entropy(ST_Context *ctx, ST_Tensor *logits, ST_Tensor *target) {
    if (!ctx || !logits || !target || logits->rows != target->rows || logits->cols != target->cols) return NULL;
    int req = logits->requires_grad;
    ST_Tensor *out = st_tensor_zeros(ctx, 1, 1, req);
    if (!out) return NULL;
    float loss = 0.0f;
    for (int r = 0; r < logits->rows; r++) {
        const float *x = logits->data + (size_t)r * (size_t)logits->cols;
        const float *t = target->data + (size_t)r * (size_t)logits->cols;
        float max = x[0], sum = 0.0f;
        for (int c = 1; c < logits->cols; c++) if (x[c] > max) max = x[c];
        for (int c = 0; c < logits->cols; c++) sum += expf(x[c] - max);
        float lse = max + logf(sum);
        for (int c = 0; c < logits->cols; c++) loss -= t[c] * (x[c] - lse);
    }
    out->data[0] = loss / (float)logits->rows;
    if (req && !tape_push(ctx, ST_OP_SOFTMAX_CE, logits, target, out)) return NULL;
    return out;
}

int st_backward(ST_Context *ctx, ST_Tensor *loss) {
    if (!ctx || !loss || !loss->grad || loss->size != 1) return -1;
    loss->grad[0] = 1.0f;

    for (size_t idx = ctx->tape_len; idx > 0; idx--) {
        ST_TapeNode *node = &ctx->nodes[idx - 1];
        ST_Tensor *a = node->a, *b = node->b, *out = node->out;
        if (!out->grad) continue;

        switch (node->op) {
        case ST_OP_ADD:
            if (a->requires_grad) for (size_t i = 0; i < out->size; i++) a->grad[i] += out->grad[i];
            if (b->requires_grad) for (size_t i = 0; i < out->size; i++) b->grad[i] += out->grad[i];
            break;
        case ST_OP_ADD_BIAS:
            if (a->requires_grad) for (size_t i = 0; i < out->size; i++) a->grad[i] += out->grad[i];
            if (b->requires_grad) {
                for (int i = 0; i < out->rows; i++) {
                    const float *gr = out->grad + (size_t)i * (size_t)out->cols;
                    for (int j = 0; j < out->cols; j++) b->grad[j] += gr[j];
                }
            }
            break;
        case ST_OP_MUL:
            if (a->requires_grad) for (size_t i = 0; i < out->size; i++) a->grad[i] += out->grad[i] * b->data[i];
            if (b->requires_grad) for (size_t i = 0; i < out->size; i++) b->grad[i] += out->grad[i] * a->data[i];
            break;
        case ST_OP_MATMUL:
            if (a->requires_grad) st_fast_matmul(out->grad, b->data, a->grad, a->rows, a->cols, b->cols, 0, 1, 1);
            if (b->requires_grad) st_fast_matmul(a->data, out->grad, b->grad, a->cols, b->cols, a->rows, 1, 0, 1);
            break;
        case ST_OP_RELU:
            if (a->requires_grad) st_fast_relu_bwd(a->data, out->grad, a->grad, out->size);
            break;
        case ST_OP_TANH:
            if (a->requires_grad) st_fast_tanh_bwd(out->data, out->grad, a->grad, out->size);
            break;
        case ST_OP_SIGMOID:
            if (a->requires_grad) st_fast_sigmoid_bwd(out->data, out->grad, a->grad, out->size);
            break;
        case ST_OP_SOFTMAX:
            if (a->requires_grad) st_fast_softmax_bwd(out->data, out->grad, a->grad, a->rows, a->cols);
            break;
        case ST_OP_MSE: {
            float scale = 2.0f * out->grad[0] / (float)a->size;
            if (a->requires_grad) for (size_t i = 0; i < a->size; i++) a->grad[i] += scale * (a->data[i] - b->data[i]);
            if (b->requires_grad) for (size_t i = 0; i < b->size; i++) b->grad[i] -= scale * (a->data[i] - b->data[i]);
            break;
        }
        case ST_OP_CROSS_ENTROPY: {
            const float eps = 1e-7f;
            float scale = out->grad[0] / (float)a->rows;
            if (a->requires_grad) {
                for (size_t i = 0; i < a->size; i++) {
                    float p = a->data[i];
                    if (p < eps) p = eps;
                    if (p > 1.0f - eps) p = 1.0f - eps;
                    a->grad[i] -= scale * (b->data[i] / p);
                }
            }
            break;
        }
        case ST_OP_SOFTMAX_CE: {
            float scale = out->grad[0] / (float)a->rows;
            for (int r = 0; r < a->rows; r++) {
                size_t o = (size_t)r * (size_t)a->cols;
                const float *x = a->data + o, *t = b->data + o;
                float max = x[0], sum = 0.0f, peso = 0.0f;
                for (int c = 1; c < a->cols; c++) if (x[c] > max) max = x[c];
                for (int c = 0; c < a->cols; c++) { sum += expf(x[c] - max); peso += t[c]; }
                for (int c = 0; c < a->cols; c++)
                    a->grad[o + c] += scale * (peso * expf(x[c] - max) / sum - t[c]);
            }
            break;
        }
        default:
            if (st_backward_transformer(node) != 0) return -1;
            break;
        }
    }
    return 0;
}

void st_sgd_step(ST_Tensor *param, float lr) {
    if (param && param->grad) st_fast_sgd(param->data, param->grad, lr, param->size);
}

ST_AdamW *st_adamw_create(size_t size, float beta1, float beta2, float eps, float weight_decay) {
    if (size == 0) return NULL;
    ST_AdamW *opt = (ST_AdamW *)calloc(1, sizeof(ST_AdamW));
    if (!opt) return NULL;
    opt->m = (float *)calloc(size, sizeof(float));
    opt->v = (float *)calloc(size, sizeof(float));
    if (!opt->m || !opt->v) {
        free(opt->m);
        free(opt->v);
        free(opt);
        return NULL;
    }
    opt->size = size;
    opt->beta1 = beta1;
    opt->beta2 = beta2;
    opt->eps = eps;
    opt->weight_decay = weight_decay;
    opt->step = 0;
    return opt;
}

void st_adamw_free(ST_AdamW *opt) {
    if (!opt) return;
    free(opt->m);
    free(opt->v);
    free(opt);
}

void st_adamw_step(ST_AdamW *opt, ST_Tensor *param, float lr) {
    if (!opt || !param || !param->grad || param->size != opt->size) return;
    opt->step += 1;
    float b1_pow = powf(opt->beta1, (float)opt->step);
    float b2_pow = powf(opt->beta2, (float)opt->step);
    float inv_bc1 = 1.0f / (1.0f - b1_pow);
    float inv_bc2 = 1.0f / (1.0f - b2_pow);

    for (size_t i = 0; i < param->size; i++) {
        float g = param->grad[i];
        opt->m[i] = opt->beta1 * opt->m[i] + (1.0f - opt->beta1) * g;
        opt->v[i] = opt->beta2 * opt->v[i] + (1.0f - opt->beta2) * g * g;
        float m_hat = opt->m[i] * inv_bc1;
        float v_hat = opt->v[i] * inv_bc2;
        if (opt->weight_decay != 0.0f) {
            param->data[i] -= lr * opt->weight_decay * param->data[i];
        }
        param->data[i] -= lr * m_hat / (sqrtf(v_hat) + opt->eps);
    }
}
