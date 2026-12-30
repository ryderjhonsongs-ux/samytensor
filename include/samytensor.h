#ifndef SAMYTENSOR_H
#define SAMYTENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   used;
} ST_Arena;

ST_Arena *st_arena_create(size_t capacity_bytes);
void     *st_arena_alloc(ST_Arena *arena, size_t bytes, size_t align);
void      st_arena_reset(ST_Arena *arena);
void      st_arena_free(ST_Arena *arena);
size_t    st_arena_used(const ST_Arena *arena);
size_t    st_arena_cap(const ST_Arena *arena);

typedef struct {
    float  *data;
    float  *grad;
    int     ndim;
    int     rows;
    int     cols;
    size_t  size;
    int     requires_grad;
} ST_Tensor;

typedef enum {
    ST_OP_NONE = 0,
    ST_OP_ADD,
    ST_OP_ADD_BIAS,
    ST_OP_MUL,
    ST_OP_MATMUL,
    ST_OP_RELU,
    ST_OP_TANH,
    ST_OP_SIGMOID,
    ST_OP_SOFTMAX,
    ST_OP_MSE,
    ST_OP_CROSS_ENTROPY,
    ST_OP_SOFTMAX_CE,
    ST_OP_FILAS,
    ST_OP_NORMA,
    ST_OP_ESCALA,
    ST_OP_ATENCION
} ST_OpType;

typedef struct {
    ST_OpType  op;
    ST_Tensor *a;
    ST_Tensor *b;
    ST_Tensor *out;
    int        p1;
    int        p2;
} ST_TapeNode;

typedef struct {
    ST_Arena    *arena;
    ST_TapeNode *nodes;
    size_t       tape_len;
    size_t       tape_cap;
    uint32_t     rng_state;
} ST_Context;

typedef struct {
    size_t arena_used;
    size_t tape_len;
} ST_Mark;

ST_Context *st_ctx_create(size_t arena_bytes, size_t max_ops);
void        st_ctx_free(ST_Context *ctx);
ST_Mark     st_ctx_mark(const ST_Context *ctx);
void        st_ctx_rewind(ST_Context *ctx, ST_Mark mark);
void        st_ctx_seed(ST_Context *ctx, uint32_t seed);
size_t      st_ctx_arena_used(const ST_Context *ctx);
size_t      st_ctx_arena_cap(const ST_Context *ctx);
size_t      st_ctx_tape_len(const ST_Context *ctx);

ST_Tensor *st_tensor_zeros(ST_Context *ctx, int rows, int cols, int requires_grad);
ST_Tensor *st_tensor_from_data(ST_Context *ctx, const float *src, int rows, int cols, int requires_grad);
ST_Tensor *st_tensor_randn(ST_Context *ctx, int rows, int cols, float scale, int requires_grad);
void       st_tensor_fill(ST_Tensor *t, float val);
void       st_tensor_zero_grad(ST_Tensor *t);
void       st_tensor_copy_data(const ST_Tensor *t, float *dst);
void       st_tensor_copy_grad(const ST_Tensor *t, float *dst);
void       st_tensor_set_data(ST_Tensor *t, const float *src);

ST_Tensor *st_add(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b);
ST_Tensor *st_add_bias(ST_Context *ctx, ST_Tensor *a, ST_Tensor *bias);
ST_Tensor *st_mul(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b);
ST_Tensor *st_matmul(ST_Context *ctx, ST_Tensor *a, ST_Tensor *b);
ST_Tensor *st_relu(ST_Context *ctx, ST_Tensor *a);
ST_Tensor *st_tanh(ST_Context *ctx, ST_Tensor *a);
ST_Tensor *st_sigmoid(ST_Context *ctx, ST_Tensor *a);
ST_Tensor *st_softmax(ST_Context *ctx, ST_Tensor *a);
ST_Tensor *st_mse_loss(ST_Context *ctx, ST_Tensor *pred, ST_Tensor *target);
ST_Tensor *st_cross_entropy_loss(ST_Context *ctx, ST_Tensor *probs, ST_Tensor *target);

ST_Tensor *st_softmax_cross_entropy(ST_Context *ctx, ST_Tensor *logits, ST_Tensor *target);

ST_Tensor *st_filas(ST_Context *ctx, ST_Tensor *tabla, ST_Tensor *indices);
ST_Tensor *st_norma(ST_Context *ctx, ST_Tensor *a);
ST_Tensor *st_escalar_columnas(ST_Context *ctx, ST_Tensor *a, ST_Tensor *g);
ST_Tensor *st_atencion(ST_Context *ctx, ST_Tensor *qkv, int cabezas, int bloque);
ST_Tensor *st_matmul_i8(ST_Context *ctx, ST_Tensor *a, const int8_t *pesos,
                        const float *escalas, int k, int n);
int st_backward_transformer(ST_TapeNode *nodo);

int  st_backward(ST_Context *ctx, ST_Tensor *loss);
void st_sgd_step(ST_Tensor *param, float lr);

typedef struct {
    float  *m;
    float  *v;
    size_t  size;
    float   beta1;
    float   beta2;
    float   eps;
    float   weight_decay;
    int     step;
} ST_AdamW;

ST_AdamW *st_adamw_create(size_t size, float beta1, float beta2, float eps, float weight_decay);
void      st_adamw_free(ST_AdamW *opt);
void      st_adamw_step(ST_AdamW *opt, ST_Tensor *param, float lr);

const char *st_backend_name(void);
int         st_has_neon(void);
int         st_has_fma(void);

void st_scalar_matmul(const float *A, const float *B, float *C,
                      int M, int N, int K, int transA, int transB, int accum);
void st_scalar_add(const float *a, const float *b, float *out, size_t n);
void st_scalar_add_bias(const float *a, const float *bias, float *out, int M, int N);
void st_scalar_mul(const float *a, const float *b, float *out, size_t n);
void st_scalar_relu(const float *a, float *out, size_t n);
void st_scalar_relu_bwd(const float *a, const float *dout, float *da, size_t n);
void st_scalar_tanh(const float *a, float *out, size_t n);
void st_scalar_tanh_bwd(const float *y, const float *dout, float *da, size_t n);
void st_scalar_sigmoid(const float *a, float *out, size_t n);
void st_scalar_sigmoid_bwd(const float *y, const float *dout, float *da, size_t n);
void st_scalar_softmax_row(const float *a, float *out, int rows, int cols);
void st_scalar_softmax_bwd(const float *y, const float *dout, float *da, int rows, int cols);
void st_scalar_sgd(float *p, const float *g, float lr, size_t n);

void st_fast_matmul(const float *A, const float *B, float *C,
                    int M, int N, int K, int transA, int transB, int accum);
void st_fast_add(const float *a, const float *b, float *out, size_t n);
void st_fast_add_bias(const float *a, const float *bias, float *out, int M, int N);
void st_fast_mul(const float *a, const float *b, float *out, size_t n);
void st_fast_relu(const float *a, float *out, size_t n);
void st_fast_relu_bwd(const float *a, const float *dout, float *da, size_t n);
void st_fast_tanh(const float *a, float *out, size_t n);
void st_fast_tanh_bwd(const float *y, const float *dout, float *da, size_t n);
void st_fast_sigmoid(const float *a, float *out, size_t n);
void st_fast_sigmoid_bwd(const float *y, const float *dout, float *da, size_t n);
void st_fast_softmax_row(const float *a, float *out, int rows, int cols);
void st_fast_softmax_bwd(const float *y, const float *dout, float *da, int rows, int cols);
void st_fast_sgd(float *p, const float *g, float lr, size_t n);

#ifdef __cplusplus
}
#endif

#endif
