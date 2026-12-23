#include "samytensor.h"
#include <stdio.h>

int main(void) {
    printf("=== samytensor XOR | backend: %s ===\n", st_backend_name());
    ST_Context *ctx = st_ctx_create(64u * 1024u, 256);
    st_ctx_seed(ctx, 1234);

    float xd[8] = {0,0, 0,1, 1,0, 1,1}, yd[4] = {0, 1, 1, 0};
    ST_Tensor *x = st_tensor_from_data(ctx, xd, 4, 2, 0);
    ST_Tensor *y = st_tensor_from_data(ctx, yd, 4, 1, 0);
    ST_Tensor *W1 = st_tensor_randn(ctx, 2, 8, 0.8f, 1);
    ST_Tensor *b1 = st_tensor_zeros(ctx, 1, 8, 1);
    ST_Tensor *W2 = st_tensor_randn(ctx, 8, 1, 0.8f, 1);
    ST_Tensor *b2 = st_tensor_zeros(ctx, 1, 1, 1);

    ST_Mark m = st_ctx_mark(ctx);
    for (int ep = 1; ep <= 2500; ep++) {
        ST_Tensor *h = st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1));
        ST_Tensor *loss = st_mse_loss(ctx, st_add_bias(ctx, st_matmul(ctx, h, W2), b2), y);
        st_backward(ctx, loss);
        if (ep == 1 || ep % 500 == 0)
            printf("epoch %4d | loss = %.6f | arena = %zu / %zu B\n",
                   ep, loss->data[0], st_ctx_arena_used(ctx), st_ctx_arena_cap(ctx));
        st_sgd_step(W1, 0.08f); st_tensor_zero_grad(W1);
        st_sgd_step(b1, 0.08f); st_tensor_zero_grad(b1);
        st_sgd_step(W2, 0.08f); st_tensor_zero_grad(W2);
        st_sgd_step(b2, 0.08f); st_tensor_zero_grad(b2);
        st_ctx_rewind(ctx, m);
    }
    st_ctx_free(ctx);
    return 0;
}
