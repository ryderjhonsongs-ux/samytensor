#include "samytensor.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

static void check_close(const char *name, const float *got, const float *ref, size_t n, float tol) {
    float max_err = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float err = fabsf(got[i] - ref[i]);
        if (err > max_err) max_err = err;
    }
    if (max_err > tol) { printf("[FAIL] %s (max_err = %g > %g)\n", name, max_err, tol); failures++; }
    else               { printf("[OK]   %s (max_err = %g)\n", name, max_err); }
}

static void fill_pattern(float *buf, size_t n, float offset) {
    for (size_t i = 0; i < n; i++) buf[i] = sinf((float)i * 0.37f + offset) * 1.5f;
}

static void test_matmul_case(int M, int N, int K, int tA, int tB, int acc) {
    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    float *A = malloc(szA * sizeof(float)), *B = malloc(szB * sizeof(float));
    float *C_ref = malloc(szC * sizeof(float)), *C_fast = malloc(szC * sizeof(float));
    fill_pattern(A, szA, 0.1f); fill_pattern(B, szB, 1.7f); fill_pattern(C_ref, szC, -0.5f);
    for (size_t i = 0; i < szC; i++) C_fast[i] = C_ref[i];

    st_scalar_matmul(A, B, C_ref, M, N, K, tA, tB, acc);
    st_fast_matmul(A, B, C_fast, M, N, K, tA, tB, acc);

    char label[96];
    snprintf(label, sizeof(label), "matmul %dx%dx%d tA=%d tB=%d acc=%d", M, N, K, tA, tB, acc);
    check_close(label, C_fast, C_ref, szC, 1e-4f);
    free(A); free(B); free(C_ref); free(C_fast);
}

static void test_grad_check(void) {
    ST_Context *ctx = st_ctx_create(512 * 1024, 256);
    st_ctx_seed(ctx, 42);
    float xd[6] = {0.5f, -1.2f, 0.7f, 1.3f, 0.2f, -0.4f};
    float yd[4] = {1.0f, 0.0f, -0.5f, 1.5f};
    ST_Tensor *x = st_tensor_from_data(ctx, xd, 2, 3, 0);
    ST_Tensor *y = st_tensor_from_data(ctx, yd, 2, 2, 0);
    ST_Tensor *W1 = st_tensor_randn(ctx, 3, 4, 0.6f, 1);
    ST_Tensor *b1 = st_tensor_randn(ctx, 1, 4, 0.2f, 1);
    ST_Tensor *W2 = st_tensor_randn(ctx, 4, 2, 0.6f, 1);

    ST_Mark m = st_ctx_mark(ctx);
    ST_Tensor *loss = st_mse_loss(ctx, st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y);
    st_backward(ctx, loss);
    float analitic[12]; st_tensor_copy_grad(W1, analitic);
    st_ctx_rewind(ctx, m);

    float eps = 1e-3f, numeric[12];
    for (int i = 0; i < 12; i++) {
        float orig = W1->data[i];
        W1->data[i] = orig + eps;
        float lp = st_mse_loss(ctx, st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig - eps;
        float lm = st_mse_loss(ctx, st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig;
        numeric[i] = (lp - lm) / (2.0f * eps);
    }
    check_close("autograd grad_check W1", analitic, numeric, 12, 2e-3f);
    st_ctx_free(ctx);
}

static void test_tanh_grad_check(void) {
    ST_Context *ctx = st_ctx_create(512 * 1024, 256);
    st_ctx_seed(ctx, 77);
    float xd[6] = {0.5f, -1.2f, 0.7f, 1.3f, 0.2f, -0.4f};
    float yd[4] = {0.8f, -0.5f, 0.3f, -0.9f};
    ST_Tensor *x = st_tensor_from_data(ctx, xd, 2, 3, 0);
    ST_Tensor *y = st_tensor_from_data(ctx, yd, 2, 2, 0);
    ST_Tensor *W1 = st_tensor_randn(ctx, 3, 4, 0.5f, 1);
    ST_Tensor *b1 = st_tensor_randn(ctx, 1, 4, 0.1f, 1);
    ST_Tensor *W2 = st_tensor_randn(ctx, 4, 2, 0.5f, 1);

    ST_Mark m = st_ctx_mark(ctx);
    ST_Tensor *loss = st_mse_loss(ctx, st_matmul(ctx, st_tanh(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y);
    st_backward(ctx, loss);
    float analitic[12]; st_tensor_copy_grad(W1, analitic);
    st_ctx_rewind(ctx, m);

    float eps = 1e-3f, numeric[12];
    for (int i = 0; i < 12; i++) {
        float orig = W1->data[i];
        W1->data[i] = orig + eps;
        float lp = st_mse_loss(ctx, st_matmul(ctx, st_tanh(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig - eps;
        float lm = st_mse_loss(ctx, st_matmul(ctx, st_tanh(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig;
        numeric[i] = (lp - lm) / (2.0f * eps);
    }
    check_close("autograd grad_check W1 (tanh)", analitic, numeric, 12, 2e-3f);
    st_ctx_free(ctx);
}

static void test_softmax_ce_grad_check(void) {
    ST_Context *ctx = st_ctx_create(512 * 1024, 256);
    st_ctx_seed(ctx, 99);
    float xd[6] = {0.5f, -1.2f, 0.7f, 1.3f, 0.2f, -0.4f};
    float yd[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    ST_Tensor *x = st_tensor_from_data(ctx, xd, 2, 3, 0);
    ST_Tensor *y = st_tensor_from_data(ctx, yd, 2, 3, 0);
    ST_Tensor *W1 = st_tensor_randn(ctx, 3, 4, 0.5f, 1);
    ST_Tensor *b1 = st_tensor_randn(ctx, 1, 4, 0.1f, 1);
    ST_Tensor *W2 = st_tensor_randn(ctx, 4, 3, 0.5f, 1);

    ST_Mark m = st_ctx_mark(ctx);
    ST_Tensor *logits = st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2);
    ST_Tensor *loss = st_cross_entropy_loss(ctx, st_softmax(ctx, logits), y);
    st_backward(ctx, loss);
    float analitic[12]; st_tensor_copy_grad(W1, analitic);
    st_ctx_rewind(ctx, m);

    float eps = 1e-3f, numeric[12];
    for (int i = 0; i < 12; i++) {
        float orig = W1->data[i];
        W1->data[i] = orig + eps;
        ST_Tensor *lp_logits = st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2);
        float lp = st_cross_entropy_loss(ctx, st_softmax(ctx, lp_logits), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig - eps;
        ST_Tensor *lm_logits = st_matmul(ctx, st_relu(ctx, st_add_bias(ctx, st_matmul(ctx, x, W1), b1)), W2);
        float lm = st_cross_entropy_loss(ctx, st_softmax(ctx, lm_logits), y)->data[0];
        st_ctx_rewind(ctx, m);
        W1->data[i] = orig;
        numeric[i] = (lp - lm) / (2.0f * eps);
    }
    check_close("autograd grad_check W1 (softmax+ce)", analitic, numeric, 12, 3e-3f);
    st_ctx_free(ctx);
}

int main(void) {
    printf("=== samytensor C tests | backend: %s ===\n", st_backend_name());
    test_matmul_case(1, 1, 1, 0, 0, 0);
    test_matmul_case(3, 5, 7, 0, 0, 0);
    test_matmul_case(4, 4, 4, 0, 0, 0);
    test_matmul_case(17, 13, 19, 0, 0, 0);
    test_matmul_case(17, 13, 19, 0, 0, 1);
    test_matmul_case(37, 69, 67, 0, 0, 0);
    test_matmul_case(17, 13, 19, 0, 1, 0);
    test_matmul_case(17, 13, 19, 1, 0, 1);
    test_matmul_case(9, 11, 13, 1, 1, 1);
    test_grad_check();
    test_tanh_grad_check();
    test_softmax_ce_grad_check();
    printf(failures == 0 ? "\nTODOS LOS TESTS C PASARON!\n" : "\nFALLARON %d tests.\n", failures);
    return failures != 0;
}
