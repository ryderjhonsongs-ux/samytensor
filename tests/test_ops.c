#include "samytensor.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int fallos = 0;

static void prueba_matmul(void) {
    const int dims[][3] = {{1,1,1},{4,8,16},{5,9,17},{7,3,200},{65,33,31},{70,300,140},{129,257,129},{2,500,3},{300,1,50}};
    for (size_t d = 0; d < sizeof dims / sizeof dims[0]; d++) {
        int M = dims[d][0], N = dims[d][1], K = dims[d][2];
        float *A = malloc(sizeof(float) * M * K), *B = malloc(sizeof(float) * K * N);
        float *C = malloc(sizeof(float) * M * N), *R = malloc(sizeof(float) * M * N);
        for (int i = 0; i < M * K; i++) A[i] = (float)(rand() % 7 - 3);
        for (int i = 0; i < K * N; i++) B[i] = (float)(rand() % 7 - 3);
        for (int modo = 0; modo < 8; modo++) {
            int ta = modo & 1, tb = modo >> 1 & 1, acc = modo >> 2;
            for (int i = 0; i < M * N; i++) C[i] = R[i] = 1.0f;
            st_fast_matmul(A, B, C, M, N, K, ta, tb, acc);
            st_scalar_matmul(A, B, R, M, N, K, ta, tb, acc);
            for (int i = 0; i < M * N; i++)
                if (C[i] != R[i]) { printf("FALLO matmul %dx%dx%d modo %d\n", M, N, K, modo); fallos++; break; }
        }
        free(A); free(B); free(C); free(R);
    }
}

/* Gradiente del autograd contra diferencias finitas */
static float perdida(ST_Context *ctx, ST_Tensor *x, ST_Tensor *w, ST_Tensor *t, int tipo, int atras) {
    ST_Mark m = st_ctx_mark(ctx);
    ST_Tensor *h = st_matmul(ctx, x, w);
    ST_Tensor *l = tipo ? st_softmax_cross_entropy(ctx, h, t) : st_mse_loss(ctx, st_tanh(ctx, h), t);
    float v = l->data[0];
    if (atras) st_backward(ctx, l);
    st_ctx_rewind(ctx, m);
    return v;
}

static void prueba_grad(int tipo) {
    ST_Context *ctx = st_ctx_create(1 << 20, 64);
    ST_Tensor *x = st_tensor_randn(ctx, 9, 8, 0.5f, 1);
    ST_Tensor *w = st_tensor_randn(ctx, 8, 9, 0.5f, 1);
    ST_Tensor *t = st_tensor_zeros(ctx, 9, 9, 0);
    for (int i = 0; i < 9; i++) t->data[i * 9 + i] = (float)(i - 3) * 0.5f;
    perdida(ctx, x, w, t, tipo, 1);
    ST_Tensor *params[] = {x, w};
    for (int p = 0; p < 2; p++)
        for (size_t i = 0; i < params[p]->size; i++) {
            float *d = &params[p]->data[i], orig = *d, h = 1e-2f;
            *d = orig + h; float mas = perdida(ctx, x, w, t, tipo, 0);
            *d = orig - h; float menos = perdida(ctx, x, w, t, tipo, 0);
            *d = orig;
            if (fabsf((mas - menos) / (2 * h) - params[p]->grad[i]) > 2e-3f) {
                printf("FALLO gradiente tipo %d param %d indice %d\n", tipo, p, (int)i);
                fallos++;
                st_ctx_free(ctx);
                return;
            }
        }
    st_ctx_free(ctx);
}

int main(void) {
    prueba_matmul();
    prueba_grad(0);
    prueba_grad(1);
    printf("%s: %s\n", st_backend_name(), fallos ? "HAY FALLOS" : "todo OK");
    return fallos != 0;
}
