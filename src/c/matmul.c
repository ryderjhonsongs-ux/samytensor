/* matmul por bloques, repartido por filas entre hilos: empaqueta A y B (normales o transpuestas) y llama al kernel. */
#include "samytensor.h"
#include "kernels.h"
#include "hilos.h"
#include <stdlib.h>
#include <string.h>

enum { MR = 4, NR = 8, MC = 64, NC = 256, KC = 128 };

/* Calcula las filas de C para un rango de filas de A (C ya esta en cero o acumula) */
static void bloques(const float *A, const float *B, float *C, int M, int N, int K,
                    size_t ars, size_t acs, size_t brs, size_t bcs) {
    float *pa = (float *)malloc((size_t)(MC + NC) * KC * sizeof(float));
    if (!pa) { /* sin memoria para empaquetar: bucle simple */
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) s += A[i * ars + k * acs] * B[k * brs + j * bcs];
                C[(size_t)i * N + j] += s;
            }
        return;
    }
    float *pb = pa + (size_t)MC * KC;

    for (int jc = 0; jc < N; jc += NC) {
        int nc = N - jc < NC ? N - jc : NC;
        for (int pc = 0; pc < K; pc += KC) {
            int kc = K - pc < KC ? K - pc : KC;

            float *d = pb;
            for (int j = 0; j < nc; j += NR)
                for (int k = 0; k < kc; k++) {
                    const float *s = B + (size_t)(pc + k) * brs + (size_t)(jc + j) * bcs;
                    for (int c = 0; c < NR; c++) *d++ = j + c < nc ? s[(size_t)c * bcs] : 0.0f;
                }

            for (int ic = 0; ic < M; ic += MC) {
                int mc = M - ic < MC ? M - ic : MC;

                d = pa;
                for (int i = 0; i < mc; i += MR)
                    for (int k = 0; k < kc; k++) {
                        const float *s = A + (size_t)(ic + i) * ars + (size_t)(pc + k) * acs;
                        for (int r = 0; r < MR; r++) *d++ = i + r < mc ? s[(size_t)r * ars] : 0.0f;
                    }

                for (int j = 0; j < nc; j += NR) {
                    int nr = nc - j < NR ? nc - j : NR;
                    for (int i = 0; i < mc; i += MR) {
                        int mr = mc - i < MR ? mc - i : MR;
                        float tile[MR * NR];
                        st_ukernel_4x8((size_t)kc, pa + (size_t)i * kc, pb + (size_t)j * kc, tile);
                        for (int r = 0; r < mr; r++) {
                            float *c = C + (size_t)(ic + i + r) * (size_t)N + (size_t)(jc + j);
                            for (int x = 0; x < nr; x++) c[x] += tile[r * NR + x];
                        }
                    }
                }
            }
        }
    }
    free(pa);
}

typedef struct {
    const float *A, *B;
    float *C;
    int N, K;
    size_t ars, acs, brs, bcs;
} Trabajo;

static void filas(void *arg, int desde, int hasta) {
    const Trabajo *t = (const Trabajo *)arg;
    bloques(t->A + (size_t)desde * t->ars, t->B, t->C + (size_t)desde * t->N,
            hasta - desde, t->N, t->K, t->ars, t->acs, t->brs, t->bcs);
}

void st_fast_matmul(const float *A, const float *B, float *C,
                    int M, int N, int K, int transA, int transB, int accum) {
    double costo = (double)M * (double)N * (double)K;
    if (costo < 512.0) {
        st_scalar_matmul(A, B, C, M, N, K, transA, transB, accum);
        return;
    }
    const size_t ars = transA ? 1 : (size_t)K, acs = transA ? (size_t)M : 1;
    const size_t brs = transB ? 1 : (size_t)N, bcs = transB ? (size_t)K : 1;

    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    Trabajo t = {A, B, C, N, K, ars, acs, brs, bcs};
    /* Matrices pequenas: despertar hilos cuesta mas que calcular */
    if (costo < 2000000.0 || M < 2 * MR) {
        filas(&t, 0, M);
        return;
    }
    int trozo = (M / (st_get_hilos() * 4) + MR - 1) / MR * MR;
    st_paralelo(M, trozo < MR ? MR : trozo, filas, &t);
}
