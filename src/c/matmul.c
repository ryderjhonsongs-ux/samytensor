/* matmul por bloques: empaqueta A y B (normales o transpuestas) y llama al kernel. */
#include "samytensor.h"
#include "kernels.h"
#include <stdlib.h>
#include <string.h>

enum { MR = 4, NR = 8, MC = 64, NC = 256, KC = 128 };

void st_fast_matmul(const float *A, const float *B, float *C,
                    int M, int N, int K, int transA, int transB, int accum) {
    if ((size_t)M * (size_t)N * (size_t)K < 512u) {
        st_scalar_matmul(A, B, C, M, N, K, transA, transB, accum);
        return;
    }
    /* Un solo bloque por llamada: seguro con varios hilos */
    float *pa = (float *)malloc((size_t)(MC + NC) * KC * sizeof(float));
    if (!pa) { st_scalar_matmul(A, B, C, M, N, K, transA, transB, accum); return; }
    float *pb = pa + (size_t)MC * KC;

    const size_t ars = transA ? 1 : (size_t)K, acs = transA ? (size_t)M : 1;
    const size_t brs = transB ? 1 : (size_t)N, bcs = transB ? (size_t)K : 1;

    if (!accum) memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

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
