#define _POSIX_C_SOURCE 200809L
#include "samytensor.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench_size(int N, int iters) {
    size_t bytes = (size_t)N * N * sizeof(float);
    float *A = NULL, *B = NULL, *C = NULL;
    if (posix_memalign((void **)&A, 16, bytes) || posix_memalign((void **)&B, 16, bytes) ||
        posix_memalign((void **)&C, 16, bytes)) {
        printf("Sin memoria para N=%d\n", N);
        free(A); free(B); free(C); return;
    }
    for (int i = 0; i < N * N; i++) { A[i] = (float)((i % 13) - 6) * 0.1f; B[i] = (float)((i % 17) - 8) * 0.1f; }
    st_scalar_matmul(A, B, C, N, N, N, 0, 0, 0);
    st_fast_matmul(A, B, C, N, N, N, 0, 0, 0);

    double t0 = now_sec();
    for (int r = 0; r < iters; r++) st_scalar_matmul(A, B, C, N, N, N, 0, 0, 0);
    double ts = (now_sec() - t0) / iters;

    double t1 = now_sec();
    for (int r = 0; r < iters; r++) st_fast_matmul(A, B, C, N, N, N, 0, 0, 0);
    double tf = (now_sec() - t1) / iters;

    double flops = 2.0 * N * N * N;
    printf("N=%3d | scalar: %7.3f ms (%5.2f GFLOPS) | fast: %7.3f ms (%5.2f GFLOPS) | speedup: %.2fx\n",
           N, ts * 1000.0, flops / ts * 1e-9, tf * 1000.0, flops / tf * 1e-9, ts / tf);
    free(A); free(B); free(C);
}

int main(void) {
    printf("=== samytensor matmul benchmark | backend: %s ===\n", st_backend_name());
    bench_size(64, 50);
    bench_size(128, 20);
    bench_size(256, 5);
    bench_size(512, 2);
    return 0;
}
