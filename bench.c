#define _POSIX_C_SOURCE 199309L
#include "fastmat.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double bench_fn(fmat_err (*fn)(Fmat, Fmat, Fmat *), Fmat a, Fmat b, Fmat *c, Fmat ref) {
    uint64_t t0 = now_ns();
    if (fn(a, b, c) != FMAT_OK)
        return -1.0;
    uint64_t t1 = now_ns();

    for (size_t i = 0; i < c->rows * c->cols; ++i) {
        if (fabs(c->data[i] - ref.data[i]) > 1e-6)
            return -2.0; // Mismatch
    }
    double ops = 2.0 * (double)a.rows * (double)a.cols * (double)b.cols;
    return ops / (double)(t1 - t0); // GFLOPS
}

int main(void) {
    size_t sizes[] = {256, 1024, 2048};
    printf("%-6s | %-10s | %-10s | %-10s | %-10s | %-10s\n", "N", "Naive", "i-k-j", "Tiled",
           "OpenMP", "fmat_mul");
    printf("---------------------------------------------------------------------\n");

    for (size_t s = 0; s < 3; ++s) {
        size_t N = sizes[s];
        Fmat a = fmat_create(N, N), b = fmat_create(N, N);
        Fmat ref = fmat_create(N, N), out = fmat_create(N, N);

        for (size_t i = 0; i < N * N; ++i) {
            a.data[i] = (fmat_type)rand() / RAND_MAX;
            b.data[i] = (fmat_type)rand() / RAND_MAX;
        }

        // Warmup & build reference
        fmat_mul_tiled(a, b, &ref);

        double g_naive = (N <= 1024) ? bench_fn(fmat_mul_naive, a, b, &out, ref) : 0.0;
        double g_ikj = bench_fn(fmat_mul_ikj, a, b, &out, ref);
        double g_tiled = bench_fn(fmat_mul_tiled, a, b, &out, ref);
        double g_omp = bench_fn(fmat_mul_omp, a, b, &out, ref);
        double g_auto = bench_fn(fmat_mul, a, b, &out, ref);

        if (N <= 1024)
            printf("%-6zu | %7.2f GF | %7.2f GF | %7.2f GF | %7.2f GF | %7.2f GF\n", N, g_naive,
                   g_ikj, g_tiled, g_omp, g_auto);
        else
            printf("%-6zu |     -      | %7.2f GF | %7.2f GF | %7.2f GF | %7.2f GF\n", N, g_ikj,
                   g_tiled, g_omp, g_auto);

        fmat_free(&a);
        fmat_free(&b);
        fmat_free(&ref);
        fmat_free(&out);
    }
    return 0;
}
