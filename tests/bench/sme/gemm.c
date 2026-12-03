// SME bench reference: the same matmul as gemm.jai in C (`naive`) or through Accelerate (`blas`).
// Usage: gemm naive|blas f64|f32 n reps. Build with -O3 -mcpu=native, FMA contraction on.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void naive64(const double *a, const double *b, double *c, int n) {
    for (int i = 0; i < n * n; i++) c[i] = 0.0;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
}

static void naive32(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n * n; i++) c[i] = 0.0f;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++) c[i * n + j] += a[i * n + k] * b[k * n + j];
}

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    int blas = strcmp(argv[1], "blas") == 0;
    int f32 = strcmp(argv[2], "f32") == 0;
    int n = atoi(argv[3]);
    long reps = atol(argv[4]);
    size_t count = (size_t)n * n;
    double *a = malloc(count * 8), *b = malloc(count * 8), *c = malloc(count * 8);
    float *af = malloc(count * 4), *bf = malloc(count * 4), *cf = malloc(count * 4);
    for (size_t i = 0; i < count; i++) {
        a[i] = (double)((long)(i * 7 % 13) - 5) / 8.0;
        b[i] = (double)((long)(i * 5 % 17) - 7) / 16.0;
        af[i] = (float)a[i];
        bf[i] = (float)b[i];
    }
    for (long r = 0; r < reps; r++) {
        if (f32) {
            if (blas) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, af, n, bf, n, 0.0f, cf, n);
            else naive32(af, bf, cf, n);
        } else {
            if (blas) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
            else naive64(a, b, c, n);
        }
        __asm__ volatile("" ::"r"(c), "r"(cf) : "memory");
    }
    double sum = 0.0;
    for (size_t i = 0; i < count; i++) sum += f32 ? cf[i] : c[i];
    printf("%s n=%d sum=%.6f\n", argv[2], n, sum);
    return 0;
}
