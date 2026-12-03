#include <stdio.h>

#define N 64
#define REPS 15000

static void matmul(const double *a, const double *b, double *c, int n) {
    for (int i = 0; i < n * n; i++) c[i] = 0.0;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
}

int main(void) {
    static double a[N * N], b[N * N], c[N * N];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            a[i * N + j] = (double)((i * 7 + j * 3) % 13 - 6) / 7.0;
            b[i * N + j] = (double)((i * 5 + j * 11) % 17 - 8) / 9.0;
        }
    for (int r = 0; r < REPS; r++) {
        matmul(a, b, c, N);
        for (int i = 0; i < N * N; i++) a[i] = c[i] * 0.125;
    }
    double sum = 0.0;
    for (int i = 0; i < N * N; i++) sum += c[i];
    printf("%.9f\n", sum);
    return 0;
}
