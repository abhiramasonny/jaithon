#include <math.h>
#include <stdio.h>

#define N 256
#define REPS 230

static void cholesky(const double *a, double *l, int n) {
    for (int j = 0; j < n; j++) {
        double d = a[j * n + j];
        for (int k = 0; k < j; k++) d -= l[j * n + k] * l[j * n + k];
        double ljj = sqrt(d);
        l[j * n + j] = ljj;
        for (int i = j + 1; i < n; i++) {
            double s = a[i * n + j];
            for (int k = 0; k < j; k++) s -= l[i * n + k] * l[j * n + k];
            l[i * n + j] = s / ljj;
        }
    }
}

int main(void) {
    static double a[N * N], l[N * N];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int d = i - j;
            if (d < 0) d = -d;
            a[i * N + j] = 1.0 / (double)(1 + d);
        }
        a[i * N + i] += (double)N * 0.05;
    }
    double total = 0.0;
    for (int r = 0; r < REPS; r++) {
        a[0] += 1.0e-3 * (double)r;
        cholesky(a, l, N);
        total += l[N * N - 1] + l[(N - 1) * N + N / 2];
    }
    double tr = 0.0;
    for (int i = 0; i < N; i++) tr += l[i * N + i];
    printf("%.9g\n%.9g\n", total, tr);
    return 0;
}
