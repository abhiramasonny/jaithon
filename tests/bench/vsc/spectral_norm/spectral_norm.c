#include <stdio.h>
#include <math.h>

#define N 3000
#define ROUNDS 10

static double eval_a(long i, long j) {
    long s = i + j;
    return 1.0 / (double)(s * (s + 1) / 2 + i + 1);
}

static void times_a(const double *v, double *out, int n) {
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) sum += eval_a(i, j) * v[j];
        out[i] = sum;
    }
}

static void times_at(const double *v, double *out, int n) {
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) sum += eval_a(j, i) * v[j];
        out[i] = sum;
    }
}

static void times_ata(const double *v, double *out, double *tmp, int n) {
    times_a(v, tmp, n);
    times_at(tmp, out, n);
}

int main(void) {
    static double u[N], v[N], tmp[N];
    for (int i = 0; i < N; i++) u[i] = 1.0;
    for (int r = 0; r < ROUNDS; r++) {
        times_ata(u, v, tmp, N);
        times_ata(v, u, tmp, N);
    }
    double vbv = 0.0, vv = 0.0;
    for (int i = 0; i < N; i++) {
        vbv += u[i] * v[i];
        vv += v[i] * v[i];
    }
    printf("%.9f\n", sqrt(vbv / vv));
    return 0;
}
