#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N (1 << 20)
#define REPS 6

static void fft(double *re, double *im, const double *wr, const double *wi, int n) {
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            double tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < half; k++) {
                double c = wr[k * step], s = wi[k * step];
                int a = i + k, b = a + half;
                double xr = re[b] * c - im[b] * s;
                double xi = re[b] * s + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] = re[a] + xr;
                im[a] = im[a] + xi;
            }
    }
}

static void scale(double *re, double *im, int n, double f) {
    for (int i = 0; i < n; i++) { re[i] *= f; im[i] *= f; }
}

int main(void) {
    double *re = calloc(N, sizeof(double)), *im = calloc(N, sizeof(double));
    double *wr = calloc(N / 2, sizeof(double)), *wi = calloc(N / 2, sizeof(double));
    double two_pi = 6.283185307179586;
    for (int k = 0; k < N / 2; k++) {
        double ang = -two_pi * (double)k / (double)N;
        wr[k] = cos(ang);
        wi[k] = sin(ang);
    }
    for (int i = 0; i < N; i++) {
        re[i] = (double)((long)((long)i * 7919) % 1009 - 504) / 504.0;
        im[i] = (double)((long)((long)i * 104729) % 733 - 366) / 366.0;
    }
    for (int r = 0; r < REPS; r++) {
        fft(re, im, wr, wi, N);
        scale(re, im, N, 0.0009765625);
    }
    double s = 0.0, w = 0.0;
    for (int i = 0; i < N; i++) {
        s += re[i] * re[i] + im[i] * im[i];
        w += re[i] * (double)(i % 7) - im[i] * (double)(i % 5);
    }
    printf("%.9g\n%.9g\n", s, w);
    return 0;
}
