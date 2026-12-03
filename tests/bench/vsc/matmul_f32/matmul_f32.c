#include <stdio.h>

#define N 256
#define REPS 220

static void matmul(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n * n; i++) c[i] = 0.0f;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
}

int main(void) {
    static float a[N * N], b[N * N], c[N * N];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            a[i * N + j] = (float)((double)((i * 7 + j * 3) % 13 - 6) / 7.0);
            b[i * N + j] = (float)((double)((i * 5 + j * 11) % 17 - 8) / 9.0);
        }
    for (int r = 0; r < REPS; r++) {
        matmul(a, b, c, N);
        for (int i = 0; i < N * N; i++) a[i] = c[i] * 0.03125f;
    }
    double sum = 0.0;
    for (int i = 0; i < N * N; i++) sum += c[i];
    printf("%.5g\n", sum);
    return 0;
}
