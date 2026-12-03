#include <stdio.h>

#define ITERS 60000000

static void mul4(const double *a, const double *b, double *out) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += a[i * 4 + k] * b[k * 4 + j];
            out[i * 4 + j] = s;
        }
}

int main(void) {
    double t[128] = {0};
    for (int m = 0; m < 8; m++) {
        double ang = 0.01 * (double)(m + 1);
        double c = 1.0 - ang * ang * 0.5;
        double s = ang - ang * ang * ang / 6.0;
        double *o = t + m * 16;
        o[0] = c; o[1] = -s; o[4] = s; o[5] = c; o[10] = 1.0; o[15] = 1.0;
        o[3] = 0.001 * (double)m; o[7] = 0.002; o[11] = -0.001 * (double)m;
    }
    double cur[16] = {0}, tmp[16];
    for (int i = 0; i < 4; i++) cur[i * 4 + i] = 1.0;
    for (int it = 0; it < ITERS; it++) {
        mul4(t + (it & 7) * 16, cur, tmp);
        for (int i = 0; i < 16; i++) cur[i] = tmp[i];
    }
    double sum = 0.0;
    for (int i = 0; i < 16; i++) sum += cur[i] * (double)(i + 1);
    printf("%.9f\n", sum);
    return 0;
}
