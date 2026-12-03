// Drives the typed tier's C backend output for matmul4: "loop" calls the emitted run(), "call" calls mul4() per step.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t status; int64_t bits; } TierRet;
TierRet run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
TierRet mul4(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "loop";
    long iters = argc > 2 ? atol(argv[2]) : 60000000L;
    double t[128] = {0};
    for (int m = 0; m < 8; m++) {
        double ang = 0.01 * (double)(m + 1);
        double c = 1.0 - ang * ang * 0.5;
        double s = ang - ang * ang * ang / 6.0;
        double *o = t + m * 16;
        o[0] = c; o[1] = -s; o[4] = s; o[5] = c; o[10] = 1.0; o[15] = 1.0;
        o[3] = 0.001 * (double)m; o[7] = 0.002; o[11] = -0.001 * (double)m;
    }
    double cur[16] = {0}, tmp[16] = {0};
    for (int i = 0; i < 4; i++) cur[i * 4 + i] = 1.0;
    TierRet r = {0, 0};
    if (strcmp(mode, "loop") == 0) {
        r = run((int64_t)(intptr_t)t, 128, (int64_t)(intptr_t)cur, 16, (int64_t)(intptr_t)tmp, 16, iters);
    } else {
        for (long it = 0; it < iters && r.status == 0; it++) {
            r = mul4((int64_t)(intptr_t)t, 128, (it & 7) * 16, (int64_t)(intptr_t)cur, 16, 0,
                     (int64_t)(intptr_t)tmp, 16);
            for (int i = 0; i < 16; i++) cur[i] = tmp[i];
        }
    }
    if (r.status != 0) {
        fprintf(stderr, "guard failed\n");
        return 1;
    }
    double sum = 0.0;
    for (int i = 0; i < 16; i++) sum += cur[i] * (double)(i + 1);
    printf("%.9f\n", sum);
    return 0;
}
