#include <stdio.h>
#include <math.h>

#define BODIES 1024
#define STRIDE 13
#define STEPS 72000

static void init(double *s) {
    for (int i = 0; i < BODIES; i++) {
        double *b = s + i * STRIDE;
        b[0] = (double)(i % 32) * 0.5;
        b[1] = 2.0 + (double)(i % 17);
        b[2] = (double)(i / 32) * 0.5;
        b[3] = (double)(i % 5) * 0.25 - 0.5;
        b[4] = (double)(i % 7) * 0.5;
        b[5] = (double)(i % 3) * 0.25 - 0.25;
        b[6] = 1.0; b[7] = 0.0; b[8] = 0.0; b[9] = 0.0;
        b[10] = (double)(i % 11) * 0.3 - 1.5;
        b[11] = (double)(i % 13) * 0.25 - 1.5;
        b[12] = (double)(i % 9) * 0.2 - 0.8;
    }
}

static void step(double *s, double dt) {
    double h = 0.5 * dt;
    for (int i = 0; i < BODIES; i++) {
        double *b = s + i * STRIDE;
        b[4] -= 9.81 * dt;
        b[0] += b[3] * dt;
        b[1] += b[4] * dt;
        b[2] += b[5] * dt;
        double w = b[6], x = b[7], y = b[8], z = b[9];
        double ox = b[10], oy = b[11], oz = b[12];
        double nw = w + h * (-x * ox - y * oy - z * oz);
        double nx = x + h * (w * ox + y * oz - z * oy);
        double ny = y + h * (w * oy + z * ox - x * oz);
        double nz = z + h * (w * oz + x * oy - y * ox);
        double inv = 1.0 / sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
        b[6] = nw * inv; b[7] = nx * inv; b[8] = ny * inv; b[9] = nz * inv;
        if (b[1] < 0.0) {
            b[1] = 0.0;
            if (b[4] < 0.0) b[4] = -b[4] * 0.5;
            b[3] *= 0.99;
            b[5] *= 0.99;
            b[10] *= 0.999; b[11] *= 0.999; b[12] *= 0.999;
        }
    }
}

int main(void) {
    static double s[BODIES * STRIDE];
    init(s);
    for (int k = 0; k < STEPS; k++) step(s, 0.002);
    double sum = 0.0;
    for (int i = 0; i < BODIES * STRIDE; i++) sum += s[i] * (double)(i % 7 + 1);
    printf("%.9f\n", sum);
    return 0;
}
