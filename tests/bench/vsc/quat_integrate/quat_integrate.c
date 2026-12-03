#include <stdio.h>
#include <math.h>

#define STEPS 30000000L

static void integrate(double *q, long steps, double dt) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double h = 0.5 * dt;
    for (long k = 0; k < steps; k++) {
        double ox = 1.0 + (double)(k & 7) * 0.125;
        double oy = 0.5 - (double)((k >> 3) & 7) * 0.0625;
        double oz = 0.25 + (double)((k >> 6) & 3) * 0.25;
        double nw = w + h * (-x * ox - y * oy - z * oz);
        double nx = x + h * (w * ox + y * oz - z * oy);
        double ny = y + h * (w * oy + z * ox - x * oz);
        double nz = z + h * (w * oz + x * oy - y * ox);
        double inv = 1.0 / sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
        w = nw * inv; x = nx * inv; y = ny * inv; z = nz * inv;
    }
    q[0] = w; q[1] = x; q[2] = y; q[3] = z;
}

int main(void) {
    double q[4] = {1.0, 0.0, 0.0, 0.0};
    integrate(q, STEPS, 0.001);
    printf("%.9f %.9f %.9f %.9f\n", q[0], q[1], q[2], q[3]);
    return 0;
}
