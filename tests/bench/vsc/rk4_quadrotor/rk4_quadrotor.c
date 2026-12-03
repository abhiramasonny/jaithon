#include <math.h>
#include <stdio.h>

#define STEPS 4500000
#define DT 0.002
#define MASS 1.2
#define G 9.81
#define IX 0.0123
#define IY 0.0123
#define IZ 0.0224
#define KD 0.05

static void deriv(const double *x, const double *u, double *out) {
    double sph = sin(x[6]), cph = cos(x[6]);
    double sth = sin(x[7]), cth = cos(x[7]);
    double sps = sin(x[8]), cps = cos(x[8]);
    double p = x[9], q = x[10], r = x[11];
    double t = u[0] / MASS;
    out[0] = x[3];
    out[1] = x[4];
    out[2] = x[5];
    out[3] = (cph * sth * cps + sph * sps) * t - KD * x[3];
    out[4] = (cph * sth * sps - sph * cps) * t - KD * x[4];
    out[5] = cph * cth * t - G - KD * x[5];
    double qr = q * sph + r * cph;
    out[6] = p + qr * (sth / cth);
    out[7] = q * cph - r * sph;
    out[8] = qr / cth;
    out[9] = (u[1] - (IZ - IY) * q * r) / IX;
    out[10] = (u[2] - (IX - IZ) * p * r) / IY;
    out[11] = (u[3] - (IY - IX) * p * q) / IZ;
}

static void control(const double *x, double t, double *u) {
    double xt = cos(t), yt = sin(t);
    double ax = 2.0 * (xt - x[0]) - 2.5 * x[3];
    double ay = 2.0 * (yt - x[1]) - 2.5 * x[4];
    double sps = sin(x[8]), cps = cos(x[8]);
    double phd = (ax * sps - ay * cps) / G;
    double thd = (ax * cps + ay * sps) / G;
    if (phd > 0.5) phd = 0.5;
    if (phd < -0.5) phd = -0.5;
    if (thd > 0.5) thd = 0.5;
    if (thd < -0.5) thd = -0.5;
    u[0] = MASS * G + 8.0 * (1.0 + 0.2 * sin(0.5 * t) - x[2]) - 4.0 * x[5];
    u[1] = IX * (30.0 * (phd - x[6]) - 8.0 * x[9]);
    u[2] = IY * (30.0 * (thd - x[7]) - 8.0 * x[10]);
    u[3] = IZ * (5.0 * (0.0 - x[8]) - 3.0 * x[11]);
}

static void simulate(double *x, int steps) {
    double u[4], k1[12], k2[12], k3[12], k4[12], tmp[12];
    for (int s = 0; s < steps; s++) {
        double t = (double)s * DT * 0.5;
        control(x, t, u);
        deriv(x, u, k1);
        for (int i = 0; i < 12; i++) tmp[i] = x[i] + 0.5 * DT * k1[i];
        deriv(tmp, u, k2);
        for (int i = 0; i < 12; i++) tmp[i] = x[i] + 0.5 * DT * k2[i];
        deriv(tmp, u, k3);
        for (int i = 0; i < 12; i++) tmp[i] = x[i] + DT * k3[i];
        deriv(tmp, u, k4);
        for (int i = 0; i < 12; i++) x[i] = x[i] + DT / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
}

int main(void) {
    double x[12] = {0};
    x[0] = 0.5;
    x[2] = 0.2;
    simulate(x, STEPS);
    double s = 0.0;
    for (int i = 0; i < 12; i++) s += x[i] * (double)(i + 1);
    printf("%.9g %.9g %.9g\n%.9g\n", x[0], x[1], x[2], s);
    return 0;
}
