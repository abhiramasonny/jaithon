#include <stdio.h>

#define NS 24
#define NM 6
#define STEPS 60000

static void mm(const double *a, const double *b, double *c, int n1, int n2, int n3) {
    for (int i = 0; i < n1 * n3; i++) c[i] = 0.0;
    for (int i = 0; i < n1; i++)
        for (int k = 0; k < n2; k++) {
            double aik = a[i * n2 + k];
            for (int j = 0; j < n3; j++) c[i * n3 + j] += aik * b[k * n3 + j];
        }
}

static void mmt(const double *a, const double *b, double *c, int n1, int n2, int n3) {
    for (int i = 0; i < n1; i++)
        for (int j = 0; j < n3; j++) {
            double s = 0.0;
            for (int k = 0; k < n2; k++) s += a[i * n2 + k] * b[j * n2 + k];
            c[i * n3 + j] = s;
        }
}

static void invert(double *s, double *inv, int n) {
    for (int i = 0; i < n * n; i++) inv[i] = 0.0;
    for (int i = 0; i < n; i++) inv[i * n + i] = 1.0;
    for (int c = 0; c < n; c++) {
        double p = 1.0 / s[c * n + c];
        for (int j = 0; j < n; j++) {
            s[c * n + j] *= p;
            inv[c * n + j] *= p;
        }
        for (int r = 0; r < n; r++) {
            if (r != c) {
                double f = s[r * n + c];
                for (int j = 0; j < n; j++) {
                    s[r * n + j] -= f * s[c * n + j];
                    inv[r * n + j] -= f * inv[c * n + j];
                }
            }
        }
    }
}

static double run(int steps) {
    static double f[NS * NS], h[NM * NS], p[NS * NS], x[NS], xn[NS], z[NM], t1[NS * NS];
    static double pht[NS * NM], s[NM * NM], sinv[NM * NM], k[NS * NM], kh[NS * NS];
    for (int i = 0; i < NS; i++) {
        for (int j = 0; j < NS; j++) {
            int d = i - j;
            if (d < 0) d = -d;
            f[i * NS + j] = 0.002 * (double)((i * 3 + j * 5) % 7 - 3) / (double)(1 + d);
        }
        f[i * NS + i] += 1.0;
        p[i * NS + i] = 1.0;
    }
    for (int i = 0; i < NM; i++) {
        h[i * NS + i * 4] = 1.0;
        h[i * NS + i * 4 + 1] = 0.5;
    }
    double check = 0.0;
    for (int step = 0; step < steps; step++) {
        for (int i = 0; i < NS; i++) {
            double acc = 0.0;
            for (int j = 0; j < NS; j++) acc += f[i * NS + j] * x[j];
            xn[i] = acc;
        }
        for (int i = 0; i < NS; i++) x[i] = xn[i];
        mm(f, p, t1, NS, NS, NS);
        mmt(t1, f, p, NS, NS, NS);
        for (int i = 0; i < NS; i++) p[i * NS + i] += 0.0001;
        mmt(p, h, pht, NS, NS, NM);
        mm(h, pht, s, NM, NS, NM);
        for (int i = 0; i < NM; i++) s[i * NM + i] += 0.25;
        invert(s, sinv, NM);
        mm(pht, sinv, k, NS, NM, NM);
        for (int i = 0; i < NM; i++) z[i] = (double)((step * 7 + i * 13) % 100) / 100.0;
        for (int i = 0; i < NM; i++) {
            double hx = 0.0;
            for (int j = 0; j < NS; j++) hx += h[i * NS + j] * x[j];
            z[i] = z[i] - hx;
        }
        for (int i = 0; i < NS; i++) {
            double acc = 0.0;
            for (int j = 0; j < NM; j++) acc += k[i * NM + j] * z[j];
            x[i] += acc;
        }
        mm(k, h, kh, NS, NM, NS);
        mm(kh, p, t1, NS, NS, NS);
        for (int i = 0; i < NS * NS; i++) p[i] -= t1[i];
        for (int i = 0; i < NS; i++)
            for (int j = i + 1; j < NS; j++) {
                double m = 0.5 * (p[i * NS + j] + p[j * NS + i]);
                p[i * NS + j] = m;
                p[j * NS + i] = m;
            }
        check += x[0] + x[NS - 1];
    }
    double tr = 0.0;
    for (int i = 0; i < NS; i++) tr += p[i * NS + i];
    return check + tr;
}

int main(void) {
    printf("%.9g\n", run(STEPS));
    return 0;
}
