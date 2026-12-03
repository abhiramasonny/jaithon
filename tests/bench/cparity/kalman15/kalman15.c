#include <stdio.h>

#define N 15
#define M 3
#define ITERS 200000

static void matmul_nn(const double *a, const double *b, double *c) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int k = 0; k < N; k++) s += a[i * N + k] * b[k * N + j];
            c[i * N + j] = s;
        }
}

static void matmul_nt(const double *a, const double *b, double *c) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int k = 0; k < N; k++) s += a[i * N + k] * b[j * N + k];
            c[i * N + j] = s;
        }
}

int main(void) {
    static double f[N * N], p[N * N], q[N * N], tmp[N * N], h[M * N], x[N], xn[N];
    static double ph[N * M], hp[M * N], kg[N * M], sm[9], si[9], y[M];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) f[i * N + j] = (double)((i * 3 + j * 5) % 7 - 3) * 0.005;
        f[i * N + i] = 0.9;
        p[i * N + i] = 1.0;
        q[i * N + i] = 0.001;
        x[i] = (double)i * 0.1;
    }
    for (int r = 0; r < M; r++)
        for (int j = 0; j < N; j++) h[r * N + j] = (double)((r * 5 + j * 3) % 7 - 3) / 3.0;
    long seed = 12345;
    for (int it = 0; it < ITERS; it++) {
        for (int i = 0; i < N; i++) {
            double s = 0.0;
            for (int j = 0; j < N; j++) s += f[i * N + j] * x[j];
            xn[i] = s;
        }
        for (int i = 0; i < N; i++) x[i] = xn[i];
        matmul_nn(f, p, tmp);
        matmul_nt(tmp, f, p);
        for (int i = 0; i < N * N; i++) p[i] += q[i];

        for (int i = 0; i < N; i++)
            for (int r = 0; r < M; r++) {
                double s = 0.0;
                for (int j = 0; j < N; j++) s += p[i * N + j] * h[r * N + j];
                ph[i * M + r] = s;
            }
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++) {
                double s = 0.0;
                for (int j = 0; j < N; j++) s += h[r * N + j] * p[j * N + c];
                hp[r * N + c] = s;
            }
        for (int r = 0; r < M; r++)
            for (int c = 0; c < M; c++) {
                double s = 0.0;
                for (int j = 0; j < N; j++) s += h[r * N + j] * ph[j * M + c];
                if (r == c) s += 0.1;
                sm[r * M + c] = s;
            }
        double a0 = sm[4] * sm[8] - sm[5] * sm[7];
        double a1 = sm[5] * sm[6] - sm[3] * sm[8];
        double a2 = sm[3] * sm[7] - sm[4] * sm[6];
        double inv_det = 1.0 / (sm[0] * a0 + sm[1] * a1 + sm[2] * a2);
        si[0] = a0 * inv_det;
        si[1] = (sm[2] * sm[7] - sm[1] * sm[8]) * inv_det;
        si[2] = (sm[1] * sm[5] - sm[2] * sm[4]) * inv_det;
        si[3] = a1 * inv_det;
        si[4] = (sm[0] * sm[8] - sm[2] * sm[6]) * inv_det;
        si[5] = (sm[2] * sm[3] - sm[0] * sm[5]) * inv_det;
        si[6] = a2 * inv_det;
        si[7] = (sm[1] * sm[6] - sm[0] * sm[7]) * inv_det;
        si[8] = (sm[0] * sm[4] - sm[1] * sm[3]) * inv_det;
        for (int i = 0; i < N; i++)
            for (int c = 0; c < M; c++) {
                double s = 0.0;
                for (int j = 0; j < M; j++) s += ph[i * M + j] * si[j * M + c];
                kg[i * M + c] = s;
            }
        for (int r = 0; r < M; r++) {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff;
            double z = (double)seed * (1.0 / 1073741824.0) - 1.0;
            double s = 0.0;
            for (int j = 0; j < N; j++) s += h[r * N + j] * x[j];
            y[r] = z - s;
        }
        for (int i = 0; i < N; i++) {
            double s = x[i];
            for (int r = 0; r < M; r++) s += kg[i * M + r] * y[r];
            x[i] = s;
        }
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                double s = 0.0;
                for (int r = 0; r < M; r++) s += kg[i * M + r] * hp[r * N + j];
                p[i * N + j] -= s;
            }
    }
    double trace = 0.0, xs = 0.0;
    for (int i = 0; i < N; i++) {
        trace += p[i * N + i];
        xs += x[i];
    }
    printf("%.9f %.9f\n", trace, xs);
    return 0;
}
