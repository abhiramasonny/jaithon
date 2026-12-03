#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define ROWS 200000
#define PER 16
#define REPS 100

static void build(long *rowptr, long *cols, double *vals, long n) {
    uint64_t s = 88172645463325252ULL;
    for (long r = 0; r < n; r++) {
        rowptr[r] = r * PER;
        for (long k = 0; k < PER; k++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            long c = (long)((s >> 33) & 0x7FFFFFFF) % n;
            cols[r * PER + k] = c;
            vals[r * PER + k] = (double)((c + k) % 7 + 1) * 0.125;
        }
    }
    rowptr[n] = n * PER;
}

static void spmv(const long *rowptr, const long *cols, const double *vals, const double *x, double *y, long n) {
    for (long r = 0; r < n; r++) {
        double acc = 0.0;
        for (long k = rowptr[r]; k < rowptr[r + 1]; k++) acc += vals[k] * x[cols[k]];
        y[r] = acc;
    }
}

int main(void) {
    long *rowptr = malloc((ROWS + 1) * sizeof(long));
    long *cols = malloc((long)ROWS * PER * sizeof(long));
    double *vals = malloc((long)ROWS * PER * sizeof(double));
    build(rowptr, cols, vals, ROWS);
    double *x = malloc(ROWS * sizeof(double)), *y = calloc(ROWS, sizeof(double));
    for (int i = 0; i < ROWS; i++) x[i] = 1.0;
    for (int r = 0; r < REPS; r++) {
        spmv(rowptr, cols, vals, x, y, ROWS);
        for (int i = 0; i < ROWS; i++) x[i] = y[i] * 0.03125 + 1.0;
    }
    double s = 0.0;
    for (int i = 0; i < ROWS; i++) s += y[i] * (double)(i % 3 + 1);
    printf("%.9g\n", s);
    return 0;
}
