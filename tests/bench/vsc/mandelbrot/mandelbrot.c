#include <stdio.h>

#define SIZE 2000
#define MAX_ITER 200

static long escape(double cr, double ci) {
    double zr = 0.0, zi = 0.0;
    long n = 0;
    while (n < MAX_ITER) {
        double zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        n++;
    }
    return n;
}

int main(void) {
    long total = 0;
    double inv = 3.0 / (double)SIZE;
    for (int y = 0; y < SIZE; y++) {
        double ci = (double)y * inv - 1.5;
        for (int x = 0; x < SIZE; x++) {
            double cr = (double)x * inv - 2.0;
            total += escape(cr, ci);
        }
    }
    printf("%ld\n", total);
    return 0;
}
