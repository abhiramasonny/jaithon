#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 5000000L

static void quicksort(long *a, long lo, long hi) {
    long l = lo, h = hi;
    while (h - l > 16) {
        long mid = l + ((h - l) >> 1);
        long x = a[l], y = a[mid], z = a[h];
        long p = y;
        if (x < y) {
            if (y < z) p = y; else if (x < z) p = z; else p = x;
        } else {
            if (x < z) p = x; else if (y < z) p = z; else p = y;
        }
        long i = l, j = h;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) {
                long t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (j - l < h - i) { quicksort(a, l, j); l = i; }
        else { quicksort(a, i, h); h = j; }
    }
    for (long i = l + 1; i <= h; i++) {
        long v = a[i], j = i - 1;
        while (j >= l && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

int main(void) {
    long *a = malloc(N * sizeof(long));
    uint64_t s = 2024;
    for (long i = 0; i < N; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        a[i] = (long)((s >> 33) & 0x7FFFFFFF);
    }
    quicksort(a, 0, N - 1);
    long sum = 0, bad = 0;
    for (long i = 0; i < N; i++) {
        sum += a[i] * (i % 7 + 1);
        if (i > 0 && a[i - 1] > a[i]) bad++;
    }
    printf("%ld\n%ld\n", sum, bad);
    return 0;
}
