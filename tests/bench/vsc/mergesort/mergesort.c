#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 5000000L

static void msort(long *a, long *tmp, long lo, long hi) {
    if (hi - lo <= 16) {
        for (long i = lo + 1; i < hi; i++) {
            long v = a[i], j = i - 1;
            while (j >= lo && a[j] > v) { a[j + 1] = a[j]; j--; }
            a[j + 1] = v;
        }
        return;
    }
    long mid = lo + ((hi - lo) >> 1);
    msort(a, tmp, lo, mid);
    msort(a, tmp, mid, hi);
    if (a[mid - 1] <= a[mid]) return;
    long i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (a[j] < a[i]) tmp[k++] = a[j++];
        else tmp[k++] = a[i++];
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
    for (long t = lo; t < hi; t++) a[t] = tmp[t];
}

int main(void) {
    long *a = malloc(N * sizeof(long)), *tmp = malloc(N * sizeof(long));
    uint64_t s = 2025;
    for (long i = 0; i < N; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        a[i] = (long)((s >> 33) & 0x7FFFFFFF);
    }
    msort(a, tmp, 0, N);
    long sum = 0, bad = 0;
    for (long i = 0; i < N; i++) {
        sum += a[i] * (i % 7 + 1);
        if (i > 0 && a[i - 1] > a[i]) bad++;
    }
    printf("%ld\n%ld\n", sum, bad);
    return 0;
}
