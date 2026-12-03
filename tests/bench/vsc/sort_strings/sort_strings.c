#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 1000000L

static void msort(char **a, char **tmp, long lo, long hi) {
    if (hi - lo <= 8) {
        for (long i = lo + 1; i < hi; i++) {
            char *v = a[i];
            long j = i - 1;
            while (j >= lo && strcmp(a[j], v) > 0) { a[j + 1] = a[j]; j--; }
            a[j + 1] = v;
        }
        return;
    }
    long mid = lo + ((hi - lo) >> 1);
    msort(a, tmp, lo, mid);
    msort(a, tmp, mid, hi);
    long i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (strcmp(a[j], a[i]) < 0) tmp[k++] = a[j++];
        else tmp[k++] = a[i++];
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
    for (long t = lo; t < hi; t++) a[t] = tmp[t];
}

int main(void) {
    char **xs = malloc(N * sizeof(char *)), **tmp = malloc(N * sizeof(char *));
    char *pool = malloc(N * 16);
    uint64_t s = 31337;
    for (long i = 0; i < N; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        long r = (long)((s >> 20) & 0xFFFFFFFFFFFULL);
        long len = 6 + (long)((s >> 59) & 7);
        long x = r;
        char *w = pool + i * 16;
        for (long k = 0; k < len; k++) {
            w[k] = 'a' + x % 26;
            x /= 26;
            if (x == 0) x = (long)((s >> 7) & 0xFFFFFF);
        }
        w[len] = 0;
        xs[i] = w;
    }
    msort(xs, tmp, 0, N);
    long acc = 0, bad = 0;
    for (long i = 0; i < N; i++) {
        const char *w = xs[i];
        long len = (long)strlen(w);
        acc = (acc * 31 + (unsigned char)w[0] * 7 + (unsigned char)w[len - 1] + len) % 1000000007L;
        if (i > 0 && strcmp(xs[i - 1], w) > 0) bad++;
    }
    printf("%ld\n%ld\n%s\n%s\n", acc, bad, xs[0], xs[N - 1]);
    return 0;
}
