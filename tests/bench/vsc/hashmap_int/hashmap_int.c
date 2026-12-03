#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000L
#define CAP (1L << 21)
#define REPS 6

static void gen(long *keys, long n) {
    uint64_t s = 99;
    for (long i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        keys[i] = (long)((s >> 33) & 0x7FFFFFFF) + 1;
    }
}

static inline long slot(long k) {
    return (long)(((uint64_t)k * 0x1E3779B97F4A7C15ULL) >> 43) & (CAP - 1);
}

static void insert(long *tk, long *tv, long k, long v) {
    long i = slot(k);
    while (tk[i] != 0 && tk[i] != k) i = (i + 1) & (CAP - 1);
    tk[i] = k;
    tv[i] = v;
}

static long lookup(const long *tk, const long *tv, long k) {
    long i = slot(k);
    while (tk[i] != 0) {
        if (tk[i] == k) return tv[i];
        i = (i + 1) & (CAP - 1);
    }
    return -1;
}

int main(void) {
    long *keys = malloc(N * sizeof(long));
    long *tk = malloc(CAP * sizeof(long));
    long *tv = malloc(CAP * sizeof(long));
    gen(keys, N);
    long th = 0, ts = 0;
    for (int r = 0; r < REPS; r++) {
        for (long i = 0; i < CAP; i++) tk[i] = 0;
        for (long i = 0; i < N; i++) insert(tk, tv, keys[i], i);
        long hits = 0, sum = 0;
        for (long i = 0; i < N; i++) {
            sum += lookup(tk, tv, keys[i]);
            if (lookup(tk, tv, keys[i] + 1) >= 0) hits++;
        }
        th += hits;
        ts += sum;
    }
    printf("%ld\n%ld\n", th, ts);
    return 0;
}
