#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 8000000L
#define K 200000L
#define TCAP (1L << 19)

typedef struct { long key; long n, cap; long *v; } Group;

static int cmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

int main(void) {
    Group *table = calloc(TCAP, sizeof(Group));
    for (long i = 0; i < TCAP; i++) table[i].key = -1;
    long groups = 0;
    uint64_t s = 11;
    for (long i = 0; i < N; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        long r = (long)((s >> 33) & 0x7FFFFFFF);
        long k = r % K;
        long v = (r >> 11) % 1000;
        long h = (long)(((uint64_t)k * 0x9E3779B97F4A7C15ULL) >> 45) & (TCAP - 1);
        while (table[h].key != -1 && table[h].key != k) h = (h + 1) & (TCAP - 1);
        Group *g = &table[h];
        if (g->key == -1) { g->key = k; g->cap = 4; g->v = malloc(4 * sizeof(long)); groups++; }
        if (g->n == g->cap) { g->cap *= 2; g->v = realloc(g->v, g->cap * sizeof(long)); }
        g->v[g->n++] = v;
    }
    long medians = 0, extremes = 0, total = 0, biggest = 0;
    long *hist = calloc(4096, sizeof(long));
    for (long i = 0; i < TCAP; i++) {
        Group *g = &table[i];
        if (g->key == -1) continue;
        qsort(g->v, g->n, sizeof(long), cmp);
        long n = g->n;
        medians += g->v[n / 2];
        extremes += g->v[0] * 3 + g->v[n - 1];
        for (long j = 0; j < n; j++) total += g->v[j];
        if (n > biggest) biggest = n;
        hist[n]++;
    }
    long spread = 0;
    for (long size = 0; size < 4096; size++)
        if (hist[size]) spread += size * hist[size] * (size % 7 + 1);
    printf("%ld\n%ld\n%ld\n%ld\n%ld\n%ld\n", groups, medians, extremes, total, biggest, spread);
    return 0;
}
