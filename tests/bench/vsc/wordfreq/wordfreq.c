#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WORDS 24000000L
#define VOCAB 8192
#define TCAP (1 << 15)

typedef struct { const char *p; int len; long count; } Entry;

int main(void) {
    static char vocab[VOCAB][12];
    static int vlen[VOCAB];
    for (int id = 0; id < VOCAB; id++) {
        char *s = vocab[id];
        int n = 0;
        s[n++] = 'w';
        int x = id;
        for (;;) {
            s[n++] = 'a' + x % 26;
            x /= 26;
            if (x == 0) break;
        }
        s[n] = 0;
        vlen[id] = n;
    }
    char *text = malloc(WORDS * 8 + 8);
    long pos = 0;
    uint64_t st = 5;
    for (long i = 0; i < WORDS; i++) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        long r = (long)((st >> 33) & 0x7FFFFFFF);
        long a = r % 8192, b = (r >> 13) % 8192;
        int id = (int)(a * b / 8192);
        if (i) text[pos++] = ' ';
        memcpy(text + pos, vocab[id], vlen[id]);
        pos += vlen[id];
    }
    text[pos] = 0;

    static Entry table[TCAP];
    long unique = 0;
    long start = 0;
    for (long at = 0; at <= pos; at++) {
        if (at == pos || text[at] == ' ') {
            uint64_t h = 1469598103934665603ULL;
            for (long k = start; k < at; k++) h = (h ^ (unsigned char)text[k]) * 1099511628211ULL;
            int len = (int)(at - start);
            long i = (long)(h & (TCAP - 1));
            while (table[i].p && !(table[i].len == len && memcmp(table[i].p, text + start, len) == 0))
                i = (i + 1) & (TCAP - 1);
            if (!table[i].p) { table[i].p = text + start; table[i].len = len; unique++; }
            table[i].count++;
            start = at + 1;
        }
    }
    long total = 0, best = 0, sumsq = 0;
    for (int i = 0; i < TCAP; i++)
        if (table[i].p) {
            long v = table[i].count;
            total += v;
            if (v > best) best = v;
            sumsq = (sumsq + v * v) % 1000000007L;
        }
    printf("%ld\n%ld\n%ld\n%ld\n", unique, total, best, sumsq);
    return 0;
}
