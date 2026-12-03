#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 2000000L
#define REPS 12
#define HBITS 16

static void gen(long *buf, long n) {
    uint64_t s = 7;
    for (long i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        long r = (long)((s >> 33) & 0x7FFFFFFF);
        if (i > 300 && r % 8 != 0) buf[i] = buf[i - 1 - (r >> 4) % 250];
        else buf[i] = (r >> 8) & 255;
    }
}

static void compress(const long *buf, long *head, long n, long *out) {
    for (long i = 0; i < (1L << HBITS); i++) head[i] = -1;
    long lits = 0, matches = 0, mlen = 0, dsum = 0;
    long i = 0;
    while (i < n - 3) {
        long h = (long)(((uint64_t)(buf[i] * 506832829L + buf[i + 1] * 2654435L + buf[i + 2]) & 0xFFFFFFFFULL) >> 8 & ((1 << HBITS) - 1));
        long cand = head[h];
        head[h] = i;
        long len = 0;
        if (cand >= 0 && i - cand <= 65535)
            while (len < 255 && i + len < n && buf[cand + len] == buf[i + len]) len++;
        if (len >= 3) {
            matches++;
            mlen += len;
            dsum += i - cand;
            i += len;
        } else {
            lits++;
            i++;
        }
    }
    out[0] = lits; out[1] = matches; out[2] = mlen; out[3] = dsum;
}

int main(void) {
    long *buf = malloc(N * sizeof(long));
    long *head = malloc((1L << HBITS) * sizeof(long));
    gen(buf, N);
    long tl = 0, tm = 0, tn = 0, td = 0, o[4];
    for (int r = 0; r < REPS; r++) {
        compress(buf, head, N, o);
        tl += o[0]; tm += o[1]; tn += o[2]; td += o[3];
        buf[r] = (buf[r] + 1) & 255;
    }
    printf("%ld\n%ld\n%ld\n%ld\n", tl, tm, tn, td);
    return 0;
}
