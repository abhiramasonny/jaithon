#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHUNKS 2000000L
#define REPS 4

static long count(const char *text, long n, const char *needle, long m) {
    long hits = 0;
    char first = needle[0];
    for (long i = 0; i + m <= n; i++) {
        if (text[i] == first) {
            long k = 1;
            while (k < m && text[i + k] == needle[k]) k++;
            if (k == m) { hits++; i += m - 1; }
        }
    }
    return hits;
}

int main(void) {
    static const char *alphabet[8] = {
        "abcdbadc", "bcadcbda", "cdabacbd", "dacbdabc",
        "abdcadbc", "bdacbcad", "cabdbdca", "dbcaabcd",
    };
    char *text = malloc(CHUNKS * 8 + 1);
    uint64_t s = 7;
    for (long i = 0; i < CHUNKS; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        memcpy(text + i * 8, alphabet[((s >> 33) & 0x7FFFFFFF) % 8], 8);
    }
    long n = CHUNKS * 8;
    text[n] = 0;
    static const char *needles[4] = {"abcd", "bcad", "cdab", "bdac"};
    long total = 0, hits[4] = {0};
    for (int r = 0; r < REPS; r++)
        for (int k = 0; k < 4; k++) {
            long c = count(text, n, needles[k], 4);
            hits[k] = c;
            total += c;
        }
    printf("%ld\n", n);
    for (int k = 0; k < 4; k++) printf("%ld\n", hits[k]);
    printf("%ld\n", total);
    return 0;
}
