#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define STATEMENTS 40000L
#define REPS 200

static int is_ident_start(int c) { return (c >= 97 && c <= 122) || (c >= 65 && c <= 90) || c == 95; }
static int is_digit(int c) { return c >= 48 && c <= 57; }

static void tokenize(const unsigned char *b, long n, long *counts, long *out) {
    long i = 0, hash = 0, numsum = 0;
    while (i < n) {
        int c = b[i];
        if (c == 32 || c == 10) {
            i++;
        } else if (c == 47 && i + 1 < n && b[i + 1] == 47) {
            while (i < n && b[i] != 10) i++;
        } else if (is_ident_start(c)) {
            long start = i, h = 0;
            while (i < n && (is_ident_start(b[i]) || is_digit(b[i]))) {
                h = (h * 31 + b[i]) & 0xFFFFFFFF;
                i++;
            }
            long len = i - start;
            int kw = 0;
            if (len == 3 && b[start] == 108 && b[start + 1] == 101 && b[start + 2] == 116) kw = 1;
            if (len == 2 && b[start] == 105 && b[start + 1] == 102) kw = 1;
            if (len == 5 && b[start] == 119 && b[start + 1] == 104 && b[start + 2] == 105 && b[start + 3] == 108 && b[start + 4] == 101) kw = 1;
            if (kw) counts[0]++;
            else { counts[1]++; hash = (hash * 31 + h) & 0xFFFFFFFF; }
        } else if (is_digit(c)) {
            long v = 0;
            while (i < n && is_digit(b[i])) { v = v * 10 + (b[i] - 48); i++; }
            if (i + 1 < n && b[i] == 46 && is_digit(b[i + 1])) {
                i++;
                while (i < n && is_digit(b[i])) i++;
                counts[3]++;
            } else counts[2]++;
            numsum = (numsum + v) & 0xFFFFFFFF;
        } else {
            if ((c == 61 || c == 60 || c == 62) && i + 1 < n && b[i + 1] == 61) i += 2;
            else i++;
            counts[4]++;
        }
    }
    out[0] = hash;
    out[1] = numsum;
}

int main(void) {
    char *src = malloc(STATEMENTS * 96);
    long len = 0;
    uint64_t s = 77;
    for (long i = 0; i < STATEMENTS; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        long r = (long)((s >> 33) & 0x7FFFFFFF);
        long k = r % 4;
        if (k == 0)
            len += sprintf(src + len, "let v%ld = (a%ld + %ld) * f%ld(x, %ld);\n", i % 997, r % 31, r % 1000, r % 17, r % 91);
        else if (k == 1)
            len += sprintf(src + len, "if v%ld <= %ld { w%ld = w%ld + 1; } // note %ld\n", r % 997, r % 5000, r % 13, r % 13, i);
        else if (k == 2)
            len += sprintf(src + len, "while n%ld >= %ld { n%ld = n%ld - 3; }\n", r % 7, r % 77, r % 7, r % 7);
        else
            len += sprintf(src + len, "  total_%ld == value_%ld / %ld.%ld; // c\n", r % 211, r % 53, r % 9, r % 100);
    }
    long counts[5] = {0}, out[2], hash = 0, numsum = 0;
    for (int r = 0; r < REPS; r++) {
        tokenize((unsigned char *)src, len, counts, out);
        hash = (hash + out[0]) & 0xFFFFFFFF;
        numsum = (numsum + out[1]) & 0xFFFFFFFF;
    }
    printf("%ld\n", len);
    for (int i = 0; i < 5; i++) printf("%ld\n", counts[i]);
    printf("%ld\n%ld\n", hash, numsum);
    return 0;
}
