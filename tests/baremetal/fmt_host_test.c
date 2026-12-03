/* Host check that the bare-metal float and int formatter agrees with libc printf. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "rt.h"

static uint64_t state = 88172645463325252ull;

static uint64_t next(void)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static int check(double x, int prec)
{
    char a[512], b[512];
    char fmt[16];
    snprintf(fmt, sizeof fmt, "%%.%df", prec);
    snprintf(a, sizeof a, fmt, x);
    bm_fmt_fixed(b, x, prec);
    if (isnan(x)) return 0;
    if (strcmp(a, b) != 0) {
        printf("MISMATCH %.17g prec %d: libc %s ours %s\n", x, prec, a, b);
        return 1;
    }
    return 0;
}

int main(void)
{
    int bad = 0;
    double specials[] = {0.0, -0.0, 0.5, 1.5, 2.5, 0.125, 1e-9, 5e-10, 1.5e-9, 999999999.9999999995, 1e22,
                         1e300, 4.9e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 0.3,
                         123456789.123456789, -1.0, -0.000000000123};
    for (unsigned i = 0; i < sizeof specials / sizeof *specials; i++) {
        for (int p = 0; p <= 18; p++) bad += check(specials[i], p);
    }
    for (int i = 0; i < 200000; i++) {
        union {
            uint64_t u;
            double d;
        } v = {next()};
        bad += check(v.d, (int)(next() % 14));
        double small = (double)(int64_t)(next() % 2000001 - 1000000) / 1024.0;
        bad += check(small, (int)(next() % 10));
        bad += check((double)(next() % 100000) / 1000.0, (int)(next() % 4));
    }
    int64_t ints[] = {0, 1, -1, 9, 10, 123456789012345, INT64_MAX, INT64_MIN};
    for (unsigned i = 0; i < sizeof ints / sizeof *ints; i++) {
        char a[32], b[32];
        snprintf(a, sizeof a, "%lld", (long long)ints[i]);
        bm_fmt_int(b, ints[i]);
        if (strcmp(a, b) != 0) {
            printf("INT MISMATCH %s %s\n", a, b);
            bad++;
        }
    }
    printf(bad == 0 ? "fmt ok\n" : "fmt failed: %d\n", bad);
    return bad != 0;
}
