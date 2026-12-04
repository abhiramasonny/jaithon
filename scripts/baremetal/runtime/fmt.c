/* Decimal ints with no libc, for the fault and unhandled-interrupt messages of the startup code. */
#include "rt.h"

int bm_fmt_int(char *out, int64_t x)
{
    char tmp[24];
    int n = 0, len = 0;
    uint64_t u = x < 0 ? 0 - (uint64_t)x : (uint64_t)x;
    if (x < 0) out[len++] = '-';
    do {
        tmp[n++] = (char)('0' + u % 10);
        u /= 10;
    } while (u != 0);
    while (n > 0) out[len++] = tmp[--n];
    out[len] = 0;
    return len;
}
