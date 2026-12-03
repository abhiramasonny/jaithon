/* Exact decimal formatting of doubles and ints with no libc: a bignum carries value * 10^prec. */
#include "rt.h"

#define WORDS 72

typedef struct {
    uint32_t w[WORDS];
    int n;
} Big;

static void big_mul_small(Big *b, uint32_t m)
{
    uint64_t carry = 0;
    for (int i = 0; i < b->n; i++) {
        uint64_t t = (uint64_t)b->w[i] * m + carry;
        b->w[i] = (uint32_t)t;
        carry = t >> 32;
    }
    if (carry != 0) b->w[b->n++] = (uint32_t)carry;
}

static void big_shl(Big *b, int bits)
{
    int words = bits / 32, rem = bits % 32;
    if (b->n == 0) return;
    if (rem != 0) {
        uint32_t carry = 0;
        for (int i = 0; i < b->n; i++) {
            uint32_t next = b->w[i] >> (32 - rem);
            b->w[i] = (b->w[i] << rem) | carry;
            carry = next;
        }
        if (carry != 0) b->w[b->n++] = carry;
    }
    if (words != 0) {
        for (int i = b->n - 1; i >= 0; i--) b->w[i + words] = b->w[i];
        for (int i = 0; i < words; i++) b->w[i] = 0;
        b->n += words;
    }
}

static int big_bit(const Big *b, int bit)
{
    int i = bit / 32;
    if (i >= b->n) return 0;
    return (b->w[i] >> (bit % 32)) & 1;
}

static int big_low_nonzero(const Big *b, int bits)
{
    for (int i = 0; i < bits / 32 && i < b->n; i++) {
        if (b->w[i] != 0) return 1;
    }
    if (bits % 32 != 0 && bits / 32 < b->n) return (b->w[bits / 32] & ((1u << (bits % 32)) - 1)) != 0;
    return 0;
}

static void big_shr(Big *b, int bits)
{
    int words = bits / 32, rem = bits % 32;
    if (words >= b->n) {
        b->n = 0;
        return;
    }
    for (int i = 0; i + words < b->n; i++) b->w[i] = b->w[i + words];
    b->n -= words;
    if (rem != 0) {
        for (int i = 0; i < b->n; i++) {
            uint32_t hi = i + 1 < b->n ? b->w[i + 1] : 0;
            b->w[i] = (b->w[i] >> rem) | (hi << (32 - rem));
        }
    }
    while (b->n > 0 && b->w[b->n - 1] == 0) b->n--;
}

static void big_add_one(Big *b)
{
    for (int i = 0; i < b->n; i++) {
        if (++b->w[i] != 0) return;
    }
    b->w[b->n++] = 1;
}

static uint32_t big_divmod_small(Big *b, uint32_t d)
{
    uint64_t rem = 0;
    for (int i = b->n - 1; i >= 0; i--) {
        uint64_t cur = (rem << 32) | b->w[i];
        b->w[i] = (uint32_t)(cur / d);
        rem = cur % d;
    }
    while (b->n > 0 && b->w[b->n - 1] == 0) b->n--;
    return (uint32_t)rem;
}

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

static int put_text(char *out, const char *s)
{
    int n = 0;
    while (s[n] != 0) {
        out[n] = s[n];
        n++;
    }
    out[n] = 0;
    return n;
}

int bm_fmt_fixed(char *out, double x, int prec)
{
    union {
        double d;
        uint64_t u;
    } bits = {x};
    int neg = (int)(bits.u >> 63);
    int exp = (int)((bits.u >> 52) & 0x7ff);
    uint64_t frac = bits.u & 0xfffffffffffffull;
    int len = 0;
    if (prec < 0) prec = 0;
    if (prec > 30) prec = 30;
    if (exp == 0x7ff) {
        if (frac != 0) return put_text(out, "nan");
        return put_text(out, neg ? "-inf" : "inf");
    }
    uint64_t mant = exp == 0 ? frac : (frac | (1ull << 52));
    int e2 = (exp == 0 ? 1 : exp) - 1075;
    Big b;
    b.n = 0;
    if (mant != 0) {
        b.w[0] = (uint32_t)mant;
        b.w[1] = (uint32_t)(mant >> 32);
        b.n = b.w[1] != 0 ? 2 : 1;
    }
    for (int i = 0; i < prec; i++) big_mul_small(&b, 5);
    int shift = e2 + prec;
    if (shift >= 0) {
        big_shl(&b, shift);
    } else {
        int s = -shift;
        int half = big_bit(&b, s - 1);
        int rest = big_low_nonzero(&b, s - 1);
        big_shr(&b, s);
        int odd = b.n > 0 ? (int)(b.w[0] & 1) : 0;
        if (half && (rest || odd)) big_add_one(&b);
    }
    char digits[400];
    int nd = 0;
    while (b.n > 0) {
        uint32_t chunk = big_divmod_small(&b, 1000000000u);
        for (int i = 0; i < 9; i++) {
            digits[nd++] = (char)('0' + chunk % 10);
            chunk /= 10;
            if (b.n == 0 && chunk == 0) break;
        }
    }
    while (nd < prec + 1) digits[nd++] = '0';
    if (neg) out[len++] = '-';
    for (int i = nd - 1; i >= prec; i--) out[len++] = digits[i];
    if (prec > 0) {
        out[len++] = '.';
        for (int i = prec - 1; i >= 0; i--) out[len++] = digits[i];
    }
    out[len] = 0;
    return len;
}
