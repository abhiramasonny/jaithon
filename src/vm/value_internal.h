#ifndef JAI_VALUE_INTERNAL_H
#define JAI_VALUE_INTERNAL_H

#include "vm/value.h"
#include "vm/object/object.h"
#include "vm/vm.h"

#define JAI_I64_MIN_D (-9223372036854775808.0)
#define JAI_I64_SUP_D (9223372036854775808.0)

JAI_INLINE bool tempRoot(Value v) {
    if (!IS_OBJ(v) || vm.gc == NULL) return false;
    jaiPushRoot(v);
    return true;
}

JAI_INLINE void tempUnroot(bool rooted) {
    if (rooted) jaiPopRoot();
}

JAI_INLINE bool doubleIsExactInt(double d, int64_t *out) {
    if (!(d >= JAI_I64_MIN_D && d < JAI_I64_SUP_D)) return false;
    int64_t i = (int64_t)d;
    if ((double)i != d) return false;
    *out = i;
    return true;
}

const char *classNameOf(const ObjClass *k);

typedef struct {
    JaiBuf *buf;
    FILE   *file;
} ValSink;

#define JAI_INT_DIGITS 24
#define JAI_FLOAT_CHARS 32
/* The longest f-string result staged for an intern probe (formatShortRuns,
 * the compiled tier's leaves): the longest run-time string worth one. Past it
 * the general path builds the string in place. */
#define JAI_STR_SHORT_MAX JAI_INTERN_MAX

//magic sh*t
static const char digitPairs[] =
    "00010203040506070809"
    "10111213141516171819"
    "20212223242526272829"
    "30313233343536373839"
    "40414243444546474849"
    "50515253545556575859"
    "60616263646566676869"
    "70717273747576777879"
    "80818283848586878889"
    "90919293949596979899";

static const uint64_t pow10Table[20] = {
    1ULL,
    10ULL,
    100ULL,
    1000ULL,
    10000ULL,
    100000ULL,
    1000000ULL,
    10000000ULL,
    100000000ULL,
    1000000000ULL,
    10000000000ULL,
    100000000000ULL,
    1000000000000ULL,
    10000000000000ULL,
    100000000000000ULL,
    1000000000000000ULL,
    10000000000000000ULL,
    100000000000000000ULL,
    1000000000000000000ULL,
    10000000000000000000ULL,
};

/* Digits in `u`: the bit length times log10(2) (1233/4096) is the digit
 * count or one short of it, and one table compare settles which. It used to
 * be a tree of compares against twenty 64-bit constants, and inside a loop --
 * the f-string formatter's, over its parts -- the compiler hoisted every one
 * of those constants into a register ahead of the loop: forty-five
 * instructions on every call before the first digit was written. `| 1` makes
 * zero one digit, and changes no other answer, since every power of ten above
 * one is even. */
JAI_INLINE int decimalLength(uint64_t u) {
    const uint64_t v = u | 1u;
    const int t = ((64 - __builtin_clzll(v)) * 1233) >> 12;
    return t + (v >= pow10Table[t]);
}

JAI_INLINE int writeInt64Inline(char *out, int64_t value) {
    uint64_t u = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
    int negative = value < 0;
    int len = negative + decimalLength(u);
    char *p = out + len;

    while (u >= 100) {
        uint64_t q = u / 100;
        unsigned r = (unsigned)(u - q * 100);
        p -= 2;
        p[0] = digitPairs[r * 2];
        p[1] = digitPairs[r * 2 + 1];
        u = q;
    }
    if (u < 10) {
        *--p = (char)('0' + (unsigned)u);
    } else {
        unsigned at = (unsigned)u * 2;
        p -= 2;
        p[0] = digitPairs[at];
        p[1] = digitPairs[at + 1];
    }
    if (negative) out[0] = '-';
    return len;
}

size_t formatDouble(char *out, size_t outSize, double d);
bool renderValue(ValSink *s, Value v, bool repr, bool allowUser);

#endif
