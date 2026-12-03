// Native fast path for std.json's parse: builds the value of a valid document, or answers null
// so the Jai reader reparses it and raises its exact ParseError.

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/runtime.h"
#include "vm/gc.h"
#include "vm/object/object.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#define JSON_MAX_DEPTH 512

typedef struct {
    const char *p;
    const char *end;
    Value      *vals;
    int         count;
    int         capacity;
    char       *scratch;
    size_t      scratchCap;
} JsonIn;

static const double kPow10[] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

static bool roomFor(JsonIn *in, int slots) {
    if (JAI_UNLIKELY(in->count + slots > in->capacity)) {
        int grown = in->capacity * 2;
        Value *vals = realloc(in->vals, (size_t)grown * sizeof(Value));
        if (vals == NULL) return false;
        for (int i = in->capacity; i < grown; i++) vals[i] = NULL_VAL;
        jaiGCPopRootRange();
        jaiGCPushRootRange(vals, grown);
        in->vals = vals;
        in->capacity = grown;
    }
    return true;
}

static bool pushVal(JsonIn *in, Value v) {
    if (!roomFor(in, 1)) return false;
    in->vals[in->count++] = v;
    return true;
}

static inline void skipSpace(JsonIn *in) {
    const char *p = in->p;
    while (p < in->end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    in->p = p;
}

static inline const char *plainRun(const char *p, const char *end) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const uint8x16_t quote = vdupq_n_u8('"');
    const uint8x16_t slash = vdupq_n_u8('\\');
    const uint8x16_t space = vdupq_n_u8(0x20);
    while (end - p >= 16) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t hit = vorrq_u8(vorrq_u8(vceqq_u8(v, quote), vceqq_u8(v, slash)),
                                  vcltq_u8(v, space));
        uint64_t bits = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(hit), 4)), 0);
        if (bits != 0) return p + (__builtin_ctzll(bits) >> 2);
        p += 16;
    }
#endif
    while (p < end && *p != '"' && *p != '\\' && (unsigned char)*p >= 0x20) p++;
    return p;
}

static inline int hexValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool hex4(JsonIn *in, int32_t *out) {
    if (in->end - in->p < 4) return false;
    int32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexValue(in->p[i]);
        if (h < 0) return false;
        v = v * 16 + h;
    }
    in->p += 4;
    *out = v;
    return true;
}

static bool scratchRoom(JsonIn *in, size_t need) {
    if (need <= in->scratchCap) return true;
    size_t cap = in->scratchCap * 2 > need ? in->scratchCap * 2 : need;
    char *grown = realloc(in->scratch, cap);
    if (grown == NULL) return false;
    in->scratch = grown;
    in->scratchCap = cap;
    return true;
}

static bool escapedString(JsonIn *in, const char *start, Value *out) {
    size_t used = 0;
    const char *p = start;
    for (;;) {
        const char *stop = plainRun(p, in->end);
        size_t run = (size_t)(stop - p);
        if (!scratchRoom(in, used + run + 4)) return false;
        memcpy(in->scratch + used, p, run);
        used += run;
        if (stop >= in->end || (unsigned char)*stop < 0x20) return false;
        if (*stop == '"') {
            in->p = stop + 1;
            ObjString *s = jaiStringNew(in->scratch, used);
            if (s == NULL) return false;
            *out = OBJ_VAL(s);
            return true;
        }
        in->p = stop + 1;
        if (in->p >= in->end) return false;
        char marker = *in->p++;
        char *dst = in->scratch + used;
        switch (marker) {
            case '"':  *dst = '"';  used++; break;
            case '\\': *dst = '\\'; used++; break;
            case '/':  *dst = '/';  used++; break;
            case 'b':  *dst = '\b'; used++; break;
            case 'f':  *dst = '\f'; used++; break;
            case 'n':  *dst = '\n'; used++; break;
            case 'r':  *dst = '\r'; used++; break;
            case 't':  *dst = '\t'; used++; break;
            case 'u': {
                int32_t cp;
                if (!hex4(in, &cp)) return false;
                if (cp >= 0xD800 && cp <= 0xDFFF) {
                    if (cp >= 0xDC00) return false;
                    if (in->end - in->p < 2 || in->p[0] != '\\' || in->p[1] != 'u') return false;
                    in->p += 2;
                    int32_t low;
                    if (!hex4(in, &low) || low < 0xDC00 || low > 0xDFFF) return false;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                }
                used += (size_t)jaiUtf8Encode(cp, dst);
                break;
            }
            default:
                return false;
        }
        p = in->p;
    }
}

static inline bool parseString(JsonIn *in, Value *out) {
    const char *start = ++in->p;
    const char *stop = plainRun(start, in->end);
    if (JAI_LIKELY(stop < in->end && *stop == '"')) {
        in->p = stop + 1;
        ObjString *s = jaiStringNew(start, (size_t)(stop - start));
        if (s == NULL) return false;
        *out = OBJ_VAL(s);
        return true;
    }
    return escapedString(in, start, out);
}

static bool slowFloat(const char *start, size_t len, double *out) {
    char stackBuf[64];
    char *buf = len < sizeof stackBuf ? stackBuf : malloc(len + 1);
    if (buf == NULL) return false;
    memcpy(buf, start, len);
    buf[len] = '\0';
    char *stop = NULL;
    *out = strtod(buf, &stop);
    bool ok = stop == buf + len;
    if (buf != stackBuf) free(buf);
    return ok;
}

static bool parseNumber(JsonIn *in, Value *out) {
    const char *start = in->p, *p = in->p, *end = in->end;
    bool negative = false;
    if (*p == '-') {
        negative = true;
        p++;
    }
    if (p >= end) return false;
    uint64_t mantissa = 0;
    int digits = 0;
    if (*p == '0') {
        p++;
        if (p < end && *p >= '0' && *p <= '9') return false;
    } else if (*p >= '1' && *p <= '9') {
        while (p < end && *p >= '0' && *p <= '9') {
            if (digits < 19) mantissa = mantissa * 10 + (uint64_t)(*p - '0');
            digits++;
            p++;
        }
    } else {
        return false;
    }
    bool isFloat = false;
    int fraction = 0;
    if (p < end && *p == '.') {
        isFloat = true;
        p++;
        if (p >= end || *p < '0' || *p > '9') return false;
        while (p < end && *p >= '0' && *p <= '9') {
            if (digits < 19 && (mantissa != 0 || *p != '0')) {
                mantissa = mantissa * 10 + (uint64_t)(*p - '0');
                digits++;
                fraction++;
            } else if (mantissa == 0) {
                fraction++;
            } else {
                digits++;
            }
            p++;
        }
    }
    int exponent = 0;
    if (p < end && (*p == 'e' || *p == 'E')) {
        isFloat = true;
        p++;
        bool expNegative = false;
        if (p < end && (*p == '+' || *p == '-')) {
            expNegative = *p == '-';
            p++;
        }
        if (p >= end || *p < '0' || *p > '9') return false;
        while (p < end && *p >= '0' && *p <= '9') {
            if (exponent < 100000) exponent = exponent * 10 + (*p - '0');
            p++;
        }
        if (expNegative) exponent = -exponent;
    }
    in->p = p;

    if (!isFloat && digits <= 18) {
        int64_t whole = (int64_t)mantissa;
        *out = INT_VAL(negative ? -whole : whole);
        return true;
    }
    if (!isFloat && digits == 19) {
        if (!negative && mantissa <= (uint64_t)INT64_MAX) {
            *out = INT_VAL((int64_t)mantissa);
            return true;
        }
        if (negative && mantissa <= (uint64_t)INT64_MAX + 1) {
            *out = INT_VAL((int64_t)(0 - mantissa));
            return true;
        }
    }
    if (isFloat && mantissa == 0 && digits == 0) {
        *out = FLOAT_VAL(negative ? -0.0 : 0.0);
        return true;
    }
    if (isFloat && digits <= 15) {
        int scale = exponent - fraction;
        if (scale >= -22 && scale <= 22) {
            double value = (double)mantissa;
            if (scale < 0) value /= kPow10[-scale];
            else value *= kPow10[scale];
            *out = FLOAT_VAL(negative ? -value : value);
            return true;
        }
    }
    double value;
    if (!slowFloat(start, (size_t)(p - start), &value)) return false;
    *out = FLOAT_VAL(value);
    return true;
}

static bool literal(JsonIn *in, const char *word, size_t n) {
    if ((size_t)(in->end - in->p) < n || memcmp(in->p, word, n) != 0) return false;
    in->p += n;
    return true;
}

static bool parseValue(JsonIn *in, int depth);

static void releaseVals(JsonIn *in, int base) {
    for (int i = base; i < in->count; i++) {
        jaiGCBarrier(in->vals[i]);
        in->vals[i] = NULL_VAL;
    }
}

static bool closeArray(JsonIn *in, int base) {
    if (!roomFor(in, 1)) return false;
    const int n = in->count - base;
    ObjList *list = jaiListNew(n);
    if (list == NULL) return false;
    if (n > 0) memcpy(list->items, in->vals + base, (size_t)n * sizeof(Value));
    list->count = n;
    releaseVals(in, base);
    in->vals[base] = OBJ_VAL(list);
    in->count = base + 1;
    return true;
}

static bool closeObject(JsonIn *in, int base) {
    if (!roomFor(in, 1)) return false;
    const int n = (in->count - base) / 2;
    ObjDict *dict = jaiDictNew();
    jaiGCPushRoot(OBJ_VAL(dict));
    dict->keyKind = FIELD_KIND_STR;
    jaiTableReserve(&dict->table, n);
    for (int i = 0; i < n; i++) {
        Value key = in->vals[base + 2 * i];
        Value value = in->vals[base + 2 * i + 1];
        if (!jaiTableSet(&dict->table, key, value)) {
            jaiGCPopRoot();
            return false;
        }
    }
    jaiGCPopRoot();
    releaseVals(in, base);
    in->vals[base] = OBJ_VAL(dict);
    in->count = base + 1;
    return true;
}

static bool parseArray(JsonIn *in, int depth) {
    if (depth >= JSON_MAX_DEPTH) return false;
    in->p++;
    const int base = in->count;
    skipSpace(in);
    if (in->p < in->end && *in->p == ']') {
        in->p++;
        return closeArray(in, base);
    }
    for (;;) {
        if (!parseValue(in, depth + 1)) return false;
        skipSpace(in);
        if (in->p >= in->end) return false;
        char c = *in->p++;
        if (c == ']') return closeArray(in, base);
        if (c != ',') return false;
    }
}

static bool parseObject(JsonIn *in, int depth) {
    if (depth >= JSON_MAX_DEPTH) return false;
    in->p++;
    const int base = in->count;
    skipSpace(in);
    if (in->p < in->end && *in->p == '}') {
        in->p++;
        return closeObject(in, base);
    }
    for (;;) {
        skipSpace(in);
        if (in->p >= in->end || *in->p != '"') return false;
        Value key;
        if (!parseString(in, &key) || !pushVal(in, key)) return false;
        skipSpace(in);
        if (in->p >= in->end || *in->p != ':') return false;
        in->p++;
        if (!parseValue(in, depth + 1)) return false;
        skipSpace(in);
        if (in->p >= in->end) return false;
        char c = *in->p++;
        if (c == '}') return closeObject(in, base);
        if (c != ',') return false;
    }
}

static bool parseValue(JsonIn *in, int depth) {
    skipSpace(in);
    if (in->p >= in->end) return false;
    Value v;
    switch (*in->p) {
        case '{': return parseObject(in, depth);
        case '[': return parseArray(in, depth);
        case '"':
            if (!parseString(in, &v)) return false;
            break;
        case 't':
            if (!literal(in, "true", 4)) return false;
            v = BOOL_VAL(true);
            break;
        case 'f':
            if (!literal(in, "false", 5)) return false;
            v = BOOL_VAL(false);
            break;
        case 'n':
            if (!literal(in, "null", 4)) return false;
            v = NULL_VAL;
            break;
        default:
            if (*in->p != '-' && (*in->p < '0' || *in->p > '9')) return false;
            if (!parseNumber(in, &v)) return false;
            break;
    }
    return pushVal(in, v);
}

static bool primJsonParse(int argc, Value *args, Value *out) {
    (void)argc;
    *out = NULL_VAL;
    if (!IS_STRING(args[0])) return true;
    ObjString *text = AS_STRING(args[0]);
    jaiGCPushRoot(args[0]);

    JsonIn in = {text->chars, text->chars + text->length, NULL, 0, 64, NULL, 0};
    in.vals = malloc((size_t)in.capacity * sizeof(Value));
    if (in.vals == NULL) {
        jaiGCPopRoot();
        return true;
    }
    for (int i = 0; i < in.capacity; i++) in.vals[i] = NULL_VAL;
    jaiGCPushRootRange(in.vals, in.capacity);

    bool ok = parseValue(&in, 0);
    if (ok) {
        skipSpace(&in);
        ok = in.p == in.end && in.count == 1;
    }
    if (ok && !vm.hasException) {
        ObjList *box = jaiListNew(1);
        if (box != NULL) {
            jaiListPush(box, in.vals[0]);
            *out = OBJ_VAL(box);
        }
    }

    jaiGCPopRootRange();
    free(in.vals);
    free(in.scratch);
    jaiGCPopRoot();
    return !vm.hasException;
}

void jaiRegisterJsonPrimitives(void) {
    jaiDefineNative("__prim__.json_parse", primJsonParse, 1, 1);
}
