// `__prim__.bytes_sha256`, `bytes_wbegin/wpack/wend` and `bytes_unpack`: the binary pack and unpack
// that jairos needs and Jaithon has no other way to express. CDR (XCDR1 little endian) and packed modes.

#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/text/builtins_str.h"
#include "runtime/runtime.h"
#include "vm/gc.h"

typedef struct {
    uint8_t *data;
    size_t   length;
    size_t   capacity;
    int      origin;
    size_t   ahead;
    bool     cdr;
    bool     pad4;
} WireWriter;

static _Thread_local WireWriter gWriter;

static bool wireReserve(size_t extra) {
    WireWriter *w = &gWriter;
    if (w->length + extra <= w->capacity) return true;
    size_t cap = w->capacity ? w->capacity : 256;
    while (cap < w->length + extra) cap *= 2;
    uint8_t *grown = (uint8_t *)realloc(w->data, cap);
    if (grown == NULL) return jaiThrow(vm.cRuntimeError, "bytes_wpack(): out of memory");
    w->data = grown;
    w->capacity = cap;
    return true;
}

static size_t wirePadFor(size_t pos, size_t width) {
    size_t rel = pos - (size_t)gWriter.origin;
    return (width - (rel & (width - 1))) & (width - 1);
}

static bool wirePad(size_t width) {
    WireWriter *w = &gWriter;
    if (!w->cdr || width == 1) return true;
    size_t pad = wirePadFor(w->length, width);
    size_t calcPad = wirePadFor(w->length + w->ahead, width);
    if (!wireReserve(pad)) return false;
    memset(w->data + w->length, 0, pad);
    w->length += pad;
    w->ahead = w->ahead + calcPad - pad;
    return true;
}

static void wireCalcPad(size_t width) {
    WireWriter *w = &gWriter;
    if (w->cdr && width > 1) w->ahead += wirePadFor(w->length + w->ahead, width);
}

static bool wirePutRaw(const void *src, size_t n) {
    if (!wireReserve(n)) return false;
    memcpy(gWriter.data + gWriter.length, src, n);
    gWriter.length += n;
    return true;
}

static bool wirePutScalar(size_t width, uint64_t bits) {
    if (!wirePad(width) || !wireReserve(width)) return false;
    uint8_t *at = gWriter.data + gWriter.length;
    for (size_t i = 0; i < width; i++) at[i] = (uint8_t)(bits >> (8 * i));
    gWriter.length += width;
    return true;
}

static size_t scalarWidth(char c) {
    switch (c) {
    case '?': case 'b': case 'B': return 1;
    case 'h': case 'H': return 2;
    case 'i': case 'I': case 'f': return 4;
    case 'q': case 'Q': case 'd': return 8;
    default: return 0;
    }
}

static bool wireBadValue(char kind, Value v) {
    return jaiThrow(vm.cTypeError, "bytes_wpack(): format '%c' cannot take a %s", kind,
                    jaiTypeNameStatic(v));
}

static bool wireEncodeScalar(char kind, Value v) {
    uint64_t bits;
    switch (kind) {
    case '?':
        if (!IS_BOOL(v)) return wireBadValue(kind, v);
        bits = AS_BOOL(v) ? 1 : 0;
        break;
    case 'f': {
        if (!IS_FLOAT(v) && !IS_INT(v)) return wireBadValue(kind, v);
        float f = (float)jaiAsDouble(v);
        uint32_t u;
        memcpy(&u, &f, 4);
        bits = u;
        break;
    }
    case 'd': {
        if (!IS_FLOAT(v) && !IS_INT(v)) return wireBadValue(kind, v);
        double d = jaiAsDouble(v);
        memcpy(&bits, &d, 8);
        break;
    }
    default: {
        if (!IS_INT(v)) return wireBadValue(kind, v);
        int64_t n = AS_INT(v);
        bool ok = true;
        switch (kind) {
        case 'b': ok = n >= -128 && n <= 127; break;
        case 'B': ok = n >= 0 && n <= 255; break;
        case 'h': ok = n >= -32768 && n <= 32767; break;
        case 'H': ok = n >= 0 && n <= 65535; break;
        case 'i': ok = n >= INT32_MIN && n <= INT32_MAX; break;
        case 'I': ok = n >= 0 && n <= (int64_t)UINT32_MAX; break;
        default: break;
        }
        if (!ok) {
            return jaiThrow(vm.cValueError, "bytes_wpack(): %lld does not fit format '%c'",
                            (long long)n, kind);
        }
        bits = (uint64_t)n;
    }
    }
    return wirePutScalar(scalarWidth(kind), bits);
}

static bool wireEncodeString(Value v, bool wide) {
    if (!IS_STRING(v)) return wireBadValue(wide ? 'W' : 'S', v);
    ObjString *s = AS_STRING(v);
    if (!wide || !gWriter.cdr) {
        size_t extra = gWriter.cdr ? 1 : 0;
        if (!wireEncodeScalar('I', INT_VAL((int64_t)s->length + (int64_t)extra))) return false;
        if (!wirePutRaw(s->chars, s->length)) return false;
        if (extra) {
            uint8_t zero = 0;
            return wirePutRaw(&zero, 1);
        }
        return true;
    }
    uint32_t units = jaiStringScalarCount(s);
    if (!wireEncodeScalar('I', INT_VAL((int64_t)units))) return false;
    const unsigned char *p = (const unsigned char *)s->chars;
    const unsigned char *end = p + s->length;
    while (p < end) {
        uint32_t cp;
        int n;
        if (*p < 0x80) { cp = *p; n = 1; }
        else if (*p < 0xE0) { cp = *p & 0x1F; n = 2; }
        else if (*p < 0xF0) { cp = *p & 0x0F; n = 3; }
        else { cp = *p & 0x07; n = 4; }
        for (int i = 1; i < n && p + i < end; i++) cp = (cp << 6) | (p[i] & 0x3F);
        p += n;
        if (!wirePutScalar(4, cp)) return false;
    }
    gWriter.ahead += 4;
    return true;
}

static bool wireEncodeArray(char kind, int64_t count, bool sequence, Value v) {
    int64_t have;
    ObjList *list = NULL;
    ObjBytes *bytes = NULL;
    if (IS_LIST(v)) { list = AS_LIST(v); have = list->count; }
    else if (IS_BYTES(v) && kind == 'B') { bytes = AS_BYTES(v); have = bytes->length; }
    else return jaiThrow(vm.cTypeError, "bytes_wpack(): an array of '%c' needs a list%s, got %s",
                         kind, kind == 'B' ? " or bytes" : "", jaiTypeNameStatic(v));
    if (sequence) {
        if (!wireEncodeScalar('I', INT_VAL(have))) return false;
    } else if (have != count) {
        return jaiThrow(vm.cValueError, "bytes_wpack(): an array of %lld has %lld elements",
                        (long long)count, (long long)have);
    }
    if (bytes != NULL) return wirePutRaw(bytes->data, bytes->length);
    if (kind == 'S' || kind == 'W') {
        for (int64_t i = 0; i < have; i++) {
            if (!wireEncodeString(jaiListGet(list, (int)i), kind == 'W')) return false;
        }
        return true;
    }
    size_t width = scalarWidth(kind);
    if (have == 0) {
        wireCalcPad(width);
        return true;
    }
    if (width > 1 && !wirePad(width)) return false;
    if (kind == 'd' && list->stg == LIST_STORE_F64) {
        if (!wireReserve((size_t)have * 8)) return false;
        memcpy(gWriter.data + gWriter.length, list->items, (size_t)have * 8);
        gWriter.length += (size_t)have * 8;
        return true;
    }
    for (int64_t i = 0; i < have; i++) {
        if (!wireEncodeScalar(kind, jaiListGet(list, (int)i))) return false;
    }
    return true;
}

static bool wireBegin(int64_t mode) {
    WireWriter *w = &gWriter;
    w->length = 0;
    w->cdr = mode == 1 || mode == 2;
    w->pad4 = mode == 2;
    w->origin = 0;
    w->ahead = 0;
    if (w->cdr) {
        static const uint8_t header[4] = {0, 1, 0, 0};
        if (!wirePutRaw(header, 4)) return false;
        w->origin = 4;
    }
    return true;
}

static bool primWBegin(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t mode;
    if (!jaiArgInt(args[0], 0, "bytes_wbegin", &mode)) return false;
    if (!wireBegin(mode)) return false;
    *out = NULL_VAL;
    return true;
}

static bool wirePack(ObjString *fmt, ObjList *values) {
    const char *p = fmt->chars;
    const char *end = p + fmt->length;
    int next = 0;
    while (p < end) {
        int64_t count = -1;
        bool sequence = false;
        if (*p == '*') { sequence = true; p++; }
        else if (*p >= '0' && *p <= '9') {
            count = 0;
            while (p < end && *p >= '0' && *p <= '9') count = count * 10 + (*p++ - '0');
        }
        if (p >= end) return jaiThrow(vm.cValueError, "bytes_wpack(): format ends after a count");
        char kind = *p++;
        if (kind == 'x') {
            uint8_t zero = 0;
            for (int64_t i = 0; i < (count < 0 ? 1 : count); i++) {
                if (!wirePutRaw(&zero, 1)) return false;
            }
            continue;
        }
        if (next >= values->count) {
            return jaiThrow(vm.cValueError, "bytes_wpack(): format wants more than the %d values given",
                            values->count);
        }
        Value v = jaiListGet(values, next++);
        bool ok;
        if (sequence || count >= 0) {
            ok = wireEncodeArray(kind, count, sequence, v);
        } else if (kind == 'S' || kind == 'W') {
            ok = wireEncodeString(v, kind == 'W');
        } else if (scalarWidth(kind) != 0) {
            ok = wireEncodeScalar(kind, v);
        } else {
            return jaiThrow(vm.cValueError, "bytes_wpack(): unknown format character '%c'", kind);
        }
        if (!ok) return false;
    }
    if (next != values->count) {
        return jaiThrow(vm.cValueError, "bytes_wpack(): format used %d of the %d values given", next,
                        values->count);
    }
    return true;
}

static bool primWPack(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *fmt;
    ObjList *values;
    if (!jaiArgString(args[0], 0, "bytes_wpack", &fmt)) return false;
    if (!jaiArgList(args[1], 1, "bytes_wpack", &values)) return false;
    if (!wirePack(fmt, values)) return false;
    *out = NULL_VAL;
    return true;
}

static bool wireFinish(Value *out) {
    if (gWriter.cdr) {
        size_t target = gWriter.length + gWriter.ahead;
        if (gWriter.pad4) target = (target + 3) & ~(size_t)3;
        size_t pad = target - gWriter.length;
        if (!wireReserve(pad)) return false;
        memset(gWriter.data + gWriter.length, 0, pad);
        gWriter.length += pad;
    }
    ObjBytes *b = jaiBytesNew(gWriter.data, gWriter.length);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

static bool primPack(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t mode;
    ObjString *fmt;
    ObjList *values;
    if (!jaiArgInt(args[0], 0, "bytes_pack", &mode)) return false;
    if (!jaiArgString(args[1], 1, "bytes_pack", &fmt)) return false;
    if (!jaiArgList(args[2], 2, "bytes_pack", &values)) return false;
    if (!wireBegin(mode) || !wirePack(fmt, values)) return false;
    return wireFinish(out);
}

static bool primWEnd(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    return wireFinish(out);
}

typedef struct {
    const uint8_t *data;
    size_t         length;
    size_t         pos;
    size_t         origin;
    bool           cdr;
} WireReader;

static bool rdNeed(WireReader *r, size_t n) {
    if (r->pos > r->length || n > r->length - r->pos) {
        return jaiThrow(vm.cValueError, "bytes_unpack(): buffer ends at byte %zu, %zu more needed at %zu",
                        r->length, n, r->pos);
    }
    return true;
}

static void rdAlign(WireReader *r, size_t width) {
    if (r->cdr && width > 1) {
        size_t rel = r->pos - r->origin;
        r->pos += (width - (rel & (width - 1))) & (width - 1);
    }
}

static uint64_t rdBits(WireReader *r, size_t width) {
    uint64_t bits = 0;
    for (size_t i = 0; i < width; i++) bits |= (uint64_t)r->data[r->pos + i] << (8 * i);
    r->pos += width;
    return bits;
}

static Value rdValue(char kind, uint64_t bits) {
    switch (kind) {
    case '?': return BOOL_VAL(bits != 0);
    case 'b': return INT_VAL((int8_t)bits);
    case 'B': return INT_VAL((uint8_t)bits);
    case 'h': return INT_VAL((int16_t)bits);
    case 'H': return INT_VAL((uint16_t)bits);
    case 'i': return INT_VAL((int32_t)bits);
    case 'I': return INT_VAL((uint32_t)bits);
    case 'f': {
        uint32_t u = (uint32_t)bits;
        float f;
        memcpy(&f, &u, 4);
        return FLOAT_VAL((double)f);
    }
    case 'd': {
        double d;
        memcpy(&d, &bits, 8);
        return FLOAT_VAL(d);
    }
    default: return INT_VAL((int64_t)bits);
    }
}

static bool rdScalar(WireReader *r, char kind, Value *out) {
    size_t width = scalarWidth(kind);
    rdAlign(r, width);
    if (!rdNeed(r, width)) return false;
    *out = rdValue(kind, rdBits(r, width));
    return true;
}

static bool rdString(WireReader *r, bool wide, Value *out) {
    Value lenValue;
    if (!rdScalar(r, 'I', &lenValue)) return false;
    size_t n = (size_t)AS_INT(lenValue);
    if (wide && r->cdr) {
        if (n > (r->length - r->pos) / 4) {
            return jaiThrow(vm.cValueError,
                            "bytes_unpack(): wstring of %zu characters at byte %zu runs past the %zu bytes",
                            n, r->pos, r->length);
        }
        char *buf = (char *)malloc(n * 4 + 1);
        if (buf == NULL) return jaiThrow(vm.cRuntimeError, "bytes_unpack(): out of memory");
        size_t len = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t cp = (uint32_t)rdBits(r, 4);
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                free(buf);
                return jaiThrow(vm.cValueError,
                                "bytes_unpack(): wstring character %zu is not a Unicode scalar value (0x%X)",
                                i, (unsigned)cp);
            }
            if (cp < 0x80) buf[len++] = (char)cp;
            else if (cp < 0x800) { buf[len++] = (char)(0xC0 | (cp >> 6)); buf[len++] = (char)(0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) { buf[len++] = (char)(0xE0 | (cp >> 12)); buf[len++] = (char)(0x80 | ((cp >> 6) & 0x3F)); buf[len++] = (char)(0x80 | (cp & 0x3F)); }
            else { buf[len++] = (char)(0xF0 | ((cp >> 18) & 0x07)); buf[len++] = (char)(0x80 | ((cp >> 12) & 0x3F)); buf[len++] = (char)(0x80 | ((cp >> 6) & 0x3F)); buf[len++] = (char)(0x80 | (cp & 0x3F)); }
        }
        if (!jaiUtf8Validate(buf, len)) {
            free(buf);
            return jaiThrow(vm.cValueError, "bytes_unpack(): wstring is not valid UTF-8");
        }
        ObjString *s = jaiStringNew(buf, len);
        free(buf);
        if (s == NULL) return false;
        *out = OBJ_VAL(s);
        return true;
    }
    if (!rdNeed(r, n)) return false;
    size_t bytes = n;
    if (r->cdr) {
        if (n == 0 || r->data[r->pos + n - 1] != 0) {
            return jaiThrow(vm.cValueError, "bytes_unpack(): string at byte %zu is not NUL terminated",
                            r->pos);
        }
        bytes = n - 1;
    }
    if (!jaiUtf8Validate((const char *)r->data + r->pos, bytes)) {
        return jaiThrow(vm.cValueError, "bytes_unpack(): string at byte %zu is not valid UTF-8", r->pos);
    }
    ObjString *s = jaiStringNew((const char *)r->data + r->pos, bytes);
    if (s == NULL) return false;
    r->pos += n;
    *out = OBJ_VAL(s);
    return true;
}

static bool rdArray(WireReader *r, char kind, int64_t count, bool sequence, Value *out) {
    if (sequence) {
        Value c;
        if (!rdScalar(r, 'I', &c)) return false;
        count = AS_INT(c);
    }
    size_t width = scalarWidth(kind);
    if (kind == 'B') {
        if (!rdNeed(r, (size_t)count)) return false;
        ObjBytes *b = jaiBytesNew(r->data + r->pos, (size_t)count);
        if (b == NULL) return false;
        r->pos += (size_t)count;
        *out = OBJ_VAL(b);
        return true;
    }
    if (r->pos > r->length || count > (int64_t)(r->length - r->pos)) {
        return jaiThrow(vm.cValueError, "bytes_unpack(): %lld elements at byte %zu run past the %zu bytes",
                        (long long)count, r->pos, r->length);
    }
    ObjList *list = jaiListNew((int)count);
    if (list == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(list));
    if (width != 0) {
        uint8_t kindTag = (kind == 'f' || kind == 'd') ? FIELD_KIND_FLOAT
                         : kind == '?' ? FIELD_KIND_BOOL : FIELD_KIND_INT;
        jaiListSpecialise(list, kindTag);
        if (count > 0 && !jaiListReserveExact(list, (int)count)) { jaiGCPopRoot(); return false; }
        if (count > 0) rdAlign(r, width);
        if (!rdNeed(r, (size_t)count * width)) { jaiGCPopRoot(); return false; }
        for (int64_t i = 0; i < count; i++) {
            jaiListPut(list, (int)i, rdValue(kind, rdBits(r, width)));
        }
        list->count = (int)count;
        list->version++;
    } else {
        for (int64_t i = 0; i < count; i++) {
            Value s;
            if (!rdString(r, kind == 'W', &s)) { jaiGCPopRoot(); return false; }
            jaiGCPushRoot(s);
            jaiListPush(list, s);
            jaiGCPopRoot();
        }
    }
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool primUnpack(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *fmt;
    int64_t pos, mode;
    if (!jaiArgString(args[0], 0, "bytes_unpack", &fmt)) return false;
    if (!IS_BYTES(args[1])) {
        return jaiThrow(vm.cTypeError, "bytes_unpack(): expected bytes, got %s", jaiTypeNameStatic(args[1]));
    }
    if (!jaiArgInt(args[2], 2, "bytes_unpack", &pos)) return false;
    if (!jaiArgInt(args[3], 3, "bytes_unpack", &mode)) return false;
    ObjBytes *b = AS_BYTES(args[1]);
    if (pos < 0 || (size_t)pos > b->length) {
        return jaiThrow(vm.cValueError, "bytes_unpack(): start %lld is outside the %u bytes",
                        (long long)pos, b->length);
    }
    WireReader r = {b->data, b->length, (size_t)pos, mode == 1 ? 4 : 0, mode == 1};
    ObjList *result = jaiListNew(8);
    if (result == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(result));
    const char *p = fmt->chars;
    const char *end = p + fmt->length;
    while (p < end) {
        int64_t count = -1;
        bool sequence = false;
        if (*p == '*') { sequence = true; p++; }
        else if (*p >= '0' && *p <= '9') {
            count = 0;
            while (p < end && *p >= '0' && *p <= '9') count = count * 10 + (*p++ - '0');
        }
        if (p >= end) { jaiGCPopRoot(); return jaiThrow(vm.cValueError, "bytes_unpack(): format ends after a count"); }
        char kind = *p++;
        if (kind == 'x') {
            size_t n = count < 0 ? 1 : (size_t)count;
            if (!rdNeed(&r, n)) { jaiGCPopRoot(); return false; }
            r.pos += n;
            continue;
        }
        Value v;
        bool ok;
        if (sequence || count >= 0) ok = rdArray(&r, kind, count, sequence, &v);
        else if (kind == 'S' || kind == 'W') ok = rdString(&r, kind == 'W', &v);
        else if (scalarWidth(kind) != 0) ok = rdScalar(&r, kind, &v);
        else { jaiGCPopRoot(); return jaiThrow(vm.cValueError, "bytes_unpack(): unknown format character '%c'", kind); }
        if (!ok) { jaiGCPopRoot(); return false; }
        if (IS_OBJ(v)) jaiGCPushRoot(v);
        jaiListPush(result, v);
        if (IS_OBJ(v)) jaiGCPopRoot();
    }
    jaiListPush(result, INT_VAL((int64_t)r.pos));
    jaiGCPopRoot();
    *out = OBJ_VAL(result);
    return true;
}

static const uint32_t kSha256K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256Block(uint32_t h[8], const uint8_t *block) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = (uint32_t)block[i * 4] << 24 | (uint32_t)block[i * 4 + 1] << 16 |
               (uint32_t)block[i * 4 + 2] << 8 | block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = hh + (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25)) + ((e & f) ^ (~e & g)) +
                      kSha256K[i] + w[i];
        uint32_t t2 = (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static bool primSha256(int argc, Value *args, Value *out) {
    (void)argc;
    const uint8_t *data;
    size_t length;
    if (IS_BYTES(args[0])) { data = AS_BYTES(args[0])->data; length = AS_BYTES(args[0])->length; }
    else if (IS_STRING(args[0])) { data = (const uint8_t *)AS_STRING(args[0])->chars; length = AS_STRING(args[0])->length; }
    else return jaiThrow(vm.cTypeError, "bytes_sha256(): expected bytes or str, got %s", jaiTypeNameStatic(args[0]));
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    size_t full = length / 64;
    for (size_t i = 0; i < full; i++) sha256Block(h, data + i * 64);
    uint8_t tail[128];
    size_t rest = length - full * 64;
    memcpy(tail, data + full * 64, rest);
    tail[rest++] = 0x80;
    size_t padded = rest <= 56 ? 64 : 128;
    memset(tail + rest, 0, padded - rest);
    uint64_t bits = (uint64_t)length * 8;
    for (int i = 0; i < 8; i++) tail[padded - 1 - i] = (uint8_t)(bits >> (8 * i));
    sha256Block(h, tail);
    if (padded == 128) sha256Block(h, tail + 64);
    uint8_t digest[32];
    for (int i = 0; i < 8; i++) {
        digest[i * 4] = (uint8_t)(h[i] >> 24);
        digest[i * 4 + 1] = (uint8_t)(h[i] >> 16);
        digest[i * 4 + 2] = (uint8_t)(h[i] >> 8);
        digest[i * 4 + 3] = (uint8_t)h[i];
    }
    ObjBytes *b = jaiBytesNew(digest, 32);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

static bool primJoinRanges(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *parts, *starts, *lens;
    if (!jaiArgList(args[0], 0, "bytes_join_ranges", &parts)) return false;
    if (!jaiArgList(args[1], 1, "bytes_join_ranges", &starts)) return false;
    if (!jaiArgList(args[2], 2, "bytes_join_ranges", &lens)) return false;
    if (starts->count != parts->count || lens->count != parts->count) {
        return jaiThrow(vm.cValueError, "bytes_join_ranges(): %d parts, %d starts and %d lengths",
                        parts->count, starts->count, lens->count);
    }
    size_t total = 0;
    for (int i = 0; i < parts->count; i++) {
        Value p = jaiListGet(parts, i), s = jaiListGet(starts, i), n = jaiListGet(lens, i);
        if (!IS_BYTES(p) || !IS_INT(s) || !IS_INT(n)) {
            return jaiThrow(vm.cTypeError, "bytes_join_ranges(): part %d needs bytes, an int start and an int length", i);
        }
        int64_t st = AS_INT(s), ln = AS_INT(n);
        if (st < 0 || ln < 0 || (uint64_t)(st + ln) > AS_BYTES(p)->length) {
            return jaiThrow(vm.cValueError, "bytes_join_ranges(): range %lld+%lld of part %d is outside its %u bytes",
                            (long long)st, (long long)ln, i, AS_BYTES(p)->length);
        }
        total += (size_t)ln;
    }
    uint8_t *buf = (uint8_t *)malloc(total > 0 ? total : 1);
    if (buf == NULL) return jaiThrow(vm.cRuntimeError, "bytes_join_ranges(): out of memory");
    size_t at = 0;
    for (int i = 0; i < parts->count; i++) {
        ObjBytes *p = AS_BYTES(jaiListGet(parts, i));
        size_t ln = (size_t)AS_INT(jaiListGet(lens, i));
        memcpy(buf + at, p->data + AS_INT(jaiListGet(starts, i)), ln);
        at += ln;
    }
    ObjBytes *b = jaiBytesNew(buf, total);
    free(buf);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

void jaiWireRegisterPrimitives(ObjModule *ns) {
    jaiStrDefinePrim(ns, "bytes_join_ranges", primJoinRanges, 3, 3);
    jaiStrDefinePrim(ns, "bytes_sha256", primSha256, 1, 1);
    jaiStrDefinePrim(ns, "bytes_wbegin", primWBegin, 1, 1);
    jaiStrDefinePrim(ns, "bytes_wpack", primWPack, 2, 2);
    jaiStrDefinePrim(ns, "bytes_wend", primWEnd, 0, 0);
    jaiStrDefinePrim(ns, "bytes_pack", primPack, 3, 3);
    jaiStrDefinePrim(ns, "bytes_unpack", primUnpack, 4, 4);
}
