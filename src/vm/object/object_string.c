// ObjString: allocation, the intern policy, concatenation and Python-style slicing.
// Also the ObjStrBuf append buffer that keeps `text = text + piece` loops linear.

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"
#include "vm/table.h"
#include "vm/table_inline.h"
#include "vm/vm.h"

static ObjString *allocString(size_t length) {
    ObjString *s = (ObjString *)jaiAllocateObjectRaw(JAI_STRING_ALLOC(length),
                                                     OBJ_STRING);
    s->chars = (char *)(s + 1);
    s->owner = NULL;
    JAI_STR_UNTERMINATED(s) = false;
    s->length = (uint32_t)length;
    s->scalars = UINT32_MAX;
    s->cursorScalar = 0;
    s->cursorByte = 0;
    s->hash = 0;
    JAI_STR_INTERNED(s) = false;
    s->chars[length] = '\0';
    return s;
}

JAI_INLINE void copyChars(char *dst, const char *src, size_t n) {
    if (n >= 8 && n <= 16) {
        uint64_t a, b;
        memcpy(&a, src, 8);
        memcpy(&b, src + n - 8, 8);
        memcpy(dst, &a, 8);
        memcpy(dst + n - 8, &b, 8);
    } else if (n >= 4 && n < 8) {
        uint32_t a, b;
        memcpy(&a, src, 4);
        memcpy(&b, src + n - 4, 4);
        memcpy(dst, &a, 4);
        memcpy(dst + n - 4, &b, 4);
    } else if (n > 16) {
        memcpy(dst, src, n);
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = src[i];
    }
}

static inline void internString(ObjString *s) {
    JAI_STR_INTERNED(s) = true;
    jaiGCPushRoot(OBJ_VAL(s));
    jaiInternTableAdd(s);
    jaiGCPopRoot();
}

ObjString *jaiStringIntern(const char *chars, size_t length) {
    if (length > UINT32_MAX) {
        jaiThrow(vm.cValueError,
                 "string of %zu bytes exceeds the maximum length", length);
        return NULL;
    }

    const uint64_t hash = jaiHashBytes(chars, length);
    ObjString *found = jaiInternTableFind(chars, length, hash);
    if (found != NULL) return found;

    ObjString *s = allocString(length);
    copyChars(s->chars, chars, length);
    s->hash = hash;
    internString(s);
    return s;
}

ObjString *jaiStringInternC(const char *cstr) {
    return jaiStringIntern(cstr, cstr == NULL ? 0 : strlen(cstr));
}

ObjString *jaiStringCanonical(ObjString *s) {
    if (s == NULL || JAI_STR_INTERNED(s)) return s;
    uint64_t hash = jaiStringHash(s);
    ObjString *found = jaiInternTableFind(s->chars, s->length, hash);
    if (found != NULL) return found;
    internString(s);
    return s;
}

static inline bool runtimeInternable(size_t length) {
    return length <= JAI_INTERN_MAX &&
           jaiInternTableCount() < JAI_INTERN_SOFT_CAP;
}

ObjString *jaiAsciiChars[128];

void jaiMarkAsciiChars(void) {
    for (unsigned i = 0; i < 128; ++i) {
        if (jaiAsciiChars[i] != NULL)
            jaiGCMarkObject((Obj *)jaiAsciiChars[i]);
    }
}

void jaiAsciiCharsFill(void) {
    for (unsigned i = 0; i < 128; ++i) (void)jaiStringChar((unsigned char)i);
}

void jaiAsciiCharsReset(void) {
    for (unsigned i = 0; i < 128; ++i) jaiAsciiChars[i] = NULL;
}

ObjString *jaiStringChar(unsigned char c) {
    if (c >= 128) return NULL;

    ObjString *cached = jaiAsciiChars[c];
    if (cached != NULL) return cached;

    const char one = (char)c;
    const uint64_t hash = jaiHashBytes(&one, 1);
    cached = jaiInternTableFind(&one, 1, hash);

    if (cached == NULL) {
        cached = allocString(1);
        cached->chars[0] = one;
        cached->hash = hash;
        internString(cached);
    }

    jaiAsciiChars[c] = cached;
    return cached;
}

ObjString *jaiStringNew(const char *chars, size_t length) {
    if (length == 1 && (unsigned char)chars[0] < 128)
        return jaiStringChar((unsigned char)chars[0]);

    if (length > UINT32_MAX) {
        jaiThrow(vm.cValueError,
                 "string of %zu bytes exceeds the maximum length", length);
        return NULL;
    }

    bool insert = false;
    uint64_t hash = 0;

    if (runtimeInternable(length)) {
        hash = jaiHashBytes(chars, length);
        ObjString *found = jaiInternTableFind(chars, length, hash);
        if (found != NULL) return found;
        insert = true;
    }

    ObjString *s = allocString(length);
    copyChars(s->chars, chars, length);
    s->hash = hash;
    if (insert) internString(s);
    return s;
}

ObjString *jaiStringTake(char *chars, size_t length) {
    if (length > UINT32_MAX) {
        (void)jaiRealloc(chars, length + 1, 0);
        jaiThrow(vm.cValueError,
                 "string of %zu bytes exceeds the maximum length", length);
        return NULL;
    }

    if (length == 1 && (unsigned char)chars[0] < 128) {
        const unsigned char c = (unsigned char)chars[0];
        (void)jaiRealloc(chars, length + 1, 0);
        return jaiStringChar(c);
    }

    bool insert = false;
    uint64_t hash = 0;

    if (runtimeInternable(length)) {
        hash = jaiHashBytes(chars, length);
        ObjString *found = jaiInternTableFind(chars, length, hash);
        if (found != NULL) {
            (void)jaiRealloc(chars, length + 1, 0);
            return found;
        }
        insert = true;
    }

    ObjString *s = allocString(length);
    copyChars(s->chars, chars, length);
    s->hash = hash;
    (void)jaiRealloc(chars, length + 1, 0);
    if (insert) internString(s);
    return s;
}

static ObjStrBuf *strBufNew(size_t capacity) {
    if (capacity > UINT32_MAX) capacity = UINT32_MAX;

    ObjStrBuf *b = (ObjStrBuf *)jaiAllocateObjectRaw(
        sizeof(ObjStrBuf) + capacity + 1, OBJ_STRBUF);
    b->capacity = (uint32_t)capacity;
    b->used = 0;
    b->data[0] = '\0';
    return b;
}

static ObjString *strSliceOver(ObjStrBuf *buf, size_t length) {
    ObjString *s = (ObjString *)jaiAllocateObjectRaw(sizeof(ObjString),
                                                     OBJ_STRING);
    s->chars = buf->data;
    s->owner = buf;
    s->length = (uint32_t)length;
    s->scalars = UINT32_MAX;
    s->cursorScalar = 0;
    s->cursorByte = 0;
    s->hash = 0;
    JAI_STR_INTERNED(s) = false;
    JAI_STR_UNTERMINATED(s) = false;
    return s;
}

ObjString *jaiStringTerminated(ObjString *s) {
    if (!JAI_STR_UNTERMINATED(s)) return s;
    return jaiStringNew(s->chars, s->length);
}

const char *jaiStringCStr(ObjString *s) {
    ObjString *terminated = jaiStringTerminated(s);
    return terminated != NULL ? terminated->chars : "";
}

ObjString *jaiStringConcat(ObjString *a, ObjString *b) {
    size_t length = (size_t)a->length + (size_t)b->length;
    if (length > UINT32_MAX) {
        jaiThrow(vm.cOverflowError, "concatenated string of %zu bytes exceeds "
                 "the maximum length", length);
        return NULL;
    }
    if (length == 0) return jaiStringIntern("", 0);

    if (length <= JAI_INTERN_MAX) {
        char buf[JAI_INTERN_MAX];
        memcpy(buf, a->chars, a->length);
        memcpy(buf + a->length, b->chars, b->length);
        return jaiStringNew(buf, length);
    }

    jaiGCPushRoot(OBJ_VAL(a));
    jaiGCPushRoot(OBJ_VAL(b));

    ObjStrBuf *buf = a->owner;
    if (buf != NULL && buf->used == a->length && buf->capacity >= length) {
        memcpy(buf->data + a->length, b->chars, b->length);
        buf->used = (uint32_t)length;
        buf->data[length] = '\0';
        JAI_STR_UNTERMINATED(a) = true;
        ObjString *grown = strSliceOver(buf, length);
        jaiGCPopRoots(2);
        return grown;
    }

    {
        size_t want;
        if (length < 32) {
            want = 64;
        } else if (length <= (size_t)UINT32_MAX / 2u) {
            want = length * 2u;
        } else {
            want = length;
        }
        ObjStrBuf *fresh = strBufNew(want);
        if (fresh != NULL) {
            jaiGCPushRoot(OBJ_VAL(fresh));
            memcpy(fresh->data, a->chars, a->length);
            memcpy(fresh->data + a->length, b->chars, b->length);
            fresh->used = (uint32_t)length;
            fresh->data[length] = '\0';
            ObjString *made = strSliceOver(fresh, length);
            jaiGCPopRoots(3);
            return made;
        }
    }

    ObjString *s = allocString(length);
    memcpy(s->chars, a->chars, a->length);
    memcpy(s->chars + a->length, b->chars, b->length);
    jaiGCPopRoots(2);
    return s;
}

ObjString *jaiStringFromParts(const char *const *runs, const uint32_t *lens,
                              int count, size_t total) {
    if (total > UINT32_MAX) {
        jaiThrow(vm.cOverflowError, "formatted string of %zu bytes exceeds the "
                 "maximum length", total);
        return NULL;
    }
    if (total == 0) return jaiStringIntern("", 0);

    if (runtimeInternable(total)) {
        char buf[JAI_INTERN_MAX];
        size_t o = 0;

        for (int i = 0; i < count; i++) {
            const char *const src = runs[i];
            for (uint32_t j = 0, n = lens[i]; j < n; ++j)
                buf[o++] = src[j];
        }
        return jaiStringNew(buf, total);
    }

    ObjString *s = allocString(total);
    char *dst = s->chars;
    for (int i = 0; i < count; ++i) {
        const uint32_t len = lens[i];
        if (len == 0) continue;
        if (len <= 8) {
            const char *const src = runs[i];
            for (uint32_t j = 0; j < len; ++j) *dst++ = src[j];
        } else {
            memcpy(dst, runs[i], len);
            dst += len;
        }
    }
    return s;
}

ObjString *jaiStringReserve(size_t length) {
    if (length > UINT32_MAX) {
        jaiThrow(vm.cValueError, "string of %zu bytes exceeds the maximum length",
                 length);
        return NULL;
    }
    return allocString(length);
}

ObjString *jaiStringSeal(ObjString *s) {
    if (s == NULL) return NULL;

    if (s->length == 1 && (unsigned char)s->chars[0] < 128)
        return jaiStringChar((unsigned char)s->chars[0]);

    if (!runtimeInternable(s->length))
        return s;

    const uint64_t hash = jaiHashBytes(s->chars, s->length);
    ObjString *found = jaiInternTableFind(s->chars, s->length, hash);
    if (found != NULL) return found;

    s->hash = hash;
    internString(s);
    return s;
}

uint32_t jaiStringScalarCount(ObjString *s) {
    uint32_t count = s->scalars;
    if (count == UINT32_MAX) {
        count = (uint32_t)jaiUtf8Length(s->chars, s->length);
        s->scalars = count;
    }
    return count;
}

bool jaiStringEqualsSlow(const ObjString *a, const ObjString *b) {
    if (a == b) return true;

    const uint32_t length = a->length;
    if (length != b->length) return false;
    if (length == 0) return true;

    if (jaiStringHash((ObjString *)a) != jaiStringHash((ObjString *)b))
        return false;

    return memcmp(a->chars, b->chars, length) == 0;
}

static uint32_t *buildScalarOffsets(const ObjString *s, int64_t n) {
    uint32_t *offsets = JAI_ALLOC(uint32_t, (size_t)n + 1);
    const char *p = s->chars;
    const char *const end = p + s->length;
    int64_t i = 0;

    while (p < end && i < n) {
        offsets[i++] = (uint32_t)(p - s->chars);

        if ((unsigned char)*p < 0x80u) {
            ++p;
        } else {
            int len = 1;
            (void)jaiUtf8Decode(p, end, &len);
            p += len;
        }
    }

    while (i <= n) offsets[i++] = s->length;
    return offsets;
}

ObjString *jaiStringSliceLeaf(ObjString *s, int64_t start, int64_t stop,
                              int64_t flags) {
    const uint32_t len = s->length;
    if (s->scalars != len || len == 0) return NULL;
    const int64_t n = (int64_t)len;
    if ((flags & 1) == 0) start = 0;
    if ((flags & 2) == 0) stop = n;
    if (start < 0) start = start < -n ? 0 : start + n;
    else if (start > n) start = n;
    if (stop < 0) stop = stop < -n ? 0 : stop + n;
    else if (stop > n) stop = n;
    if (stop <= start) return NULL;

    const size_t count = (size_t)(stop - start);
    const char *const p = s->chars + start;
    if (count == 1) return jaiAsciiChars[(unsigned char)p[0]];
    if (count > JAI_INTERN_MAX ||
        jaiInternTableCount() >= JAI_INTERN_SOFT_CAP) {
        return NULL;
    }
    const uint64_t hash = jaiHashBytesInline(p, count);
    return jaiInternProbeInline(p, count, hash,
                                jaiInternFingerprint(p, count), false);
}

ObjString *jaiStringSlice(ObjString *s, int64_t start, int64_t stop,
                          int64_t step) {
    if (step == 0) {
        jaiThrow(vm.cValueError, "slice step cannot be zero");
        return NULL;
    }

    const int64_t n = (int64_t)jaiStringScalarCount(s);
    const int64_t count = sliceCount(n, &start, &stop, &step);
    if (count <= 0) return jaiStringIntern("", 0);

    const bool ascii = (int64_t)s->length == n;

    if (ascii && step == 1) {
        if (count == 1)
            return jaiStringChar((unsigned char)s->chars[start]);

        jaiGCPushRoot(OBJ_VAL(s));
        ObjString *result = jaiStringNew(s->chars + start, (size_t)count);
        jaiGCPopRoot();
        return result;
    }

    if (!ascii && step == 1) {
        const char *const end = s->chars + s->length;
        int64_t cursor = (int64_t)s->cursorScalar;
        const int64_t viaMemo = cursor <= start ? start - cursor : cursor - start;
        int64_t at = 0;
        const char *p = s->chars;

        if (viaMemo <= start) {
            at = cursor;
            p = s->chars + s->cursorByte;
        }

        for (; at < start && p < end; ++at) {
            if ((unsigned char)*p < 0x80u) {
                ++p;
            } else {
                int len = 1;
                (void)jaiUtf8Decode(p, end, &len);
                p += len;
            }
        }

        for (; at > start; --at) {
            do {
                --p;
            } while (p > s->chars &&
                     ((unsigned char)*p & 0xC0u) == 0x80u);
        }

        s->cursorScalar = (uint32_t)at;
        s->cursorByte = (uint32_t)(p - s->chars);

        const char *const from = p;
        for (int64_t i = 0; i < count && p < end; ++i) {
            if ((unsigned char)*p < 0x80u) {
                ++p;
            } else {
                int len = 1;
                (void)jaiUtf8Decode(p, end, &len);
                p += len;
            }
        }

        jaiGCPushRoot(OBJ_VAL(s));
        ObjString *result = jaiStringNew(from, (size_t)(p - from));
        jaiGCPopRoot();
        return result;
    }

    uint32_t *offsets = ascii ? NULL : buildScalarOffsets(s, n);

    size_t bytes;
    if (ascii) {
        bytes = (size_t)count;
    } else {
        bytes = 0;
        for (int64_t i = 0, idx = start; i < count; ++i, idx += step)
            bytes += (size_t)(offsets[idx + 1] - offsets[idx]);
    }

    jaiGCPushRoot(OBJ_VAL(s));
    ObjString *result = jaiStringReserve(bytes);
    jaiGCPopRoot();

    if (result == NULL) {
        if (offsets != NULL)
            JAI_FREE_ARRAY(uint32_t, offsets, (size_t)n + 1);
        return NULL;
    }

    char *dst = result->chars;
    if (ascii) {
        for (int64_t i = 0, idx = start; i < count; ++i, idx += step)
            *dst++ = s->chars[idx];
    } else {
        for (int64_t i = 0, idx = start; i < count; ++i, idx += step) {
            const size_t off = offsets[idx];
            const size_t len = (size_t)(offsets[idx + 1] - offsets[idx]);
            memcpy(dst, s->chars + off, len);
            dst += len;
        }
        JAI_FREE_ARRAY(uint32_t, offsets, (size_t)n + 1);
    }

    return jaiStringSeal(result);
}
