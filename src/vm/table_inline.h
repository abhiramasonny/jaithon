// Inlined string probes for the hot paths: compiled-tier dict leaves and the f-string intern lookup.
#ifndef JAI_TABLE_INLINE_H
#define JAI_TABLE_INLINE_H

#include "vm/object/object.h"
#include "vm/table.h"
#include "vm/vm.h"

#define JAI_ENTRY_EMPTY_ORDER (-2)

JAI_INLINE JaiEntry *jaiTableFindStrQuick(JaiTable *t, ObjString *key) {
    if (t->count == 0) return NULL;

    const uint64_t hash = key->hash;
    if (JAI_UNLIKELY(hash == 0)) return JAI_TABLE_SLOW;
    const uint32_t mask = (uint32_t)t->capacity - 1;
    uint32_t index = (uint32_t)hash & mask;
    JaiEntry *const entries = t->entries;

    for (;;) {
        JaiEntry *const e = entries + index;
        const int state = e->order;

        if (state == JAI_ENTRY_EMPTY_ORDER) return NULL;
        if (state >= 0 && e->hash == hash) {
            const Value stored = e->key;
            if (jaiValueType(stored) == VAL_OBJ && AS_OBJ(stored) == (Obj *)key)
                return e;
            return JAI_TABLE_SLOW;
        }

        index = (index + 1) & mask;
    }
}

JAI_INLINE JaiEntry *jaiTableFindIntQuick(JaiTable *t, int64_t key,
                                          uint64_t hash) {
    if (t->count == 0) return NULL;

    const uint32_t mask = (uint32_t)t->capacity - 1;
    uint32_t index = (uint32_t)hash & mask;
    JaiEntry *const entries = t->entries;

    for (;;) {
        JaiEntry *const e = entries + index;
        const int state = e->order;

        if (state == JAI_ENTRY_EMPTY_ORDER) return NULL;
        if (state >= 0 && e->hash == hash) {
            const Value stored = e->key;
            if (jaiValueType(stored) == VAL_INT && AS_INT(stored) == key)
                return e;
            return JAI_TABLE_SLOW;
        }

        index = (index + 1) & mask;
    }
}

JAI_INLINE bool jaiInternBytesEqual(const char *a, const char *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t x, y;
        memcpy(&x, a + i, 8);
        memcpy(&y, b + i, 8);
        if (x != y) return false;
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

JAI_INLINE ObjString *jaiInternProbeInline(const char *chars, size_t length,
                                           uint64_t hash, uint64_t fp,
                                           bool viaMemcmp) {
    JaiTable *const t = &jaiInternTableStorage;
    if (t->count == 0) return NULL;

    const uint32_t mask = (uint32_t)t->capacity - 1;
    uint32_t index = (uint32_t)hash & mask;
    JaiEntry *const entries = t->entries;

    for (;;) {
        JaiEntry *const e = entries + index;
        const int state = e->order;

        if (state == JAI_ENTRY_EMPTY_ORDER) return NULL;

        if (state >= 0 && e->hash == hash &&
            (uint64_t)AS_INT(e->value) == fp) {
            JAI_ASSERT(IS_STRING(e->key), "intern table holds only strings");
            ObjString *const s = (ObjString *)AS_OBJ(e->key);

            if (length <= 7 ||
                ((size_t)s->length == length &&
                 (viaMemcmp ? memcmp(s->chars, chars, length) == 0
                            : jaiInternBytesEqual(s->chars, chars, length)))) {
                if (JAI_UNLIKELY(jaiGCMarking)) return jaiGCShadeHit(s);
                return s;
            }
        }

        index = (index + 1) & mask;
    }
}

#endif
