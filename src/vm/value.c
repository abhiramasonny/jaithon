// value.c houses value arrays and f-string formatting of Values.
#include <math.h>
#include <stdlib.h>

#include "vm/value.h"
#include "vm/object/object.h"
#include "vm/gc.h"
#include "vm/table.h"
#include "vm/table_inline.h"
#include "vm/vm.h"
#include "vm/value_internal.h"

void jaiValueArrayInit(ValueArray *a) { JAI_VEC_INIT(a); }
void jaiValueArrayFree(ValueArray *a) { JAI_VEC_FREE(Value, a); }
void jaiValueArrayPush(ValueArray *a, Value v) { JAI_VEC_PUSH(Value, a, v); }

static ObjString *formatViaBuffer(const Value *parts, int count) {
    JaiBuf buf;
    jaiBufInit(&buf);
    ValSink sink = {&buf, NULL};

    for (int i = 0; i < count; i++) {
        if (!renderValue(&sink, parts[i], false, true)) {
            jaiBufFree(&buf);
            return NULL;
        }
    }
    ObjString *out = jaiStringNew(buf.data != NULL ? (const char *)buf.data : "",
                                  buf.count);
    jaiBufFree(&buf);
    return out;
}

static bool fmtShortOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_FMT_SHORT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jaiValueFormatShortOn(void) { return fmtShortOn(); }

#define FMT_SHORT_BUF (JAI_STR_SHORT_MAX + JAI_INT_DIGITS + 8)

static const char fmtWords[3][8] = {"null", "true", "false"};

JAI_INLINE int64_t formatShortInto(const Value *parts, int count, char *buf) {
    size_t o = 0;

    for (int i = 0; i < count; i++) {
        const Value v = parts[i];
        const ValueType t = jaiValueType(v);
        if (JAI_LIKELY(t == VAL_INT)) {
            o += (size_t)writeInt64Inline(buf + o, AS_INT(v));
        } else if (t == VAL_OBJ) {
            if (!IS_STRING(v)) return -1;
            const ObjString *str = AS_STRING(v);
            const uint32_t n = str->length;
            if (n > JAI_STR_SHORT_MAX - o) return -1;
            const char *src = str->chars;
            for (uint32_t j = 0; j < n; ++j) buf[o + j] = src[j];
            o += n;
        } else if (t == VAL_BOOL || t == VAL_NULL) {
            const unsigned w = t == VAL_NULL ? 0u : AS_BOOL(v) ? 1u : 2u;
            memcpy(buf + o, fmtWords[w], 8);
            o += w == 2u ? 5u : 4u;
        } else {
            return -1;
        }
        if (o > JAI_STR_SHORT_MAX) return -1;
    }
    return (int64_t)o;
}

JAI_INLINE ObjString *formatShortProbe(char *buf, size_t o) {
    if (o < 2 || jaiInternTableCount() >= JAI_INTERN_SOFT_CAP) return NULL;
    memset(buf + o, 0, 8);
    const uint64_t hash = jaiHashBytesInline(buf, o);
    return jaiInternProbeInline(buf, o, hash,
                                jaiInternFingerprintPadded(buf, o), false);
}

// Allocates only when no collection is due, so it is safe to call as a leaf.
static JAI_NOINLINE ObjString *formatLeafBuilt(const char *buf, size_t o) {
    if (JAI_UNLIKELY(jaiGCWanted())) return NULL;
    return o == 0 ? jaiStringIntern("", 0) : jaiStringNew(buf, o);
}

ObjString *jaiValueFormatLeaf(const Value *parts, int64_t count) {
    if (count <= 0 || count > JAI_FMT_MAX_PARTS || !fmtShortOn()) return NULL;
    uint64_t words[(FMT_SHORT_BUF + 7) / 8];
    char *buf = (char *)words;
    const int64_t o = formatShortInto(parts, (int)count, buf);
    if (JAI_LIKELY(o >= 0)) {
        ObjString *found = formatShortProbe(buf, (size_t)o);
        if (JAI_LIKELY(found != NULL)) return found;
        return formatLeafBuilt(buf, (size_t)o);
    }
    return NULL;
}

JAI_INLINE bool fmtRun(char *buf, size_t *o, const Obj *run) {
    if (run == NULL) return true;
    if (run->type != OBJ_STRING) return false;
    const ObjString *str = (const ObjString *)run;
    const uint32_t n = str->length;
    if (n > JAI_STR_SHORT_MAX - *o) return false;
    const char *src = str->chars;
    for (uint32_t j = 0; j < n; ++j) buf[*o + j] = src[j];
    *o += n;
    return true;
}

#define FMT_SITE_FIRST  64u
#define FMT_SITE_BUDGET 256
#define FMT_SITE_MAX    ((uint64_t)JAI_INTERN_SOFT_CAP)
#define FMT_MEMO_TOTAL  ((uint64_t)1 << 16)
#define FMT_SITE_CAP    16384u

_Static_assert(offsetof(JaiFmtSite, entries) == JAI_FMT_SITE_ENTRIES &&
                   offsetof(JaiFmtSite, mask) == JAI_FMT_SITE_ENTRIES + 8 &&
                   offsetof(JaiFmtSite, budget) == JAI_FMT_SITE_BUDGET &&
                   offsetof(JaiFmtSite, leaf) == JAI_FMT_SITE_LEAF,
               "a memo site's first four words are where the JIT reads them");
_Static_assert(offsetof(JaiFmtMemoEntry, pre) == 0 &&
                   offsetof(JaiFmtMemoEntry, post) == 8 &&
                   offsetof(JaiFmtMemoEntry, n) == 16 &&
                   offsetof(JaiFmtMemoEntry, s) == 24 &&
                   sizeof(JaiFmtMemoEntry) == 32,
               "a memo entry is the four words the JIT loads as two pairs");

static _Thread_local JaiFmtSite *fmtOwners;
static _Thread_local uint64_t    fmtEntries;
static _Thread_local unsigned    fmtSites;
static _Thread_local JaiFmtSite *fmtAllSites;

JaiFmtSite *jaiFmtSiteNew(void) {
    if (fmtSites >= FMT_SITE_CAP) return NULL;
    JaiFmtSite *site = calloc(1, sizeof *site);
    if (site == NULL) return NULL;
    site->leaf = (void *)&jaiValueFormatIntLeafMemo;
    site->nextSite = fmtAllSites;
    fmtAllSites = site;
    fmtSites++;
    return site;
}

void jaiFmtSitesRelease(void) {
    while (fmtAllSites != NULL) {
        JaiFmtSite *site = fmtAllSites;
        fmtAllSites = site->nextSite;
        free(site->table);
        free(site);
    }
    fmtOwners = NULL;
    fmtEntries = 0;
    fmtSites = 0;
}

static void fmtMemoEmpty(JaiFmtMemoEntry *entries, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        entries[i].pre = JAI_FMT_MEMO_EMPTY;
        entries[i].post = NULL;
        entries[i].n = 0;
        entries[i].s = NULL;
    }
}

void jaiFmtMemoClear(void) {
    JaiFmtSite **link = &fmtOwners;
    while (*link != NULL) {
        JaiFmtSite *site = *link;
        site->fills = 0;
        if (site->dirty) {
            fmtMemoEmpty(site->table, site->mask + 1u);
            site->dirty = false;
            link = &site->nextOwner;
            continue;
        }
        *link = site->nextOwner;
        site->nextOwner = NULL;
        fmtEntries -= site->mask + 1u;
        free(site->table);
        site->table = NULL;
        site->entries = NULL;
        site->mask = 0;
    }
}

static JAI_NOINLINE void fmtSiteResize(JaiFmtSite *site, uint64_t count) {
    const uint64_t had = site->table == NULL ? 0 : site->mask + 1u;
    if (fmtEntries - had + count > FMT_MEMO_TOTAL) return;
    JaiFmtMemoEntry *table = malloc(count * sizeof *table);
    if (table == NULL) return;
    fmtMemoEmpty(table, count);
    free(site->table);
    fmtEntries = fmtEntries - had + count;
    site->table = table;
    site->mask = count - 1u;
    site->fills = 0;
}

ObjString *jaiFmtMemoFill(JaiFmtSite *site, Obj *pre, int64_t n, Obj *post,
                          ObjString *s) {
    if (JAI_UNLIKELY(site->table == NULL)) {
        fmtSiteResize(site, FMT_SITE_FIRST);
        if (site->table == NULL) return s;
        site->nextOwner = fmtOwners;
        fmtOwners = site;
    } else if (JAI_UNLIKELY(site->fills > 2u * (site->mask + 1u)) &&
               site->mask + 1u < FMT_SITE_MAX) {
        fmtSiteResize(site, (site->mask + 1u) * 2u);
    }
    JaiFmtMemoEntry *e =
        &site->table[jaiFmtMemoIndex(pre, n, post, site->mask)];
    e->pre = pre;
    e->post = post;
    e->n = n;
    e->s = s;
    site->fills++;
    site->entries = site->table;
    site->budget = FMT_SITE_BUDGET;
    site->dirty = true;
    return s;
}

JAI_INLINE ObjString *formatIntLeaf(Obj *pre, int64_t n, Obj *post,
                                    bool memo) {
    uint64_t words[(FMT_SHORT_BUF + 7) / 8];
    char *buf = (char *)words;
    size_t o = 0;
    if (JAI_LIKELY(fmtRun(buf, &o, pre))) {
        o += (size_t)writeInt64Inline(buf + o, n);
        if (JAI_LIKELY(o <= JAI_STR_SHORT_MAX && fmtRun(buf, &o, post))) {
            ObjString *found = formatShortProbe(buf, o);
            if (JAI_LIKELY(found != NULL)) {
                if (memo) return (ObjString *)((uintptr_t)found | 1u);
                return found;
            }
            return formatLeafBuilt(buf, o);
        }
    }
    return NULL;
}

ObjString *jaiValueFormatIntLeaf(Obj *pre, int64_t n, Obj *post) {
    return formatIntLeaf(pre, n, post, false);
}

ObjString *jaiValueFormatIntLeafMemo(Obj *pre, int64_t n, Obj *post) {
    return formatIntLeaf(pre, n, post, true);
}

JAI_INLINE ObjString *formatShortRuns(const char *const *runs,
                                      const uint32_t *lens, int count,
                                      size_t total) {
    uint64_t words[(FMT_SHORT_BUF + 7) / 8];
    char *buf = (char *)words;
    size_t o = 0;
    for (int i = 0; i < count; i++) {
        const char *const src = runs[i];
        for (uint32_t j = 0, n = lens[i]; j < n; ++j) buf[o++] = src[j];
    }
    ObjString *found = formatShortProbe(buf, total);
    if (found != NULL) return found;
    return total == 0 ? jaiStringIntern("", 0) : jaiStringNew(buf, total);
}

ObjString *jaiValueFormat(const Value *parts, int count) {
    if (count <= 0) return jaiStringIntern("", 0);
    if (count > JAI_FMT_MAX_PARTS) return formatViaBuffer(parts, count);

    char        scratch[JAI_FMT_MAX_PARTS][JAI_FLOAT_CHARS];
    const char *runs[JAI_FMT_MAX_PARTS];
    uint32_t    lens[JAI_FMT_MAX_PARTS];
    size_t      total = 0;

    for (int i = 0; i < count; i++) {
        Value v = parts[i];
        switch (jaiValueType(v)) {
        case VAL_NULL:
            runs[i] = "null";
            lens[i] = 4;
            break;
        case VAL_BOOL:
            runs[i] = AS_BOOL(v) ? "true" : "false";
            lens[i] = AS_BOOL(v) ? 4u : 5u;
            break;
        case VAL_INT:
            lens[i] = (uint32_t)writeInt64Inline(scratch[i], AS_INT(v));
            runs[i] = scratch[i];
            break;
        case VAL_FLOAT:
            lens[i] = (uint32_t)formatDouble(scratch[i], sizeof scratch[i],
                                             AS_FLOAT(v));
            runs[i] = scratch[i];
            break;
        case VAL_OBJ:
            if (!IS_STRING(v)) return formatViaBuffer(parts, count);
            runs[i] = AS_STRING(v)->chars;
            lens[i] = AS_STRING(v)->length;
            break;
        default:
            return formatViaBuffer(parts, count);
        }
        total += lens[i];
    }
    if (total <= JAI_STR_SHORT_MAX && fmtShortOn()) {
        return formatShortRuns(runs, lens, count, total);
    }
    return jaiStringFromParts(runs, lens, count, total);
}
