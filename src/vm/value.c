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

//fstring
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

/* JAITHON_FMT_SHORT=0 turns the short path off, for a one-binary A/B: the
 * finish in jaiValueFormat, and (through jaiValueFormatShortOn) the compiled
 * tier's f-string and str(n) leaves, which are never emitted with it off. */
static bool fmtShortOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_FMT_SHORT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jaiValueFormatShortOn(void) { return fmtShortOn(); }

/* The f-string whose result is short enough to take part in interning --
 * `f"k{i}"`, a key built once per iteration -- written straight into one
 * buffer, hashed and probed against the intern table with no call, for the
 * compiled tier's leaves. The interpreter's jaiValueFormat cannot know the
 * length before it renders the parts, so it finishes a short result from its
 * runs instead (formatShortRuns) rather than try this first and throw the
 * attempt away on every long one.
 *
 * Only the kinds it renders itself, with no call out: ints, strings, bools and
 * null. Anything else, or a result past JAI_STR_SHORT_MAX, is -1 having
 * produced nothing. */
/* The bytes of a short f-string, written into `buf`: the length, or -1 for a
 * part it does not render itself or a result past JAI_STR_SHORT_MAX. `buf`
 * must hold FMT_SHORT_BUF bytes -- the limit, the widest int and eight to
 * spare for the fingerprint's one load. The literal parts are copied out of
 * one table rather than spelled at each case, which kept the compiler from
 * materialising "true", "false" and "null" as immediates on every call. */
#define FMT_SHORT_BUF (JAI_STR_SHORT_MAX + JAI_INT_DIGITS + 8)

static const char fmtWords[3][8] = {"null", "true", "false"};

JAI_INLINE int64_t formatShortInto(const Value *parts, int count, char *buf) {
    size_t o = 0;

    for (int i = 0; i < count; i++) {
        const Value v = parts[i];
        const ValueType t = jaiValueType(v);
        if (JAI_LIKELY(t == VAL_INT)) {
            /* At most twenty bytes, and o is still within the short limit
             * here, so this cannot run off the buffer. */
            o += (size_t)writeInt64Inline(buf + o, AS_INT(v));
        } else if (t == VAL_OBJ) {
            if (!IS_STRING(v)) return -1;
            const ObjString *str = AS_STRING(v);
            const uint32_t n = str->length;
            if (n > JAI_STR_SHORT_MAX - o) return -1;
            /* A run here is one to a few bytes; memcpy's call costs more
             * than the copy (see jaiStringFromParts). */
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

/* jaiStringNew's own probe, minus what this buffer makes free: the eight bytes
 * past the result are ours to zero, so the fingerprint is one load rather than
 * a byte loop, and the probe comes back without a single call. NULL for a
 * miss, a string too short to be worth it, or a table past its soft cap. */
JAI_INLINE ObjString *formatShortProbe(char *buf, size_t o) {
    if (o < 2 || jaiInternTableCount() >= JAI_INTERN_SOFT_CAP) return NULL;
    memset(buf + o, 0, 8);
    const uint64_t hash = jaiHashBytesInline(buf, o);
    return jaiInternProbeInline(buf, o, hash,
                                jaiInternFingerprintPadded(buf, o), false);
}

/* The short f-string for compiled code, called as a LEAF: no descriptor, no
 * roots.
 *
 * That is sound only while nothing here can collect, and the one thing that
 * can is the allocation a miss makes (jaiStringNew, then interning it). An
 * allocation collects only when jaiGCWanted() is already true on the way in --
 * allocObj tests exactly that, and nothing else starts a collection -- so a
 * true answer at entry sends the call back to the descriptor path, which roots
 * the operands, and a false one holds for the single allocation below. The
 * same argument jitInstanceAlloc rests on.
 *
 * NULL means "not answered": a part formatShortInto does not render, a
 * long result, or a collection due. The caller then makes the descriptor call
 * it would have made anyway -- and nothing here tries a second time, since
 * the same parts fail the same way. */
/* A miss whose bytes are already built: the string made from them, unless a
 * collection is due -- the one state in which its allocation could collect --
 * when NULL sends the caller to the descriptor path. Before this a miss
 * formatted every part a second time on the way to the same jaiStringNew,
 * which a stream of distinct strings (`parts.push(f"item-{i}")`) paid on
 * every one of them. */
static JAI_NOINLINE ObjString *formatLeafBuilt(const char *buf, size_t o) {
    if (JAI_UNLIKELY(jaiGCWanted())) return NULL;
    return o == 0 ? jaiStringIntern("", 0) : jaiStringNew(buf, o);
}

ObjString *jaiValueFormatLeaf(const Value *parts, int64_t count) {
    if (count <= 0 || count > JAI_FMT_MAX_PARTS || !fmtShortOn()) return NULL;
    /* An intern hit allocates nothing, so it needs no collection test; only
     * the miss, which may allocate, goes through formatLeafBuilt -- by a tail
     * call, so this path keeps no frame of its own. Words rather than chars
     * so that the buffer does not cost a stack-protector check per call. */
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

/* The commonest f-string there is -- one int hole with at most a string run
 * on either side: `f"k{i}"`, `f"{name}{i}"`, `f"item-{i},"` -- as a leaf of
 * its own, because what jaiValueFormatLeaf spends on top of the work here is
 * generality: the parts written out to memory and read back, a dispatch on
 * each one's tag, and a loop whose constants the compiler keeps in registers
 * across the whole call. `pre` and `post` are the runs, or NULL where the
 * f-string has none; anything other than a string there, or a result past the
 * short limit, is NULL back and the general path. The same no-collection
 * argument as jaiValueFormatLeaf: a hit allocates nothing, and a miss goes
 * through formatLeafBuilt, which declines when a collection is due. */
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

/* The f-string memo: the answer jaiValueFormatIntLeaf gave for (pre, n, post),
 * kept so that compiled code can find it again with a few loads and compares
 * in front of the call (emitFormatLeaf) -- a number-to-string cache, as V8
 * keeps one. On dict_ops's `f"k{i % 10_000}"` the call it skips is the whole
 * of the format, the hash and the intern probe: two thirds of an iteration.
 *
 * What makes an entry sound:
 *  - Only an intern HIT is kept, and only while the intern table is under its
 *    soft cap (formatShortProbe asks nothing of a table past it). The answer
 *    is then the one string with those bytes, the same object the leaf would
 *    hand back again. Past the cap the leaf builds a fresh string on every
 *    call, so `a is b` on two of them is false in the interpreter; an entry
 *    filed before the cap would make it true in compiled code. So the intern
 *    table empties the memo when it reaches its cap (jaiInternTableAdd),
 *    and nothing is filed again until a collection takes it back under.
 *  - pre and post are keys by identity. Strings never change their bytes
 *    (length and chars are written once, at creation), so while both are
 *    alive their identity is their content.
 *  - Objects are freed only by a collection, and jaiFmtMemoClear empties
 *    every table in every one of them. No entry outlives a string it names,
 *    and no address is reused while an entry still holds it. The tables are
 *    weak.
 *
 * One table per compiled site (jaiFmtSiteNew, embedded by the JIT), indexed
 * by n plus a CRC of the runs (jaiFmtMemoIndex): one site's ints fill
 * consecutive slots, so `f"user:{n}"` and `f"order:{n}"` over the same ints
 * no longer evict each other on every call, as they did in one shared table
 * indexed by n ^ pre >> 4, where the two runs' nearby addresses mapped both
 * sites onto the same slots.
 *
 * A site starts OFF: its probe is one load and a branch, and the call goes
 * straight to the leaf. The first intern hit the leaf reports turns it on
 * with a table of FMT_SITE_FIRST entries; FMT_SITE_BUDGET probe misses in a
 * row with no intern hit turn it off again (the compiled code stores NULL
 * over `entries`), so a site formatting a stream of distinct strings --
 * string_build's `f"item-{i}"` -- stops paying for a probe that never hits.
 * An empty entry's pre is JAI_FMT_MEMO_EMPTY, an address no object has, so
 * the all-absent key of `f"{n}"` cannot match a cleared slot. A table
 * doubles whenever twice its size in fills have gone in since it last grew
 * or was cleared, up to the intern soft cap per site and FMT_MEMO_TOTAL
 * entries over all of them; a site nothing was filed into between two
 * collections gives its table back (it was empty since the first of them)
 * and is off until its next intern hit, so the sites of a phase a program
 * has finished do not keep the memory a later one needs. */
#define FMT_SITE_FIRST  64u
#define FMT_SITE_BUDGET 256
#define FMT_SITE_MAX    ((uint64_t)JAI_INTERN_SOFT_CAP)
#define FMT_MEMO_TOTAL  ((uint64_t)1 << 16)
#define FMT_SITE_CAP    16384u

/* What emitFmtMemoProbe reads, at the offsets it reads them. */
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

static JaiFmtSite *fmtOwners;     /* sites holding a table */
static uint64_t    fmtEntries;    /* table entries allocated, all sites */
static unsigned    fmtSites;

JaiFmtSite *jaiFmtSiteNew(void) {
    if (fmtSites >= FMT_SITE_CAP) return NULL;
    JaiFmtSite *site = calloc(1, sizeof *site);
    if (site == NULL) return NULL;
    site->leaf = (void *)&jaiValueFormatIntLeafMemo;
    fmtSites++;
    return site;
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

/* A table of `count` entries, empty, in place of the site's own: the entries
 * it held are refilled by the misses that follow, which is cheaper than
 * rehashing them here. malloc and never the collector's allocator -- this
 * runs inside a leaf. Failing to allocate keeps what the site has. */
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

/* The leaf's body, instantiated twice. The memo's copy does not file the
 * hit itself: keeping pre, n and post alive to a fill in here reshaped the
 * register plan of the whole function and cost ~11 instructions on EVERY
 * call, the misses of a stream of distinct strings included. It marks the
 * answer instead -- bit 0 of the pointer, which no object has set -- and the
 * compiled caller, which still holds pre, n and post in callee-saved
 * registers, makes the fill call out of line (emitFmtMemoFillStub). */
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

/* jaiValueFormatIntLeaf for a caller that probed the memo and missed: an
 * intern hit comes back with bit 0 set, for the caller to strip and to file
 * with jaiFmtMemoFill. */
ObjString *jaiValueFormatIntLeafMemo(Obj *pre, int64_t n, Obj *post) {
    return formatIntLeaf(pre, n, post, true);
}

/* A short f-string's runs, already rendered, staged where formatShortProbe
 * hashes and probes them with no call, and only a miss -- once per distinct
 * string -- going on to jaiStringNew, which probes again, allocates and
 * interns. `total` is at most JAI_STR_SHORT_MAX. */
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
    /* The short result is finished here rather than tried first: an attempt
     * made before the lengths are known has to be thrown away on every long
     * one -- the log line, the message, the path -- and that cost a long
     * f-string 7-12% in the interpreter. */
    if (total <= JAI_STR_SHORT_MAX && fmtShortOn()) {
        return formatShortRuns(runs, lens, count, total);
    }
    return jaiStringFromParts(runs, lens, count, total);
}
