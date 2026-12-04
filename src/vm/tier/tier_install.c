// Typed-tier install: a process-wide code arena (blobs shared by every isolate, deduplicated by content) and
// one shared entry stub that unboxes arguments by signature, calls the code, and boxes results or raises its error.
#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#include "runtime/runtime.h"
#include "vm/gc.h"
#include "vm/jit/jit.h"
#include "vm/vm.h"
#include "vm/tier/tier.h"

#define TIER_MAX_PARAMS 256
#define TIER_MAX_CODES 4096

enum {
    S_OK = 0, S_FALLBACK, S_INDEX, S_OVERFLOW, S_IDIV0, S_FDIV0, S_SQRT, S_F2I, S_DIV0, S_SHIFT,
    S_NANCMP, S_DEOPT, S_MATH = 40,
};

// Compiled code reads objects at these offsets (`lib/jaithon/tier/objects.jai` spells them out).
_Static_assert(offsetof(Obj, type) == 0 && sizeof(ObjType) == 4, "tier: Obj.type");
_Static_assert(offsetof(ObjInstance, klass) == 16, "tier: ObjInstance.klass");
_Static_assert(offsetof(ObjInstance, fieldCount) == 24, "tier: ObjInstance.fieldCount");
_Static_assert(offsetof(ObjInstance, fields) == 32, "tier: ObjInstance.fields");
_Static_assert(offsetof(ObjClass, tierKey) == 44, "tier: ObjClass.tierKey");
_Static_assert(sizeof(Value) == 16 && offsetof(Value, as) == 8, "tier: Value");
_Static_assert(VAL_NULL == 0 && VAL_BOOL == 1 && VAL_INT == 2 && VAL_FLOAT == 3 && VAL_OBJ == 4,
               "tier: value tags");
_Static_assert(OBJ_INSTANCE == 14, "tier: OBJ_INSTANCE");
_Static_assert(offsetof(ObjDict, table) == 16 && offsetof(JaiTable, entries) == 0 &&
                   offsetof(JaiTable, count) == 20 && offsetof(JaiTable, capacity) == 28,
               "tier: ObjDict");
_Static_assert(sizeof(JaiEntry) == 48 && offsetof(JaiEntry, value) == 16 &&
                   offsetof(JaiEntry, hash) == 32 && offsetof(JaiEntry, order) == 40,
               "tier: JaiEntry");

// C helpers tier code calls through literal slots the loader fills (ids match the tier's `H_*`).
static void *helperAddr(int64_t id) {
    switch (id) {
    case 1: return (void *)&sin;
    case 2: return (void *)&cos;
    case 3: return (void *)&tan;
    case 4: return (void *)&asin;
    case 5: return (void *)&acos;
    case 6: return (void *)&atan;
    case 7: return (void *)&atan2;
    case 8: return (void *)&exp;
    case 9: return (void *)&log;
    default: return NULL;
    }
}

static const char *helperMathName(int64_t id) {
    static const char *const kNames[] = {"", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "ln", "sqrt"};
    return id > 0 && id < (int64_t)(sizeof kNames / sizeof kNames[0]) ? kNames[id] : "?";
}

// Patches each relocation's two-word slot with its helper's address; false for an unknown helper.
static bool applyRelocs(uint32_t *words, size_t count, const int64_t *relocs, size_t npairs) {
    for (size_t k = 0; k < npairs; k++) {
        int64_t at = relocs[2 * k];
        void *addr = helperAddr(relocs[2 * k + 1]);
        if (addr == NULL || at < 0 || (size_t)at + 1 >= count) return false;
        uint64_t bits = (uint64_t)(uintptr_t)addr;
        words[at] = (uint32_t)bits;
        words[at + 1] = (uint32_t)(bits >> 32);
    }
    return true;
}

typedef int64_t (*TierEntryFn)(const int64_t *xs, const double *ds, int64_t *out);

typedef struct {
    uint64_t hash;
    size_t   bytes;
    uint8_t *code;
} TierBlob;

static pthread_mutex_t gLock = PTHREAD_MUTEX_INITIALIZER;
static JaiCodeArena gArena;
static bool gArenaTried;
static TierBlob gBlobs[TIER_MAX_CODES];
static int gBlobCount;
static _Atomic long gCalls, gFallbacks, gSlowRuns;

static uint64_t fnv(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static uint8_t *blobLoad(const uint32_t *words, size_t count) {
    size_t bytes = count * sizeof *words;
    uint64_t h = fnv((const uint8_t *)words, bytes);
    pthread_mutex_lock(&gLock);
    for (int i = 0; i < gBlobCount; i++) {
        if (gBlobs[i].hash == h && gBlobs[i].bytes == bytes &&
            memcmp(gBlobs[i].code, words, bytes) == 0) {
            uint8_t *hit = gBlobs[i].code;
            pthread_mutex_unlock(&gLock);
            return hit;
        }
    }
    uint8_t *at = NULL;
    if (!gArenaTried) {
        gArenaTried = true;
        jaiCodeArenaInit(&gArena, (size_t)64 << 20);
    }
    if (gArena.code != NULL && gBlobCount < TIER_MAX_CODES && jaiCodeArenaUnseal(&gArena)) {
        long page = sysconf(_SC_PAGESIZE);
        size_t p = page > 0 ? (size_t)page : 16384u;
        gArena.used = (gArena.used + p - 1) & ~(p - 1);
        at = jaiCodeArenaWrite(&gArena, words, bytes);
        if (!jaiCodeArenaSeal(&gArena)) at = NULL;
        if (at != NULL) gBlobs[gBlobCount++] = (TierBlob){h, bytes, at};
    }
    pthread_mutex_unlock(&gLock);
    return at;
}

static _Thread_local ObjNative *gEnter;

static bool tierFallback(Value fallback, int argc, Value *args, Value *out) {
    gFallbacks++;
    return jaiCallValue(fallback, argc, args, out);
}

static bool callBuiltin(const char *name, Value arg, Value *out) {
    Value fn;
    if (!jaiTableGetInterned(&vm.builtins->globals, jaiStringInternC(name), &fn))
        return jaiThrow(vm.cRuntimeError, "tier: builtin %s is missing", name);
    return jaiCallValue(fn, 1, &arg, out);
}

static bool raiseStatus(int64_t status, const int64_t *out) {
    double d0;
    memcpy(&d0, &out[8], sizeof d0);
    switch (status) {
    case S_INDEX:
        return jaiThrow(vm.cIndexError, "%s index %lld out of range for length %lld",
                        out[2] == 1 ? "bytes" : "list", (long long)out[0], (long long)out[1]);
    case S_OVERFLOW: {
        static const char *const kOps[] = {"+", "-", "*", "//", "-", "**"};
        int64_t code = out[0];
        if (code <= 2)
            return jaiThrow(vm.cOverflowError, "integer overflow in '%s'; use '%s%%' to wrap",
                            kOps[code], kOps[code]);
        if (code == 4) return jaiThrow(vm.cOverflowError, "integer overflow in unary '-'");
        if (code == 6) {
            Value ignored;
            return callBuiltin("abs", INT_VAL(INT64_MIN), &ignored);
        }
        if (code == 7)
            return jaiThrow(vm.cOverflowError, "abs(INT_MIN) is 2**63, too large for an int");
        return jaiThrow(vm.cOverflowError, "integer overflow in '%s'", kOps[code]);
    }
    case S_IDIV0: return jaiThrow(vm.cDivisionByZeroError, "integer division by zero");
    case S_FDIV0: return jaiThrow(vm.cDivisionByZeroError, "float division by zero");
    case S_DIV0: return jaiThrow(vm.cDivisionByZeroError, "division by zero");
    case S_SHIFT: return jaiThrow(vm.cValueError, "negative shift count");
    case S_NANCMP: {
        int64_t code = out[0];
        if (code == 100 || code == 101)
            return jaiThrow(vm.cTypeError, "%s(): cannot compare float with float",
                            code == 100 ? "min" : "max");
        const char *sym = code == 10 ? ">=" : code == 11 ? "<" : code == 12 ? ">" : "<=";
        return jaiThrow(vm.cTypeError,
                        "'%s' is not supported between 'float' and 'float' (one is NaN: test with is_nan, or "
                        "mark the function @ieee)",
                        sym);
    }
    case S_SQRT: {
        ObjString *text = jaiValueToStr(FLOAT_VAL(d0));
        return jaiThrow(vm.cValueError, "sqrt is undefined for a negative argument, got %s",
                        text != NULL ? text->chars : "?");
    }
    case S_MATH: {
        const char *name = helperMathName(out[0]);
        ObjModule *math = jaiImportModule("std.math", NULL);
        if (math == NULL) return false;
        Value fn, ignored;
        if (!jaiModuleGet(math, jaiStringInternC(name), &fn))
            return jaiThrow(vm.cRuntimeError, "tier: std.math.%s is missing", name);
        if (jaiCallValue(fn, 1, (Value[]){FLOAT_VAL(d0)}, &ignored))
            return jaiThrow(vm.cRuntimeError, "tier: math.%s(%g) did not raise", name, d0);
        return false;
    }
    case S_F2I: {
        Value ignored;
        if (callBuiltin("int", FLOAT_VAL(d0), &ignored))
            return jaiThrow(vm.cRuntimeError, "tier: int() of %g did not raise", d0);
        return false;
    }
    default:
        return jaiThrow(vm.cRuntimeError, "tier: compiled code returned status %lld",
                        (long long)status);
    }
}

typedef struct {
    TierEntryFn fn;
    TierEntryFn slow;
    char        params[TIER_MAX_PARAMS + 1];
    char        rets[8];
    char        written[TIER_MAX_PARAMS + 1];
    int         nparams;
    bool        objects;
} TierDesc;

static bool listOk(Value v, char code) {
    if (!IS_LIST(v)) return false;
    uint8_t stg = AS_LIST(v)->stg;
    if (code == 'f') return stg == LIST_STORE_F64;
    if (code == 'i') return stg == LIST_STORE_I64;
    if (code == 'g') return stg == LIST_STORE_F32;
    if (code == 'j') return stg == LIST_STORE_I32;
    if (code == 'y') return false;
    if (code == 'O') return stg == LIST_STORE_BOXED;
    return stg == LIST_STORE_U8;
}

static TierDesc *gDescs[TIER_MAX_CODES * 4];
static int gDescCount;

// args[0] is the receiver: a tuple (descriptor index, fallback).
static bool nTierEnter(int argc, Value *args, Value *out) {
    ObjTuple *self = AS_TUPLE(args[0]);
    const TierDesc *d = gDescs[AS_INT(self->items[0])];
    Value fallback = self->items[1];
    int n = argc - 1;
    Value *a = args + 1;
    if (n != d->nparams) return tierFallback(fallback, n, a, out);
    if (d->objects && jaiGCMarking) return tierFallback(fallback, n, a, out);
    int64_t xs[TIER_MAX_PARAMS * 2 + 8];
    double ds[TIER_MAX_PARAMS + 8];
    int ni = 0, nf = 0;
    for (int i = 0; i < n; i++) {
        Value v = a[i];
        switch (d->params[i]) {
        case 'I':
            if (!IS_INT(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = AS_INT(v);
            break;
        case 'B':
            if (!IS_BOOL(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = AS_BOOL(v) ? 1 : 0;
            break;
        case 'F':
            if (!IS_FLOAT(v)) return tierFallback(fallback, n, a, out);
            ds[nf++] = AS_FLOAT(v);
            break;
        case 'o':
            if (!IS_INSTANCE(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = (int64_t)(intptr_t)AS_OBJ(v);
            break;
        case 'p':
            if (!IS_INSTANCE(v) && !IS_NULL(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = IS_NULL(v) ? 0 : (int64_t)(intptr_t)AS_OBJ(v);
            break;
        case 'd':
            if (!IS_DICT(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = (int64_t)(intptr_t)AS_OBJ(v);
            break;
        case 'y':
            if (!IS_BYTES(v)) return tierFallback(fallback, n, a, out);
            xs[ni++] = (int64_t)(intptr_t)AS_BYTES(v)->data;
            xs[ni++] = AS_BYTES(v)->length;
            break;
        default:
            if (!listOk(v, d->params[i])) return tierFallback(fallback, n, a, out);
            xs[ni++] = (int64_t)(intptr_t)AS_LIST(v)->items;
            xs[ni++] = AS_LIST(v)->count;
            break;
        }
    }
    for (int k = ni; k < 8; k++) xs[k] = 0;
    for (int k = nf; k < 8; k++) ds[k] = 0.0;
    int64_t res[16] = {0};
    gCalls++;
    int64_t status = d->fn(xs, ds, res);
    if (status == S_FALLBACK && d->slow != NULL) {
        gSlowRuns++;
        status = d->slow(xs, ds, res);
    }
    if (status == S_DEOPT) return tierFallback(fallback, n, a, out);
    for (int i = 0; i < n; i++) {
        if (d->written[i] == '1' && IS_LIST(a[i])) jaiListTouch(AS_LIST(a[i]));
    }
    if (status == S_FALLBACK) return tierFallback(fallback, n, a, out);
    if (status != S_OK) return raiseStatus(status, res);
    int nr = (int)strlen(d->rets);
    Value boxed[8];
    int ki = 0, kf = 0;
    for (int r = 0; r < nr; r++) {
        char c = d->rets[r];
        if (c == 'F') {
            double x;
            memcpy(&x, &res[8 + kf++], sizeof x);
            boxed[r] = FLOAT_VAL(x);
        } else if (c == 'B') {
            boxed[r] = BOOL_VAL(res[ki++] != 0);
        } else {
            boxed[r] = INT_VAL(res[ki++]);
        }
    }
    if (nr == 0) *out = NULL_VAL;
    else if (nr == 1) *out = boxed[0];
    else *out = OBJ_VAL(jaiTupleNew(boxed, nr));
    return true;
}

static bool makeEntry(TierEntryFn fn, ObjString *sig, ObjString *rets, ObjString *written,
                      Value fallback, Value *out) {
    TierDesc desc;
    memset(&desc, 0, sizeof desc);
    if (sig->length > TIER_MAX_PARAMS || rets->length >= sizeof desc.rets ||
        written->length != sig->length)
        return jaiThrow(vm.cValueError, "tier: signature '%s' is too large", sig->chars);
    int ni = 0;
    for (uint32_t i = 0; i < sig->length; i++) {
        char c = sig->chars[i];
        if (strchr("IFBfibgjyopdO", c) == NULL)
            return jaiThrow(vm.cValueError, "tier: bad signature '%s'", sig->chars);
        ni += (c == 'f' || c == 'i' || c == 'b' || c == 'g' || c == 'j' || c == 'O') ? 2 : (c == 'F' ? 0 : 1);
        if (strchr("opdO", c) != NULL) desc.objects = true;
    }
    (void)ni;
    desc.fn = fn;
    memcpy(desc.params, sig->chars, sig->length);
    memcpy(desc.rets, rets->chars, rets->length);
    memcpy(desc.written, written->chars, written->length);
    desc.nparams = (int)sig->length;
    if (gEnter == NULL) {
        gEnter = jaiNativeNew(nTierEnter, "tier_fn", 1, -1, NULL);
        jaiGCAddPermanentRoot(OBJ_VAL(gEnter));
    }
    TierDesc *kept = malloc(sizeof desc);
    if (kept == NULL) return jaiThrow(vm.cValueError, "tier: out of memory");
    *kept = desc;
    pthread_mutex_lock(&gLock);
    int index = gDescCount < (int)(sizeof gDescs / sizeof gDescs[0]) ? gDescCount++ : -1;
    if (index >= 0) gDescs[index] = kept;
    pthread_mutex_unlock(&gLock);
    if (index < 0) {
        free(kept);
        return jaiThrow(vm.cValueError, "tier: too many compiled entries");
    }
    Value items[2] = {INT_VAL(index), fallback};
    ObjTuple *self = jaiTupleNew(items, 2);
    jaiGCPushRoot(OBJ_VAL(self));
    *out = OBJ_VAL(jaiBoundNew(OBJ_VAL(self), OBJ_VAL(gEnter)));
    jaiGCPopRoot();
    return true;
}

static bool wordsOf(ObjList *list, uint32_t **outWords) {
    uint32_t *code = malloc((size_t)list->count * sizeof *code);
    if (code == NULL) return jaiThrow(vm.cValueError, "tier: out of memory");
    for (int i = 0; i < list->count; i++) {
        Value w = jaiListGet(list, i);
        if (!IS_INT(w)) {
            free(code);
            return jaiThrow(vm.cTypeError, "tier: code word %d is not an int", i);
        }
        code[i] = (uint32_t)AS_INT(w);
    }
    *outWords = code;
    return true;
}

static uint8_t *gCodes[TIER_MAX_CODES];
static int gCodeCount;

static int codeHandle(uint8_t *p) {
    pthread_mutex_lock(&gLock);
    int h = -1;
    for (int i = 0; i < gCodeCount; i++) {
        if (gCodes[i] == p) h = i;
    }
    if (h < 0 && gCodeCount < TIER_MAX_CODES) {
        h = gCodeCount;
        gCodes[gCodeCount++] = p;
    }
    pthread_mutex_unlock(&gLock);
    return h;
}

// tier_load(words) -> handle of the loaded, shared blob.
static bool nTierLoad(int argc, Value *args, Value *out) {
    ObjList *words;
    if (!jaiArgList(args[0], 0, "tier_load", &words)) return false;
    if (words->count <= 0) return jaiThrow(vm.cValueError, "tier_load: no code words");
    uint32_t *code;
    if (!wordsOf(words, &code)) return false;
    if (argc > 1 && IS_LIST(args[1])) {
        ObjList *rl = AS_LIST(args[1]);
        size_t npairs = (size_t)rl->count / 2;
        int64_t *relocs = malloc((npairs ? npairs : 1) * 2 * sizeof *relocs);
        for (size_t k = 0; k < npairs * 2; k++) {
            Value x = jaiListGet(rl, (int)k);
            relocs[k] = IS_INT(x) ? AS_INT(x) : -1;
        }
        bool ok = applyRelocs(code, (size_t)words->count, relocs, npairs);
        free(relocs);
        if (!ok) {
            free(code);
            return jaiThrow(vm.cValueError, "tier_load: bad relocation");
        }
    }
    uint8_t *at = blobLoad(code, (size_t)words->count);
    free(code);
    if (at == NULL) return jaiThrow(vm.cValueError, "tier_load: no executable memory");
    *out = INT_VAL(codeHandle(at));
    return true;
}

// tier_dlsym(path, symbol) -> handle of a function in a shared object (the C backend's oracle path).
static bool nTierDlsym(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path, *sym;
    if (!jaiArgString(args[0], 0, "tier_dlsym", &path)) return false;
    if (!jaiArgString(args[1], 1, "tier_dlsym", &sym)) return false;
    void *lib = dlopen(path->chars, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) return jaiThrow(vm.cValueError, "tier_dlsym: %s", dlerror());
    void *fn = dlsym(lib, sym->chars);
    if (fn == NULL) return jaiThrow(vm.cValueError, "tier_dlsym: no symbol %s", sym->chars);
    *out = INT_VAL(codeHandle((uint8_t *)fn));
    return true;
}

// tier_entry(handle, word_offset, sig, rets, written, fallback) -> callable.
static bool nTierEntry(int argc, Value *args, Value *out) {
    ObjString *sig, *rets, *written;
    if (!IS_INT(args[0]) || !IS_INT(args[1]))
        return jaiThrow(vm.cTypeError, "tier_entry: handle and offset must be ints");
    int64_t h = AS_INT(args[0]);
    if (h < 0 || h >= gCodeCount) return jaiThrow(vm.cValueError, "tier_entry: bad handle");
    if (!jaiArgString(args[2], 2, "tier_entry", &sig)) return false;
    if (!jaiArgString(args[3], 3, "tier_entry", &rets)) return false;
    if (!jaiArgString(args[4], 4, "tier_entry", &written)) return false;
    if (!jaiArgCallable(args[5], 5, "tier_entry")) return false;
    TierEntryFn fn = (TierEntryFn)(void *)(gCodes[h] + AS_INT(args[1]) * 4);
    if (!makeEntry(fn, sig, rets, written, args[5], out)) return false;
    if (argc > 6 && IS_INT(args[6]) && AS_INT(args[6]) >= 0) jaiTierSetSlow(*out, (int)h, AS_INT(args[6]));
    return true;
}

static bool nTierStats(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    Value items[4] = {INT_VAL(gCalls), INT_VAL(gFallbacks), INT_VAL(gBlobCount), INT_VAL(gSlowRuns)};
    *out = OBJ_VAL(jaiTupleNew(items, 4));
    return true;
}

bool jaiTierInstallWords(uint32_t *words, size_t count, const int64_t *relocs, size_t npairs,
                         int *outHandle) {
    if (!applyRelocs(words, count, relocs, npairs)) return false;
    uint8_t *at = blobLoad(words, count);
    if (at == NULL) return false;
    *outHandle = codeHandle(at);
    return *outHandle >= 0;
}

bool jaiTierMakeEntry(int handle, int64_t offset, ObjString *sig, ObjString *rets,
                      ObjString *written, Value fallback, Value *out) {
    if (handle < 0 || handle >= gCodeCount) return false;
    TierEntryFn fn = (TierEntryFn)(void *)(gCodes[handle] + offset * 4);
    return makeEntry(fn, sig, rets, written, fallback, out);
}

void jaiTierSetSlow(Value entry, int handle, int64_t offset) {
    if (handle < 0 || handle >= gCodeCount || !IS_BOUND(entry)) return;
    ObjTuple *self = AS_TUPLE(AS_BOUND(entry)->receiver);
    gDescs[AS_INT(self->items[0])]->slow = (TierEntryFn)(void *)(gCodes[handle] + offset * 4);
}

static bool specKindOk(char k, uint32_t typeId) {
    switch (k) {
    case 'I': return typeId == FIELD_KIND_INT;
    case 'F': return typeId == FIELD_KIND_FLOAT;
    case 'B': return typeId == FIELD_KIND_BOOL;
    case 'O': return typeId == FIELD_KIND_INSTANCE || typeId == FIELD_KIND_DECLARED || typeId == FIELD_KIND_ANY;
    case '-': return true;
    default: return false;
    }
}

bool jaiTierTagClass(ObjClass *klass, uint32_t key, const char *spec) {
    klass->tierKey = 0;
    if (key == 0 || klass->getters.count != 0 || klass->setters.count != 0) return false;
    const char *at = spec;
    uint16_t slot = 0;
    while (*at != '\0') {
        const char *colon = strchr(at, ':');
        if (colon == NULL || slot >= klass->fieldCount) return false;
        const FieldInfo *fi = &klass->fields[slot];
        size_t len = (size_t)(colon - at);
        if (fi->slot != slot || fi->name == NULL || fi->name->length != len ||
            memcmp(fi->name->chars, at, len) != 0)
            return false;
        char kind = colon[1];
        bool let = colon[1] != '\0' && colon[2] == '!';
        if (!specKindOk(kind, fi->typeId) || (kind != '-' && let != fi->isLet)) {
            if (getenv("JAITHON_TIER_REPORT") != NULL)
                fprintf(stderr, "tier: field %s kind %c, the class has kind %u let %d\n", fi->name->chars, kind,
                        fi->typeId, (int)fi->isLet);
            return false;
        }
        at = colon + (let ? 3 : 2);
        if (*at == ',') at++;
        slot++;
    }
    if (slot != klass->fieldCount) return false;
    klass->tierKey = key;
    return true;
}

static bool cpuHasSme(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    const char *keys[] = {"hw.optional.arm.FEAT_SME2", "hw.optional.arm.FEAT_SME_F64F64"};
    for (size_t i = 0; i < 2; i++) {
        int on = 0;
        size_t len = sizeof on;
        if (sysctlbyname(keys[i], &on, &len, NULL, 0) != 0 || on == 0) return false;
    }
    return true;
#elif defined(__linux__) && defined(__aarch64__)
    unsigned long caps = getauxval(AT_HWCAP2);
    return (caps & (1UL << 37)) != 0 && (caps & (1UL << 25)) != 0;
#else
    return false;
#endif
}

bool jaiTierHasSme(void) {
    static int known = -1;
    if (known < 0) {
        const char *env = getenv("JAITHON_TIER_SME");
        known = (env == NULL || strcmp(env, "0") != 0) && cpuHasSme();
    }
    return known == 1;
}

static bool nTierSme(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(jaiTierHasSme());
    return true;
}

void jaiRegisterTierPrimitives(void) {
    jaiDefineNative("__prim__.tier_load", nTierLoad, 1, 2);
    jaiDefineNative("__prim__.tier_dlsym", nTierDlsym, 2, 2);
    jaiDefineNative("__prim__.tier_entry", nTierEntry, 6, 7);
    jaiDefineNative("__prim__.tier_stats", nTierStats, 0, 0);
    jaiDefineNative("__prim__.tier_sme", nTierSme, 0, 0);
}
