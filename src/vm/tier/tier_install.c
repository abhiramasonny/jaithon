// Typed-tier install: copies arm64 words built in Jaithon into executable memory and wraps them in a native.
// The trampoline unboxes arguments by signature, calls the code per AAPCS64, and runs the fallback on deopt.
#include <stdlib.h>
#include <string.h>

#include "runtime/runtime.h"
#include "vm/gc.h"
#include "vm/jit/jit.h"
#include "vm/vm.h"

#define TIER_SLOTS 32
#define TIER_MAX_PARAMS 8

typedef struct { int64_t status; int64_t bits; } TierRet;

typedef TierRet (*TierFn)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                          int64_t, double, double, double, double, double, double, double,
                          double);

typedef struct {
    TierFn code;
    char   params[TIER_MAX_PARAMS + 1];
    int    nparams;
    char   ret;
    Value  fallback;
} TierSlot;

static _Thread_local TierSlot gSlots[TIER_SLOTS];
static _Thread_local int gSlotCount;
static _Thread_local JaiCodeArena gArena;
static _Thread_local bool gArenaTried;

static bool tierFallback(TierSlot *slot, int argc, Value *args, Value *out) {
    return jaiCallValue(slot->fallback, argc, args, out);
}

static bool tierUnboxF64(ObjList *list) {
    if (list->stg == LIST_STORE_F64) return true;
    if (list->stg != LIST_STORE_BOXED) return false;
    if (list->elemKind != FIELD_KIND_ANY && list->elemKind != FIELD_KIND_FLOAT) return false;
    const Value *old = (const Value *)list->items;
    for (int i = 0; i < list->count; i++) {
        if (!IS_FLOAT(old[i])) return false;
    }
    const int cap = list->capacity;
    if (cap > 0) {
        jaiGCPushRoot(OBJ_VAL(list));
        double *fresh = JAI_GROW_ARRAY(double, NULL, 0, (size_t)cap);
        jaiGCPopRoot();
        for (int i = 0; i < list->count; i++) fresh[i] = AS_FLOAT(old[i]);
        JAI_FREE_ARRAY(Value, (Value *)old, cap);
        list->items = fresh;
    }
    list->stg = LIST_STORE_F64;
    return true;
}

static bool tierCall(int index, int argc, Value *args, Value *out) {
    TierSlot *slot = &gSlots[index];
    int64_t ints[8] = {0};
    double floats[8] = {0};
    int ni = 0, nf = 0;
    for (int i = 0; i < slot->nparams && i < argc; i++) {
        Value v = args[i];
        switch (slot->params[i]) {
        case 'L': {
            if (!IS_LIST(v) || !tierUnboxF64(AS_LIST(v)))
                return tierFallback(slot, argc, args, out);
            ints[ni++] = (int64_t)(intptr_t)AS_LIST(v)->items;
            ints[ni++] = AS_LIST(v)->count;
            break;
        }
        case 'I':
            if (!IS_INT(v)) return tierFallback(slot, argc, args, out);
            ints[ni++] = AS_INT(v);
            break;
        default:
            if (IS_FLOAT(v)) floats[nf++] = AS_FLOAT(v);
            else if (IS_INT(v)) floats[nf++] = (double)AS_INT(v);
            else return tierFallback(slot, argc, args, out);
            break;
        }
    }
    TierRet r = slot->code(ints[0], ints[1], ints[2], ints[3], ints[4], ints[5], ints[6],
                           ints[7], floats[0], floats[1], floats[2], floats[3], floats[4],
                           floats[5], floats[6], floats[7]);
    if (r.status != 0) return tierFallback(slot, argc, args, out);
    switch (slot->ret) {
    case 'I': *out = INT_VAL(r.bits); break;
    case 'F': {
        double d;
        memcpy(&d, &r.bits, sizeof d);
        *out = FLOAT_VAL(d);
        break;
    }
    case 'B': *out = BOOL_VAL(r.bits != 0); break;
    default: *out = NULL_VAL; break;
    }
    return true;
}

#define TIER_TRAMPOLINE(n)                                                     \
    static bool tierTrampoline##n(int argc, Value *args, Value *out) {         \
        return tierCall(n, argc, args, out);                                   \
    }
TIER_TRAMPOLINE(0) TIER_TRAMPOLINE(1) TIER_TRAMPOLINE(2) TIER_TRAMPOLINE(3)
TIER_TRAMPOLINE(4) TIER_TRAMPOLINE(5) TIER_TRAMPOLINE(6) TIER_TRAMPOLINE(7)
TIER_TRAMPOLINE(8) TIER_TRAMPOLINE(9) TIER_TRAMPOLINE(10) TIER_TRAMPOLINE(11)
TIER_TRAMPOLINE(12) TIER_TRAMPOLINE(13) TIER_TRAMPOLINE(14) TIER_TRAMPOLINE(15)
TIER_TRAMPOLINE(16) TIER_TRAMPOLINE(17) TIER_TRAMPOLINE(18) TIER_TRAMPOLINE(19)
TIER_TRAMPOLINE(20) TIER_TRAMPOLINE(21) TIER_TRAMPOLINE(22) TIER_TRAMPOLINE(23)
TIER_TRAMPOLINE(24) TIER_TRAMPOLINE(25) TIER_TRAMPOLINE(26) TIER_TRAMPOLINE(27)
TIER_TRAMPOLINE(28) TIER_TRAMPOLINE(29) TIER_TRAMPOLINE(30) TIER_TRAMPOLINE(31)

static const JaiNativeFn kTrampolines[TIER_SLOTS] = {
    tierTrampoline0,  tierTrampoline1,  tierTrampoline2,  tierTrampoline3,
    tierTrampoline4,  tierTrampoline5,  tierTrampoline6,  tierTrampoline7,
    tierTrampoline8,  tierTrampoline9,  tierTrampoline10, tierTrampoline11,
    tierTrampoline12, tierTrampoline13, tierTrampoline14, tierTrampoline15,
    tierTrampoline16, tierTrampoline17, tierTrampoline18, tierTrampoline19,
    tierTrampoline20, tierTrampoline21, tierTrampoline22, tierTrampoline23,
    tierTrampoline24, tierTrampoline25, tierTrampoline26, tierTrampoline27,
    tierTrampoline28, tierTrampoline29, tierTrampoline30, tierTrampoline31,
};

static bool parseSig(const char *sig, TierSlot *slot) {
    const char *arrow = strchr(sig, '>');
    if (arrow == NULL || arrow[1] == '\0' || arrow[2] != '\0') return false;
    int n = (int)(arrow - sig);
    if (n > TIER_MAX_PARAMS) return false;
    int ni = 0, nf = 0;
    for (int i = 0; i < n; i++) {
        char c = sig[i];
        if (c == 'L') ni += 2;
        else if (c == 'I') ni += 1;
        else if (c == 'F') nf += 1;
        else return false;
    }
    if (ni > 8 || nf > 8) return false;
    char r = arrow[1];
    if (r != 'V' && r != 'I' && r != 'F' && r != 'B') return false;
    memcpy(slot->params, sig, (size_t)n);
    slot->params[n] = '\0';
    slot->nparams = n;
    slot->ret = r;
    return true;
}

static bool nTierInstall(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *words;
    ObjString *sig;
    if (!jaiArgList(args[0], 0, "tier_install", &words)) return false;
    if (!jaiArgString(args[1], 1, "tier_install", &sig)) return false;
    if (!jaiArgCallable(args[2], 2, "tier_install")) return false;
    if (gSlotCount >= TIER_SLOTS)
        return jaiThrow(vm.cValueError, "tier_install: all %d slots are in use", TIER_SLOTS);
    TierSlot slot;
    memset(&slot, 0, sizeof slot);
    if (!parseSig(sig->chars, &slot))
        return jaiThrow(vm.cValueError, "tier_install: bad signature '%s'", sig->chars);
    if (words->count <= 0)
        return jaiThrow(vm.cValueError, "tier_install: no code words");
    uint32_t *code = malloc((size_t)words->count * sizeof *code);
    if (code == NULL) return jaiThrow(vm.cValueError, "tier_install: out of memory");
    for (int i = 0; i < words->count; i++) {
        Value w = jaiListGet(words, i);
        if (!IS_INT(w)) {
            free(code);
            return jaiThrow(vm.cTypeError, "tier_install: code word %d is not an int", i);
        }
        code[i] = (uint32_t)AS_INT(w);
    }
    if (!gArenaTried) {
        gArenaTried = true;
        jaiCodeArenaInit(&gArena, (size_t)1 << 20);
    }
    if (gArena.code == NULL || !jaiCodeArenaUnseal(&gArena)) {
        free(code);
        return jaiThrow(vm.cValueError, "tier_install: no executable memory");
    }
    gArena.used = (gArena.used + 15u) & ~(size_t)15u;
    uint8_t *at = jaiCodeArenaWrite(&gArena, code, (size_t)words->count * sizeof *code);
    free(code);
    bool sealed = jaiCodeArenaSeal(&gArena);
    if (at == NULL || !sealed)
        return jaiThrow(vm.cValueError, "tier_install: code arena is full");
    slot.code = (TierFn)(void *)at;
    slot.fallback = args[2];
    jaiGCAddPermanentRoot(args[2]);
    int index = gSlotCount++;
    gSlots[index] = slot;
    ObjNative *native = jaiNativeNew(kTrampolines[index], "tier_fn", slot.nparams,
                                     slot.nparams, NULL);
    *out = OBJ_VAL(native);
    return true;
}

void jaiRegisterTierPrimitives(void) {
    jaiDefineNative("__prim__.tier_install", nTierInstall, 3, 3);
}
