// Re-pins an instance whose class the model lost to the class a consumer saw, behind a shape guard, and retires sites whose guard keeps failing.

#include "vm/jit/jit_arm64.h"
#include "vm/vm.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

enum { REPIN_SITE_TABLE = 64, REPIN_SITE_DEOPTS = 64 };

typedef struct {
    const ObjFunction *fn;
    uint32_t           ip;
    uint32_t           deopts;
    bool               refused;
} RepinSite;

static _Thread_local RepinSite sRepinSites[REPIN_SITE_TABLE];
static _Thread_local unsigned  sRepinNext;
static _Thread_local const ObjFunction *sRepinRoot;

void jitRepinRoot(const ObjFunction *fn) {
    sRepinRoot = fn;
}

static RepinSite *repinFind(const ObjFunction *fn, uint32_t ip) {
    for (unsigned i = 0; i < REPIN_SITE_TABLE; i++) {
        if (sRepinSites[i].fn == fn && sRepinSites[i].ip == ip) {
            return &sRepinSites[i];
        }
    }
    return NULL;
}

static void repinRemember(const ObjFunction *fn, uint32_t ip) {
    if (repinFind(fn, ip) != NULL) return;
    RepinSite *s = &sRepinSites[sRepinNext++ % REPIN_SITE_TABLE];
    s->fn = fn;
    s->ip = ip;
    s->deopts = 0;
    s->refused = false;
}

bool jitRepinNoteDeopt(const ObjFunction *fn, int64_t ip) {
    if (sRepinNext == 0) return false;
    if (jitDeoptStressOn() || ip < 0 || ip > (int64_t)UINT32_MAX) return false;
    RepinSite *s = repinFind(fn, (uint32_t)ip);
    if (s == NULL || s->refused) return false;
    if (++s->deopts < REPIN_SITE_DEOPTS) return false;
    s->refused = true;
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s: the class re-pin at %u deoptimised %u "
                "times -- compiling it again without\n",
                fn->name ? fn->name->chars : "<anon>", s->ip, s->deopts);
    }
    return true;
}

bool repinInstanceAt(Emit *e, unsigned idx, ObjClass *cls) {
    if (cls == NULL || cls->shapeId == 0 || sRepinRoot == NULL) return false;
    if (idx >= e->depth || e->stackClass[idx] != NULL) return false;
    SlotKind k = e->stack[idx];
    if (k != SLOT_INST && k != SLOT_MAYBE_INST) return false;
    uint32_t ip;
    if (!deoptResumeIp(e, &ip)) return false;
    const RepinSite *s = repinFind(sRepinRoot, ip);
    if (s != NULL && s->refused) return false;
    fpSyncAll(e);
    settleAll(e);
    unsigned reg = valueXReg(e, valueIndexOf(e, idx));
    if (k == SLOT_MAYBE_INST) {
        emit(e, jaiA64SubsXImm(31, reg, 0));
        branchOnDeopt(e, JAI_A64_EQ);
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, reg,
                       (unsigned)offsetof(ObjInstance, klass)));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                       (unsigned)offsetof(ObjClass, shapeId)));
    if (cls->shapeId <= 4095u) {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, cls->shapeId));
    } else {
        emitConst64(e, JIT_SCRATCH_B, (int64_t)cls->shapeId);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
    }
    branchOnDeopt(e, JAI_A64_NE);
    if (e->failed) return false;
    if (!e->measuring) repinRemember(sRepinRoot, ip);
    e->stack[idx]      = SLOT_INST;
    e->stackShape[idx] = cls->shapeId;
    e->stackClass[idx] = cls;
    return true;
}

static void patchForward(Emit *e, unsigned at, unsigned cond, bool cbz) {
    if (e->failed || at >= e->count || e->count > JIT_MAX_INSTS) return;
    int32_t rel = (int32_t)(e->count - at);
    e->code[at] = cbz ? jaiA64CbzRetarget(e->code[at], rel)
                      : jaiA64BCond(cond, rel);
}

bool guardInstanceClasses(Emit *e, unsigned idx, ObjClass *const *want,
                          unsigned n, bool takesNull) {
    if (idx >= e->depth || n == 0 || n > JIT_MAX_GUARD_CLASSES) return false;
    SlotKind k = e->stack[idx];
    if (k != SLOT_INST && k != SLOT_MAYBE_INST) return false;
    fpSyncAll(e);
    settleAll(e);
    unsigned reg = valueXReg(e, valueIndexOf(e, idx));
    unsigned nullSkip = UINT32_MAX;
    if (k == SLOT_MAYBE_INST && takesNull) {
        nullSkip = e->count;
        emit(e, jaiA64CbzX(reg, 0));
    } else if (k == SLOT_MAYBE_INST) {
        emit(e, jaiA64SubsXImm(31, reg, 0));
        branchOnDeopt(e, JAI_A64_EQ);
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, reg,
                       (unsigned)offsetof(ObjInstance, klass)));
    unsigned loop = e->count;
    unsigned hit[JIT_MAX_GUARD_CLASSES];
    for (unsigned i = 0; i < n; i++) {
        emitConst64(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)want[i]);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        hit[i] = e->count;
        emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                       (unsigned)offsetof(ObjClass, superclass)));
    emit(e, jaiA64CbnzX(JIT_SCRATCH_A, (int32_t)loop - (int32_t)e->count));
    branchOnDeopt(e, JAI_A64_NE);
    if (e->failed) return false;
    for (unsigned i = 0; i < n; i++) patchForward(e, hit[i], JAI_A64_EQ, false);
    if (nullSkip != UINT32_MAX) patchForward(e, nullSkip, 0, true);
    if (k == SLOT_MAYBE_INST && !takesNull) e->stack[idx] = SLOT_INST;
    return true;
}

ObjClass *exemplarClassAt(const Emit *e, unsigned idx) {
    if (idx >= e->depth) return NULL;
    Value seen = e->stackSeen[idx];
    if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != NULL) {
        return AS_INSTANCE(seen)->klass;
    }
    int local = e->stackLocal[idx];
    if (local >= 0 && local <= (int)JIT_MAX_SLOTS) {
        seen = e->localSeen[local];
        if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != NULL) {
            return AS_INSTANCE(seen)->klass;
        }
        if (e->observed != NULL && !e->inlining &&
            (unsigned)local < e->base + e->locals) {
            seen = e->observed[local];
            if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != NULL) {
                return AS_INSTANCE(seen)->klass;
            }
        }
    }
    return NULL;
}

#endif
