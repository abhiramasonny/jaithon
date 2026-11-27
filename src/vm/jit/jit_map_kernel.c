// arm64 JIT map and filter kernels: a one-argument body compiled again with the element loop inside it.

#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

JitMapRun gJitMapRun;
bool    gMapKernel;
uint8_t gMapKernelKind;
uint8_t *gMapKernelEntry;

void emitMapKernelNext(Emit *e, SlotKind k) {
    if (k != (SlotKind)e->mapKernelKind) {
        e->whyNot = "a map kernel returning another kind";
        return;
    }
    unsigned rI = e->mapKernelReg, rG = rI + 2u, rJ = rI + 3u;
    if (k == SLOT_BOOL) {
        emit(e, jaiA64SubsXImm(31, 0, 0));
        emit(e, jaiA64BCond(JAI_A64_EQ, 6));
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                           (unsigned)offsetof(JitMapRun, src)));
        emit(e, jaiA64LdrXRegLsl3(JIT_SCRATCH_D, JIT_SCRATCH_C, rI));
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                           (unsigned)offsetof(JitMapRun, dst)));
        emit(e, jaiA64StrXIdx(JIT_SCRATCH_D, JIT_SCRATCH_C, rJ));
        emit(e, jaiA64AddXImm(rJ, rJ, 1));
        emit(e, jaiA64AddXImm(rI, rI, 1));
        emit(e, jaiA64B(e->mapKernelHead - (int)e->count));
        return;
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG, (unsigned)offsetof(JitMapRun, dst)));
    emit(e, jaiA64StrXIdx(0, JIT_SCRATCH_C, rI));
    emit(e, jaiA64AddXImm(rI, rI, 1));
    emit(e, jaiA64B(e->mapKernelHead - (int)e->count));
}

bool jaiJitMapKernelOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_MAP_KERNEL");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind) {
    ObjFunction *fn = closure->fn;
    if (kind != (uint8_t)SLOT_INT && kind != (uint8_t)SLOT_FLOAT &&
        kind != (uint8_t)SLOT_BOOL) {
        return NULL;
    }
    if (fn->upvalueCount != 0 || fn->arity != 1) return NULL;
    if (!eligible(fn)) return NULL;
    static size_t kernelBytes;
    JaiCodeArena *arena = jaiJitArena();
    if (arena == NULL || kernelBytes >= arena->capacity / 8 ||
        arena->used >= arena->capacity / 4 * 3) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] map kernel for %s: out of arena budget\n",
                    jitFnLabel(fn));
        }
        return NULL;
    }
    size_t usedBefore = arena->used;

    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    ObjFunction *oldBlk = fn->jitBlockedOn;
    uint8_t  oldKind[8];
    uint32_t oldShape[8];
    memcpy(oldKind,  fn->jitParamKind,  sizeof oldKind);
    memcpy(oldShape, fn->jitParamShape, sizeof oldShape);

    bool dynamic[JIT_MAX_SLOTS + 1], need[JIT_MAX_SLOTS + 1];
    bool nullable[JIT_MAX_SLOTS + 1], needNull[JIT_MAX_SLOTS + 1];
    memset(dynamic, 0, sizeof dynamic);
    memset(nullable, 0, sizeof nullable);
    memset(need, 0, sizeof need);
    memset(needNull, 0, sizeof needNull);
    gMapKernel = true;
    gMapKernelKind = kind;
    gMapKernelEntry = NULL;
    bool ok = compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                              needNull, false);
    gMapKernel = false;
    uint8_t *entry = ok ? gMapKernelEntry : NULL;
    if (arena->used > usedBefore) kernelBytes += arena->used - usedBefore;

    fn->jitBlockedOn   = oldBlk;
    fn->jitFunc        = old;
    fn->jitArgCount    = oldArgC;
    fn->jitArgBase     = oldArgB;
    fn->jitReturnKind  = oldRet;
    fn->jitReturnKnown = oldRetK;
    fn->jitReturnShape = oldRetS;
    fn->jitFuncNoWrite = oldNoWr;
    memcpy(fn->jitParamKind,  oldKind,  sizeof oldKind);
    memcpy(fn->jitParamShape, oldShape, sizeof oldShape);
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] map kernel for %s: %s\n", jitFnLabel(fn),
                entry != NULL ? "compiled" : "declined");
    }
    return entry;
}

#else

uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind) {
    (void)closure; (void)slotBase; (void)kind; return NULL;
}
bool jaiJitMapKernelOn(void) { return false; }

#endif
