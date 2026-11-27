// Out-of-line stubs a call leaves behind: the deoptimised-callee continuation and the list-grow slow path.
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

void emitSelfSlowStubs(Emit *e, ObjClosure *closure) {
    for (unsigned si = 0; si < e->selfSlowCount; si++) {
        e->selfSlow[si].stub = (int)e->count;
        unsigned d = e->descOffset;
        unsigned resultAt = d + (unsigned)offsetof(JitCallDesc, result);

        emit(e, jaiA64SubsXImm(31, 1, 2));
        emit(e, jaiA64BCond(JAI_A64_EQ,
                            (int32_t)(e->exceptionExit - (int)e->count)));

        emit(e, jaiA64SubsXImm(31, 1, 4));
        if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; break; }
        e->fixups[e->fixupCount].instIndex    = (int)e->count;
        e->fixups[e->fixupCount].targetOffset =
            FIXUP_DEOPT - e->selfSlow[si].deoptBail;
        e->fixups[e->fixupCount].conditional  = true;
        e->fixups[e->fixupCount].depth        = -1;
        e->fixupCount++;
        emit(e, jaiA64BCond(JAI_A64_NE, 0));

        if (e->selfSlow[si].roots > 0) {
            emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gJitFrames);
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, 31, d));
            emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_C,
                               (unsigned)offsetof(JitCallDesc, link)));
            emit(e, jaiA64StrX(JIT_SCRATCH_C, JIT_SCRATCH_A, 0));
        }
        if (e->selfSlow[si].calleeFromReg) {
            emit(e, jaiA64MovX(0, e->selfSlow[si].calleeReg));
        } else {
            emitConst64(e, 0, (int64_t)(uintptr_t)(e->selfSlow[si].callee != NULL
                                                       ? e->selfSlow[si].callee
                                                       : closure));
        }
        emit(e, jaiA64AddXImm(1, 31, resultAt));
        emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)&jaiJitFinishDeopt);
        emit(e, jaiA64Blr(JIT_SCRATCH_D));
        if (e->selfSlow[si].roots > 0) {
            emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gJitFrames);
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, 31, d));
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C,
                               (unsigned)offsetof(JitCallDesc, link)));
            emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
        }
        emit(e, jaiA64SubsXImm(31, 0, 0));
        emit(e, jaiA64BCond(JAI_A64_EQ,
                            (int32_t)(e->exceptionExit - (int)e->count)));

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, resultAt));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, e->selfSlow[si].tag));
        if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; break; }
        e->fixups[e->fixupCount].instIndex    = (int)e->count;
        e->fixups[e->fixupCount].targetOffset =
            FIXUP_DEOPT - e->selfSlow[si].deoptKind;
        e->fixups[e->fixupCount].conditional  = true;
        e->fixups[e->fixupCount].depth        = -1;
        e->fixupCount++;
        emit(e, jaiA64BCond(JAI_A64_NE, 0));
        // Load one byte for a bool: BOOL_VAL writes only one byte of the Value union.
        if (e->selfSlow[si].tag == VAL_BOOL) {
            emit(e, jaiA64LdrByte(e->selfSlow[si].resultReg, 31, resultAt + 8));
        } else {
            emit(e, jaiA64LdrX(e->selfSlow[si].resultReg, 31, resultAt + 8));
        }

        // Check the type before the shape: a wrong type reads another layout without faulting.
        if (e->selfSlow[si].retType >= 0) {
            unsigned rr = e->selfSlow[si].resultReg;
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rr,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A,
                                   (unsigned)e->selfSlow[si].retType));
            if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; break; }
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset =
                FIXUP_DEOPT - e->selfSlow[si].deoptKind;
            e->fixups[e->fixupCount].conditional  = true;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            if (e->selfSlow[si].retShape != 0) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, rr,
                                   (unsigned)offsetof(ObjInstance, klass)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                   (unsigned)offsetof(ObjClass, shapeId)));
                emitConst64(e, JIT_SCRATCH_B,
                            (int64_t)e->selfSlow[si].retShape);
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; break; }
                e->fixups[e->fixupCount].instIndex    = (int)e->count;
                e->fixups[e->fixupCount].targetOffset =
                    FIXUP_DEOPT - e->selfSlow[si].deoptKind;
                e->fixups[e->fixupCount].conditional  = true;
                e->fixups[e->fixupCount].depth        = -1;
                e->fixupCount++;
                emit(e, jaiA64BCond(JAI_A64_NE, 0));
            }
        }
        emit(e, jaiA64B((int32_t)(e->selfSlow[si].returnTo - (int)e->count)));
    }
}

#define GROW_KEEP_BYTES 288u
static int growKeepOffset(unsigned reg) {
    if (reg <= 8u) return (int)(reg * 8u);
    if (reg >= 13u && reg <= 17u) return (int)((reg - 4u) * 8u);
    return -1;
}

static void growKeepSave(Emit *e, bool save, uint32_t gpMask, uint32_t fpMask) {
    static const unsigned gp[14] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17};
    for (unsigned i = 0; i < 14; i += 2) {
        unsigned a = gp[i], b = gp[i + 1];
        bool ha = (gpMask >> a) & 1u, hb = (gpMask >> b) & 1u;
        unsigned at = (unsigned)growKeepOffset(a);
        unsigned bt = (unsigned)growKeepOffset(b);
        if (ha && hb) {
            emit(e, save ? jaiA64StpOff(a, b, 31, (int)at)
                         : jaiA64LdpOff(a, b, 31, (int)at));
        } else if (ha) {
            emit(e, save ? jaiA64StrX(a, 31, at) : jaiA64LdrX(a, 31, at));
        } else if (hb) {
            emit(e, save ? jaiA64StrX(b, 31, bt) : jaiA64LdrX(b, 31, bt));
        }
    }
    static const unsigned fp[20] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17,
                                    18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
    unsigned at = 112u;
    for (unsigned i = 0; i < 20; i += 2, at += 16u) {
        unsigned a = fp[i], b = fp[i + 1];
        bool ha = (fpMask >> a) & 1u, hb = (fpMask >> b) & 1u;
        if (ha && hb) {
            emit(e, save ? jaiA64StpDOff(a, b, 31, (int32_t)at)
                         : jaiA64LdpDOff(a, b, 31, (int32_t)at));
        } else if (ha) {
            emit(e, save ? jaiA64StrD(a, 31, at) : jaiA64LdrD(a, 31, at));
        } else if (hb) {
            emit(e, save ? jaiA64StrD(b, 31, at + 8u)
                         : jaiA64LdrD(b, 31, at + 8u));
        }
    }
}

static bool jitGrowKeepUsedOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_GROW_KEEP_USED");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static void growKeepMasks(const Emit *e, uint32_t *gpMask, uint32_t *fpMask) {
    if (!jitGrowKeepUsedOn()) {
        *gpMask = 0xffffffffu;
        *fpMask = 0xffffffffu;
        return;
    }
    uint32_t gpm = 0x1ffu, fpm = 0;
    for (unsigned i = 0; i < e->count; i++) {
        uint32_t w = e->code[i];
        uint32_t f0 = 1u << (w & 31u);
        uint32_t f5 = 1u << ((w >> 5) & 31u);
        uint32_t f10 = 1u << ((w >> 10) & 31u);
        uint32_t f16 = 1u << ((w >> 16) & 31u);
        bool ldst = (w & 0x0A000000u) == 0x08000000u;
        if ((w & 0x0C000000u) == 0x0C000000u) {
            fpm |= f0 | f5 | f10 | f16;
            gpm |= f0;
            if (ldst) gpm |= f5;
        } else {
            gpm |= f0;
            if (ldst) gpm |= f5 | f10;
        }
    }
    *gpMask = gpm;
    *fpMask = fpm;
}

static void growKeepArg(Emit *e, unsigned dst, unsigned src,
                        uint32_t gpMask) {
    int at = growKeepOffset(src);
    if (at >= 0 && ((gpMask >> src) & 1u)) {
        emit(e, jaiA64LdrX(dst, 31, (unsigned)at));
    } else {
        emit(e, jaiA64MovX(dst, src));
    }
}

static bool jitShapeSiblingsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_SHAPE_SIBLINGS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

void emitGrowStubs(Emit *e) {
    if (jitShapeSiblingsOn()) {
        for (unsigned gi = 0; gi < e->growCount; gi++) {
            if (!e->grow[gi].shape || e->grow[gi].target < 0) continue;
            for (unsigned gj = 0; gj < e->growCount; gj++) {
                if (e->grow[gj].target == e->grow[gi].target &&
                    e->grow[gj].tag == VAL_OBJ) {
                    e->grow[gi].shape = false;
                    break;
                }
            }
        }
    }
    for (unsigned ci = 0; ci < e->coldCount; ci++) {
        e->cold[ci].stub = (int)e->count;
        if (e->cold[ci].kind == 1) {
            unsigned ro = e->cold[ci].rOut, rc = e->cold[ci].rCount;
            bool w = e->cold[ci].countW;
            emit(e, w ? jaiA64AddXUxtw(ro, ro, rc) : jaiA64AddX(ro, ro, rc));
            emit(e, w ? jaiA64SubsXUxtw(31, ro, rc)
                      : jaiA64SubsXReg(31, ro, rc));
            if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
            bool always = jitDeoptStressOn();
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset =
                FIXUP_DEOPT - (unsigned)e->cold[ci].deoptK;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_HS, 0));
        } else if (e->cold[ci].kind == 2) {
            bool always = jitDeoptStressOn();
            unsigned dk = (unsigned)e->cold[ci].deoptK;
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, LIST_STORE_BOXED));
            if (e->fixupCount + 2u > JIT_MAX_FIXUPS) { e->failed = true; return; }
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - dk;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, e->cold[ci].rItems,
                                  JIT_SCRATCH_B, 4));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, e->cold[ci].tag));
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - dk;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 8));
        } else if (e->cold[ci].kind == 3) {
            bool always = jitDeoptStressOn();
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, LIST_STORE_BOXED));
            if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset =
                FIXUP_DEOPT - (unsigned)e->cold[ci].deoptK;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_NE, 0));
            emitListElemStore(e, LIST_STORE_BOXED, e->cold[ci].tag,
                              e->cold[ci].rOut);
        } else if (e->cold[ci].kind == 4) {
            bool always = jitDeoptStressOn();
            unsigned dk = (unsigned)e->cold[ci].deoptK;
            if (e->fixupCount + 2u > JIT_MAX_FIXUPS) { e->failed = true; return; }
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, LIST_STORE_BOXED));
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - dk;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_C,
                               (unsigned)offsetof(ObjList, items)));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                  JIT_SCRATCH_A, 4));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_C, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, e->cold[ci].tag));
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - dk;
            e->fixups[e->fixupCount].conditional  = !always;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, always ? jaiA64B(0) : jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 8));
        } else {
            emit(e, e->cold[ci].insn);
        }
        emit(e, jaiA64B((int32_t)(e->cold[ci].returnTo - (int)e->count)));
    }
    uint32_t gpMask = 0, fpMask = 0;
    if (e->growCount > 0) growKeepMasks(e, &gpMask, &fpMask);
    for (unsigned gi = 0; gi < e->growCount; gi++) {
        e->grow[gi].stub = (int)e->count;
        if (e->grow[gi].keeps) {
            _Static_assert(GROW_KEEP_BYTES >= 112u + 20u * 8u,
                           "the keep area holds 14 X and 20 D registers");
            _Static_assert(GROW_KEEP_BYTES % 16u == 0u,
                           "sp stays 16-aligned across the call");
            emit(e, jaiA64SubXImm(31, 31, GROW_KEEP_BYTES));
            growKeepSave(e, true, gpMask, fpMask);
            growKeepArg(e, 0, e->grow[gi].listReg, gpMask);
            growKeepArg(e, 2, e->grow[gi].valReg, gpMask);
            emit(e, jaiA64MovzX(1, e->grow[gi].tag, 0));
            emit(e, jaiA64MovzX(3, e->grow[gi].shape ? 1u : 0u, 0));
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)&jitListGrow);
            emit(e, jaiA64Blr(JIT_SCRATCH_D));
            emit(e, jaiA64MovX(JIT_SCRATCH_B, 0));
            growKeepSave(e, false, gpMask, fpMask);
            emit(e, jaiA64AddXImm(31, 31, GROW_KEEP_BYTES));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
            emit(e, jaiA64BCond(JAI_A64_NE,
                                (int32_t)(e->exceptionExit - (int)e->count)));
            emit(e, jaiA64LdrW(e->grow[gi].countReg, e->grow[gi].listReg,
                               (unsigned)offsetof(ObjList, count)));
            emit(e, jaiA64B((int32_t)(e->grow[gi].returnTo - (int)e->count)));
            continue;
        }
        emit(e, jaiA64MovX(0, e->grow[gi].listReg));
        emit(e, jaiA64MovzX(1, e->grow[gi].tag, 0));
        emit(e, jaiA64MovX(2, e->grow[gi].valReg));
        emit(e, jaiA64MovzX(3, e->grow[gi].shape ? 1u : 0u, 0));
        emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)&jitListGrow);
        emit(e, jaiA64Blr(JIT_SCRATCH_D));
        emit(e, jaiA64SubsXImm(31, 0, 0));
        emit(e, jaiA64BCond(JAI_A64_NE,
                            (int32_t)(e->exceptionExit - (int)e->count)));
        emit(e, jaiA64LdrW(e->grow[gi].countReg, e->grow[gi].listReg,
                           (unsigned)offsetof(ObjList, count)));
        emit(e, jaiA64B((int32_t)(e->grow[gi].returnTo - (int)e->count)));
    }
}

#endif
