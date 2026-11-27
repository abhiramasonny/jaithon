// Constructor calls, string concatenation, one-load field reads, and the predicates the call arms check before emitting.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"
#include "vm/gc.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool jitDeclaredFieldKindEnabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FIELD_DECL_KIND");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool simpleInitFields(ObjClass *cls, unsigned argc, uint16_t *slots) {
    Value initv;
    if (cls == NULL) return false;
    if (!jaiClassFindMethod(cls, vm.strInit, &initv)) return false;
    if (!IS_CLOSURE(initv)) return false;
    ObjFunction *ifn = AS_CLOSURE(initv)->fn;
    if (ifn->arity != argc || ifn->defaultCount != 0) return false;
    if (ifn->flags & (FN_VARIADIC | FN_KWREST)) return false;
    if (ifn->upvalueCount != 0) return false;

    const uint8_t *c = ifn->chunk.code;
    int n = ifn->chunk.count;
    int off = 0;
    for (unsigned i = 0; i < argc; i++) {
        if (off + 5 > n || c[off] != OP_GET_LOCAL2) return false;
        if (jaiReadU16(c + off + 1) != 0) return false;
        if (jaiReadU16(c + off + 3) != i + 1) return false;
        off += 5;
        if (off + 6 > n || c[off] != OP_SET_FIELD) return false;
        uint32_t nameIdx = jaiReadU24(c + off + 1);
        if (nameIdx >= (uint32_t)ifn->chunk.constants.count) return false;
        Value nm = ifn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nm)) return false;
        const FieldInfo *fi = jaiClassFieldInfo(cls, AS_STRING(nm));
        if (fi == NULL || fi->isStatic) return false;
        slots[i] = fi->slot;
        off += 6;
    }
    return off < n && c[off] == OP_RETURN_NULL;
}

bool jitSimpleInitSlots(ObjClass *cls, unsigned argc, uint16_t *slots) {
    if (argc > JIT_MAX_ARGS_OUT) return false;
    return simpleInitFields(cls, argc, slots);
}

bool jitSimpleInitClass(ObjClass *cls, unsigned argc) {
    uint16_t slots[JIT_MAX_ARGS_OUT];
    if (argc > JIT_MAX_ARGS_OUT) return false;
    return simpleInitFields(cls, argc, slots);
}

static bool jitInlineAllocOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_ALLOC");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitBareAllocOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_BARE_ALLOC");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool isClassCallee(const Emit *e, unsigned argc) {
    return e->depth >= argc + 1u &&
           e->stack[e->depth - argc - 1] == SLOT_CLASS;
}

unsigned jitShapeLimit(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SHAPE_LIMIT");
        cached = (v != NULL) ? atoi(v) : (int)JAI_OSR_SHAPES;
        if (cached < 1 || cached > (int)JAI_OSR_SHAPES) cached = (int)JAI_OSR_SHAPES;
    }
    return (unsigned)cached;
}

bool concatOperands(const Emit *e, Value *sample) {
    if (e->inlining) return false;
    if (e->depth < 2) return false;
    if (e->stack[e->depth - 1] != SLOT_OBJ) return false;
    if (e->stack[e->depth - 2] != SLOT_OBJ) return false;
    Value sa = e->stackSeen[e->depth - 2], sb = e->stackSeen[e->depth - 1];
    if (!IS_STRING(sa) && !IS_STRING(sb)) return false;
    *sample = IS_STRING(sa) ? sa : sb;
    return true;
}

bool emitStringConcat(Emit *e, Value sample) {
    settleAll(e);
    unsigned ra = valueXReg(e, e->valueDepth - 2);
    unsigned rb = valueXReg(e, e->valueDepth - 1);

    emit(e, jaiA64LdrW(JIT_SCRATCH_A, ra, (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
    branchOnDeopt(e, JAI_A64_NE);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rb, (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
    branchOnDeopt(e, JAI_A64_NE);

    if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2,
                        (void *)&jitStringConcat)) {
        return false;
    }
    unsigned drop;
    if (!popValue(e, &drop, NULL)) return false;
    if (!popValue(e, &drop, NULL)) return false;
    if (!pushValue3(e, SLOT_OBJ, 0, NULL, sample, -1)) return false;
    emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                       e->descOffset +
                           (unsigned)offsetof(JitCallDesc, result) + 8));
    e->wroteHeap = true;
    return true;
}

static bool jitNullPair(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_NULL_PAIR");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool nullLiteralPair(const Emit *e, uint8_t op, SlotKind ka, SlotKind kb) {
    if (!jitNullPair()) return false;
    if (op != OP_EQ && op != OP_NE) return false;
    if (e->depth < 2) return false;
    if (ka == SLOT_OBJ && kb == SLOT_MAYBE_INST &&
        e->stackNullLit[e->depth - 1]) {
        return true;
    }
    return kb == SLOT_OBJ && ka == SLOT_MAYBE_INST &&
           e->stackNullLit[e->depth - 2];
}

static bool jitFusedDiscard(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FUSED_DISCARD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

DiscardKind discardedAfter(const uint8_t *code, int at, int count) {
    if (at >= count) return DISCARD_NO;
    if (code[at] == OP_POP) return DISCARD_POP;
    if (code[at] == OP_POP_RETURN_NULL && jitFusedDiscard()) {
        return DISCARD_POP_RETURN;
    }
    return DISCARD_NO;
}

bool emitFusedReturnNull(Emit *e, ObjFunction *fn) {
    if (e->osr) {
        e->whyNot = "a return inside an OSR loop";
        return false;
    }
    if ((fn->flags & FN_INIT) != 0) {
        e->whyNot = "a discarded call fused with an initialiser's return";
        return false;
    }
    if (e->sawReturn && e->returnKind != SLOT_NULL) {
        if (!jitDynamicReturn() || !mergeReturnKind(e, SLOT_NULL, 0)) {
            e->whyNot = "two different return kinds";
            return false;
        }
    } else {
        e->sawReturn  = true;
        e->returnKind = SLOT_NULL;
    }
    emit(e, jaiA64MovzX(0, 0, 0));
    emitReturnLeave(e, SLOT_NULL);
    return true;
}

bool jitStrIter(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STR_ITER");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitIterStorage(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ITER_STG");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitStringHead(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STR_HEAD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitCompAcc(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_COMP_ACC");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitBuiltinClass(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_BUILTIN_CLASS");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitInvokeSoft(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_INVOKE_SOFT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitOsrGlobalSoft(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_OSR_GLOBAL_SOFT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitGlobalEnum(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_GLOBAL_ENUM");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitInvokeSoftRecv(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_INVOKE_SOFT_RECV");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0 && jitInvokeSoft();
}

bool jitInvokeSoftCold(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_INVOKE_SOFT_COLD");
        cached = (v != NULL && v[0] == '1') ? 1 : 0;
    }
    return cached != 0 && jitInvokeSoft();
}

bool pushLocalAsValue(Emit *e, unsigned slot) {
    if (!pushValue3(e, e->localKind[slot], e->localShape[slot],
                    e->localClass[slot],
                    seenLocal(e, slot),
                    (int)slot)) {
        return false;
    }
    unsigned home = localHomeX(e, slot);
    if (home != 0) {
        xBorrowLocal(e, e->valueDepth - 1, home);
        noteLocalBorrowed(e, slot);
    } else {
        unsigned dst = pushReg(e) - 1;
        unsigned src = localIn(e, slot, dst);
        if (src != dst) emit(e, jaiA64MovX(dst, src));
    }
    return true;
}

bool jitConcatLocals(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_CONCAT_LOCALS");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool emitFieldRead(Emit *e, const JaiJitFieldRead *fr, Value nativeVal,
                          unsigned ridx, unsigned argc, uint32_t afterIp) {
    if (fr->tag != VAL_INT) {
        e->whyNot = "a field-reading builtin whose result is not an int";
        return false;
    }
    unsigned rRecv   = pushReg(e) - argc - 1;
    unsigned skipSlow = 0;

    if (fr->width == 4) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rRecv, fr->offset));
    } else {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, rRecv, fr->offset));
    }

    if (fr->lazy) {
        emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uint64_t)fr->sentinel);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        skipSlow = e->count;
        emit(e, jaiA64BCond(JAI_A64_NE, 0));
        if (!emitDescriptor(e, nativeVal, ridx, argc + 1,
                            (void *)&jitInvokeNative)) {
            return false;
        }
    }

    for (unsigned i = 0; i <= argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
    }
    if (!pushValue(e, SLOT_INT, 0, NULL)) return false;

    if (fr->lazy) {
        unsigned rat = e->descOffset +
                       (unsigned)offsetof(JitCallDesc, result);
        emit(e, jaiA64LdrW(JIT_SCRATCH_B, 31, rat));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, VAL_INT));
        branchOnDeoptAt(e, JAI_A64_NE, afterIp, true);
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, 31, rat + 8));
        if (skipSlow < e->count && e->count <= JIT_MAX_INSTS) {
            e->code[skipSlow] =
                jaiA64BCond(JAI_A64_NE, (int32_t)(e->count - skipSlow));
        }
        e->wroteHeap = true;
    }
    emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_A));
    return true;
}

static bool emitCallOutInner(Emit *e, unsigned argc);

bool emitCallOut(Emit *e, unsigned argc) {
    bool was = e->allocOnlyCall;
    e->allocOnlyCall = false;
    bool ok = emitCallOutInner(e, argc);
    e->allocOnlyCall = was;
    return ok;
}

static bool emitCallOutInner(Emit *e, unsigned argc) {
    ObjClass *cls = e->stackClass[e->depth - argc - 1];
    if (cls == NULL) { e->whyNot = "callee class"; return false; }

    uint16_t fslots[JIT_MAX_ARGS_OUT];
    if (argc <= JIT_MAX_ARGS_OUT && simpleInitFields(cls, argc, fslots)) {
        e->allocOnlyCall = true;
        unsigned first = e->depth - argc;
        SlotKind kinds[JIT_MAX_ARGS_OUT];
        unsigned regs[JIT_MAX_ARGS_OUT];
        for (unsigned i = 0; i < argc; i++) {
            kinds[i] = e->stack[first + i];
            if (kinds[i] != SLOT_INT && kinds[i] != SLOT_FLOAT &&
                kinds[i] != SLOT_BOOL && kinds[i] != SLOT_INST &&
                kinds[i] != SLOT_LIST && kinds[i] != SLOT_OBJ &&
                kinds[i] != SLOT_MAYBE_INST) {
                e->whyNot = "an argument kind a field cannot take";
                return false;
            }
            regs[i] = valueBankReg(e, first + i - (e->depth - e->valueDepth));
        }
        const size_t instBytes =
            sizeof(ObjInstance) + sizeof(Value) * (size_t)cls->fieldCount;
        unsigned skipSlow = 0;
        bool haveFast = jaiSmallServes(instBytes);
        const bool whole = jitBareAllocOn();
        bool bare = whole && haveFast && argc == cls->fieldCount && argc <= 64u;
        if (bare) {
            uint64_t seen = 0;
            for (unsigned i = 0; i < argc; i++) {
                if (fslots[i] >= 64u || (seen & ((uint64_t)1 << fslots[i]))) {
                    bare = false;
                    break;
                }
                seen |= (uint64_t)1 << fslots[i];
            }
        }
        const unsigned grains = 2u + (unsigned)cls->fieldCount;
        const bool inl = haveFast && jitInlineAllocOn() &&
                         jaiPageKind[OBJ_INSTANCE] != 0 &&
                         grains <= JAI_SMALL_CLASSES && cls->fieldCount <= 0xffffu &&
                         jaiA64PairOffFits((int32_t)(16u * grains) - 16);
        unsigned skipInline = 0;
        if (haveFast) {
            noteScratchClobber(e);
        }
        if (inl) {
            JaiPageCursor *pc = &jaiPageCursor[grains];
            emitConst64(e, 1, (int64_t)(uintptr_t)pc);
            emit(e, jaiA64LdrX(2, 1, (unsigned)offsetof(JaiPageCursor, freeMask)));
            emit(e, jaiA64SubsXImm(31, 2, 0));
            unsigned miss = e->count;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
            emit(e, jaiA64SubXImm(3, 2, 1));
            emit(e, jaiA64AndX(3, 3, 2));
            emit(e, jaiA64StrX(3, 1, (unsigned)offsetof(JaiPageCursor, freeMask)));
            emit(e, jaiA64LdrX(4, 1, (unsigned)offsetof(JaiPageCursor, wordBase)));
            emit(e, jaiA64RbitX(2, 2));
            emit(e, jaiA64ClzX(2, 2));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, 4, 2, 4));
            emit(e, jaiA64LdrX(5, 1, (unsigned)offsetof(JaiPageCursor, epochHi)));
            emit(e, jaiA64MovzX(6, OBJ_INSTANCE, 0));
            emit(e, jaiA64OrrX(5, 5, 6));
            emit(e, jaiA64StpOff(5, 31, JIT_SCRATCH_C, 0));
            emitConst64(e, 7, (int64_t)(uintptr_t)cls);
            emit(e, jaiA64MovzX(8, cls->fieldCount, 0));
            emit(e, jaiA64StpOff(7, 8, JIT_SCRATCH_C, 16));
            if (!bare) {
                for (unsigned f = 0; f < cls->fieldCount; f++)
                    emit(e, jaiA64StpOff(31, 31, JIT_SCRATCH_C,
                                         (int32_t)(32u + 16u * f)));
            }
            skipInline = e->count;
            emit(e, jaiA64B(0));
            if (miss < e->count && e->count <= JIT_MAX_INSTS)
                e->code[miss] = jaiA64BCond(JAI_A64_EQ, (int32_t)(e->count - miss));
        }
        if (haveFast) {
            emitConst64(e, 0, (int64_t)(uintptr_t)cls);
            emitConst64(e, JIT_SCRATCH_A,
                        bare ? (int64_t)(uintptr_t)&jitInstanceAllocBare
                             : (int64_t)(uintptr_t)&jitInstanceAlloc);
            emit(e, jaiA64Blr(JIT_SCRATCH_A));
            emit(e, jaiA64MovX(JIT_SCRATCH_C, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, 0));
            skipSlow = e->count;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
        }
        if (!emitDescriptor(e, OBJ_VAL((Obj *)cls), first, 0,
                            (void *)&jitNewInstance)) {
            return false;
        }
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        if (haveFast && skipSlow < e->count && e->count <= JIT_MAX_INSTS) {
            e->code[skipSlow] =
                jaiA64BCond(JAI_A64_NE, (int32_t)(e->count - skipSlow));
        }
        emitPromotedReload(e);
        if (inl && skipInline < e->count && e->count <= JIT_MAX_INSTS)
            e->code[skipInline] = jaiA64B((int32_t)(e->count - skipInline));
        for (unsigned i = 0; i < argc; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_CLASS) return false;
        e->depth--;
        if (!pushValue(e, SLOT_INST, cls->shapeId, cls)) return false;
        unsigned rinst = pushReg(e) - 1;
        for (unsigned i = 0; i < argc; i++) {
            unsigned at = (unsigned)offsetof(ObjInstance, fields) +
                          (unsigned)fslots[i] * (unsigned)sizeof(Value);
            emitTagFor(e, kinds[i], regs[i], JIT_SCRATCH_A, JIT_SCRATCH_B);
            if (whole && jaiA64PairOffFits((int32_t)at)) {
                emit(e, jaiA64StpOff(JIT_SCRATCH_A, regs[i], JIT_SCRATCH_C, (int32_t)at));
            } else {
                emit(e, jaiA64StrW(JIT_SCRATCH_A, JIT_SCRATCH_C, at));
                emit(e, jaiA64StrX(regs[i], JIT_SCRATCH_C, at + 8));
            }
        }
        emit(e, jaiA64MovX(rinst, JIT_SCRATCH_C));
        e->wroteHeap = true;
        return true;
    }

    if (!emitDescriptor(e, OBJ_VAL((Obj *)cls), e->depth - argc, argc,
                        (void *)&jitCallOut)) {
        return false;
    }

    for (unsigned i = 0; i < argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) { e->whyNot = "call argument"; return false; }
    }
    if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_CLASS) {
        e->whyNot = "callee was not where it should be";
        return false;
    }
    e->depth--;

    if (!pushValue(e, SLOT_INST, cls->shapeId, cls)) return false;
    emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                       e->descOffset + (unsigned)offsetof(JitCallDesc, result) + 8));
    e->wroteHeap = true;
    return true;
}

#else

#endif
