// jit_stack.c is the operand-stack model: the value and FP register banks,
// deferred literals, and pushing, popping and signing stack entries.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static unsigned valueBankBase(const Emit *e) {
    if (e->scratchValues) return JIT_INL_BANK;
    return JIT_FIRST_SAVED + regBase(e) + (e->usesUpvalues ? 1u : 0u);
}

unsigned valueBankRoom(const Emit *e) {
    if (e->scratchValues) return e->scratchRoom;
    unsigned taken = regBase(e) + (e->usesUpvalues ? 1u : 0u);
    unsigned saved = taken < JIT_MAX_SAVED ? JIT_MAX_SAVED - taken : 0u;
    if (e->splitAt != 0) {
        unsigned room = JIT_SCRATCH_BANK_COUNT;
        if (e->osr && e->scratchRoom < room) room = e->scratchRoom;
        return saved < e->splitAt ? saved : e->splitAt + room;
    }
    return saved;
}

static bool inlineOwnBank(const Emit *e) {
    return e->inlining && !e->scratchValues && !e->inlShared;
}

unsigned valueBankReg(const Emit *e, unsigned idx) {
    if (e->splitAt != 0 && idx >= e->splitAt) {
        return JIT_INL_BANK + (idx - e->splitAt);
    }
    return valueBankBase(e) + idx;
}

unsigned valueXReg(const Emit *e, unsigned idx) {
    if (inlineOwnBank(e) && idx >= e->inlValueBase) {
        return JIT_INL_BANK + (idx - e->inlValueBase);
    }
    return valueBankReg(e, idx);
}

unsigned pushReg(const Emit *e) {
    if (e->valueDepth == 0) return valueXReg(e, 0);
    return valueXReg(e, e->valueDepth - 1) + 1;
}

unsigned fpRegAt(const Emit *e, unsigned idx) {
    if (inlineOwnBank(e) && idx >= e->inlValueBase) {
        return JIT_INL_FP_BANK + (idx - e->inlValueBase);
    }
    return JIT_FP_BANK + idx;
}

unsigned fpHeldIn(const Emit *e, unsigned idx) {
    if (e->fpBorrow & (1u << idx)) return e->fpBorrowReg[idx];
    return fpRegAt(e, idx);
}

void fpSyncOne(Emit *e, unsigned idx) {
    if (!(e->fpLive & (1u << idx))) return;
    unsigned d = fpHeldIn(e, idx);
    e->fpLive   &= ~(1u << idx);
    e->fpBorrow &= ~(1u << idx);
    emit(e, jaiA64FmovXD(valueXReg(e, idx), d));
}

void fpReleaseHome(Emit *e, unsigned reg) {
    e->localEpoch++;
    if (e->fpBorrow == 0 || reg == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->fpBorrow & (1u << i)) == 0) continue;
        if (e->fpBorrowReg[i] != reg) continue;
        e->fpBorrow &= ~(1u << i);
        emit(e, jaiA64FmovDD(fpRegAt(e, i), reg));
    }
}

void fpReleaseAll(Emit *e) {
    if (e->fpBorrow == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->fpBorrow & (1u << i)) == 0) continue;
        e->fpBorrow &= ~(1u << i);
        emit(e, jaiA64FmovDD(fpRegAt(e, i), e->fpBorrowReg[i]));
    }
}

void fpSyncAll(Emit *e) {
    if (e->fpLive == 0) return;
    for (unsigned i = 0; i < 32u; i++) fpSyncOne(e, i);
}


unsigned fpOperand(Emit *e, unsigned idx) {
    if (e->fpBorrow & (1u << idx)) return e->fpBorrowReg[idx];
    unsigned d = fpRegAt(e, idx);
    if (!(e->fpLive & (1u << idx))) {
        emit(e, jaiA64FmovDX(d, xHeldIn(e, idx)));
    }
    return d;
}

static bool earlyBindTier(const Emit *e) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FN_BIND_EARLY");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return e->osr || (e->spilled && cached != 0);
}

static bool jitWideCarry(void) {
    return true;
}

unsigned jitCarryLimit(void) {
    return jitWideCarry() ? JIT_MAX_CARRY : 64u;
}

static unsigned jitHomeEarlyLimit(void) {
    return jitWideCarry() ? JIT_MAX_HOME_EARLY : 32u;
}

bool jitFTwo(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FTWO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitFpReread(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FP_REREAD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void fpSrcNote(Emit *e, unsigned idx, unsigned slot) {
    if (idx >= 32u || slot > JIT_MAX_SLOTS || !jitFpReread()) return;
    e->fpSrc |= 1u << idx;
    e->fpSrcSlot[idx]  = (uint8_t)slot;
    e->fpSrcEpoch[idx] = e->localEpoch;
}

unsigned fpOperandReread(Emit *e, unsigned idx) {
    if (idx < 32u && (e->fpSrc & (1u << idx)) != 0 &&
        (e->fpLive & (1u << idx)) == 0 && !e->fpOff &&
        e->fpSrcEpoch[idx] == e->localEpoch) {
        unsigned slot = e->fpSrcSlot[idx];
        if (slot <= JIT_MAX_SLOTS && e->localKind[slot] == SLOT_FLOAT &&
            !e->dynamicLocal[slot]) {
            noteSlotCost(e, slot, 0u, 3u);
            unsigned home = (e->osr || e->spilled) ? e->slotFpReg[slot] : 0u;
            if (home != 0) return home;
        }
    }
    return fpOperand(e, idx);
}

void fpClaim(Emit *e, unsigned idx) {
    e->fpLive |= 1u << idx;
    e->fpBorrow &= ~(1u << idx);
    e->fpSrc &= ~(1u << idx);
    e->fTwo &= ~(1u << idx);
}

void fpBorrowLocal(Emit *e, unsigned idx, unsigned reg) {
    e->fpLive |= 1u << idx;
    e->fpBorrow |= 1u << idx;
    e->fpBorrowReg[idx] = (uint8_t)reg;
}

unsigned fpBindDest(Emit *e, unsigned slot, unsigned bank) {
    if (!earlyBindTier(e) || e->slotFpReg[slot] == 0) return bank;
    fpReleaseHome(e, e->slotFpReg[slot]);
    return e->slotFpReg[slot];
}

unsigned fpBindLookahead(Emit *e, const uint8_t *code, int next,
                                int stop, const ObjFunction *fn,
                                uint32_t *bindOffOut) {
    if (!earlyBindTier(e) || e->fpOff || e->inlining) return 0;
    if (e->homeEarlyCount >= jitHomeEarlyLimit()) return 0;
    if (next < stop && code[next] == OP_TYPE_GUARD) {
        if (next + 4 > stop) return 0;
        uint32_t idx = jaiReadU24(code + next + 1);
        if (idx >= (uint32_t)fn->chunk.constants.count) return 0;
        Value t = fn->chunk.constants.data[idx];
        if (!IS_STRING(t) || strcmp(AS_STRING(t)->chars, "float") != 0) return 0;
        next += 4;
    }
    if (next + 3 > stop || code[next] != OP_BIND) return 0;
    unsigned slot = jaiReadU16(code + next + 1);
    if (slot > JIT_MAX_SLOTS || slot >= e->locals) return 0;
    if (e->dynamicLocal[slot] || e->slotFpReg[slot] == 0) return 0;
    *bindOffOut = (uint32_t)next;
    return e->slotFpReg[slot];
}

bool anyDeferred(const Emit *e) {
    return (e->kPend | e->xBorrow) != 0;
}

static void settleEntry(Emit *e, unsigned idx) {
    if (e->kPend & (1u << idx)) {
        e->kPend &= ~(1u << idx);
        emitConst64(e, valueXReg(e, idx), e->kPendVal[idx]);
        return;
    }
    if (e->xBorrow & (1u << idx)) {
        unsigned src = e->xBorrowReg[idx];
        e->xBorrow &= ~(1u << idx);
        emit(e, jaiA64MovX(valueXReg(e, idx), src));
    }
}

void settleAll(Emit *e) {
    if (!anyDeferred(e)) return;
    for (unsigned i = 0; i < 32u; i++) settleEntry(e, i);
}

unsigned xHeldIn(Emit *e, unsigned idx) {
    if (e->xBorrow & (1u << idx)) return e->xBorrowReg[idx];
    if (e->kPend & (1u << idx)) settleEntry(e, idx);
    return valueXReg(e, idx);
}

bool pendingImm12(const Emit *e, unsigned idx, int64_t *out) {
    if ((e->kPend & (1u << idx)) == 0) return false;
    int64_t k = e->kPendVal[idx];
    if (k < -4095 || k > 4095) return false;
    *out = k;
    return true;
}

void emitCmpImm(Emit *e, unsigned rn, int64_t k) {
    if (k >= 0) emit(e, jaiA64SubsXImm(31, rn, (unsigned)k));
    else        emit(e, jaiA64AddsXImm(31, rn, (unsigned)(-k)));
}

void emitAddSubImm(Emit *e, unsigned rd, unsigned rn, int64_t k,
                          bool subtract) {
    bool down = subtract ? (k >= 0) : (k < 0);
    unsigned m = (unsigned)(k >= 0 ? k : -k);
    if (down) emit(e, jaiA64SubsXImm(rd, rn, m));
    else      emit(e, jaiA64AddsXImm(rd, rn, m));
}

bool pushValue3(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass,
                       Value seen, int fromLocal) {
    if (e->depth >= JIT_MAX_STACK) {
        e->whyNot = "the operand stack is deeper than the model allows";
        return false;
    }
    if (kind == SLOT_MAYBE_OBJ && !jitMaybeObjStackOn()) {
        e->whyNot = "an object-or-null on the operand stack";
        return false;
    }
    if (kind == SLOT_DYNAMIC) {
        e->whyNot = "a dynamic return kind on the operand stack";
        return false;
    }
    if (!e->measuring && inlineOwnBank(e) &&
        e->valueDepth + 1u - e->inlValueBase > JIT_SCRATCH_BANK_COUNT) {
        e->whyNot = "an inlined body wants more registers than a call leaves free";
        return false;
    }
    if (!e->measuring && !inlineOwnBank(e) &&
        e->valueDepth + 1 > valueBankRoom(e)) {
        e->whyNot = "more live values than there are callee-saved registers";
        return false;
    }
    e->stackShape[e->depth] = shape;
    e->stackClass[e->depth] = klass;
    e->stackSeen[e->depth]  = seen;
    e->stackLocal[e->depth] = fromLocal;
    e->stackLocalEpoch[e->depth] = e->localEpoch;
    e->stackAscii[e->depth] = false;
    e->stackNullLit[e->depth] = false;
    e->stackUnit[e->depth]  = false;
    e->stackPinned[e->depth] = false;
    e->stackMixed[e->depth] = false;
    e->stackObjType[e->depth] = 0;
    e->stackElem[e->depth] = NULL_VAL;
    e->stackElemDecl[e->depth] =
        (fromLocal >= 0 && fromLocal <= (int)JIT_MAX_SLOTS)
            ? e->localElemDecl[fromLocal] : 0;
    e->stackObjType[e->depth] =
        (fromLocal >= 0 && fromLocal <= (int)JIT_MAX_SLOTS)
            ? e->localObjType[fromLocal] : 0;
    e->stack[e->depth++] = kind;
    e->fpLive   &= ~(1u << e->valueDepth);
    e->fpBorrow &= ~(1u << e->valueDepth);
    e->fpSrc    &= ~(1u << e->valueDepth);
    e->kPend    &= ~(1u << e->valueDepth);
    e->kKnown   &= ~(1u << e->valueDepth);
    e->fTwo     &= ~(1u << e->valueDepth);
    e->xBorrow  &= ~(1u << e->valueDepth);
    e->idxKnown &= ~(1u << e->valueDepth);
    e->valueDepth++;
    if (e->valueDepth > e->maxValue &&
        !(e->inlining && !e->inlShared && e->valueDepth > e->inlValueBase)) {
        e->maxValue = e->valueDepth;
    }
    if (e->valueDepth > e->maxValueAll) e->maxValueAll = e->valueDepth;
    return true;
}

bool pushValue(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass) {
    return pushValue3(e, kind, shape, klass, NULL_VAL, -1);
}

SlotKind knownFieldKind(const Emit *e, int local, uint16_t field) {
    if (local < 0) return SLOT_SELF;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == local && e->known[i].field == field) {
            return e->known[i].kind;
        }
    }
    return SLOT_SELF;
}

void recordFieldStore(Emit *e, int local, uint16_t field, SlotKind kind) {
    unsigned out = 0;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].field == field) continue;
        e->known[out++] = e->known[i];
    }
    e->knownCount = out;
    if (local < 0) return;
    if (e->knownCount >= 16) return;
    e->known[e->knownCount].local = local;
    e->known[e->knownCount].field = field;
    e->known[e->knownCount].kind  = kind;
    e->knownCount++;
}

bool jitFieldReadMemoOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FIELD_READ_MEMO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool stackLocalCurrent(const Emit *e, unsigned depthIdx) {
    if (depthIdx >= e->depth || e->stackLocal[depthIdx] < 0) return false;
    return e->stackLocalEpoch[depthIdx] == e->localEpoch;
}

void recordFieldRead(Emit *e, int local, uint16_t field, SlotKind kind) {
    if (local < 0 || !jitFieldReadMemoOn()) return;
    if (kind != SLOT_INT && kind != SLOT_FLOAT && kind != SLOT_BOOL) return;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == local && e->known[i].field == field) {
            e->known[i].kind = kind;
            return;
        }
    }
    if (e->knownCount >= 16) return;
    e->known[e->knownCount].local = local;
    e->known[e->knownCount].field = field;
    e->known[e->knownCount].kind  = kind;
    e->knownCount++;
}

unsigned dynHome(const Emit *e, unsigned idx) {
    return e->dynOffset + 16u * idx;
}

bool pushDynamic(Emit *e) {
    if (e->depth >= JIT_MAX_STACK) {
        e->whyNot = "the operand stack is deeper than the model allows";
        return false;
    }
    if (e->inlining || e->mapKernel) {
        e->whyNot = "a dynamic value inside an inlined body";
        return false;
    }
    if (!e->measuring && e->dynOffset == 0) {
        e->whyNot = "a dynamic value the measuring pass did not see";
        return false;
    }
    unsigned d = e->depth;
    e->stackShape[d] = 0;
    e->stackClass[d] = NULL;
    e->stackSeen[d] = NULL_VAL;
    e->stackLocal[d] = -1;
    e->stackLocalEpoch[d] = e->localEpoch;
    e->stackAscii[d] = false;
    e->stackNullLit[d] = false;
    e->stackUnit[d] = false;
    e->stackPinned[d] = false;
    e->stackMixed[d] = false;
    e->stackObjType[d] = 0;
    e->stackElem[d] = NULL_VAL;
    e->stackElemDecl[d] = 0;
    e->stackSunk[d] = 0;
    e->stack[e->depth++] = SLOT_DYNAMIC;
    e->usesDyn = true;
    return true;
}

bool dropTop(Emit *e) {
    if (e->depth == 0) return false;
    if (holdsRegister(e->stack[e->depth - 1])) {
        unsigned r;
        return popValue(e, &r, NULL);
    }
    e->depth--;
    return true;
}

bool pushSelf(Emit *e) {
    if (e->depth >= JIT_MAX_STACK) return false;
    e->stackAscii[e->depth] = false;
    e->stackNullLit[e->depth] = false;
    e->stackUnit[e->depth]  = false;
    e->stackPinned[e->depth] = false;
    e->stackMixed[e->depth] = false;
    e->stackObjType[e->depth] = 0;
    e->stackElem[e->depth] = NULL_VAL;
    e->stackElemDecl[e->depth] = 0;
    e->stack[e->depth++] = SLOT_SELF;
    return true;
}

void clearStackProofs(Emit *e) {
    for (unsigned i = 0; i < JIT_MAX_STACK; i++) {
        e->stackAscii[i]   = false;
        e->stackUnit[i]    = false;
        e->stackNullLit[i] = false;
    }
}

bool anyStackProof(const Emit *e) {
    for (unsigned i = 0; i < e->depth; i++) {
        if (e->stackAscii[i] || e->stackUnit[i] || e->stackNullLit[i]) {
            return true;
        }
    }
    return false;
}

bool popValueRaw(Emit *e, unsigned *reg, SlotKind *kind) {
    if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
    e->depth--;
    e->valueDepth--;
    e->fpLive   &= ~(1u << e->valueDepth);
    e->fpBorrow &= ~(1u << e->valueDepth);
    e->fpSrc    &= ~(1u << e->valueDepth);
    e->kPend    &= ~(1u << e->valueDepth);
    e->kKnown   &= ~(1u << e->valueDepth);
    e->fTwo     &= ~(1u << e->valueDepth);
    e->xBorrow  &= ~(1u << e->valueDepth);
    e->idxKnown &= ~(1u << e->valueDepth);
    if (kind != NULL) *kind = e->stack[e->depth];
    *reg = valueXReg(e, e->valueDepth);
    return true;
}

bool popValue(Emit *e, unsigned *reg, SlotKind *kind) {
    if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
    fpSyncOne(e, e->valueDepth - 1);
    unsigned held = xHeldIn(e, e->valueDepth - 1);
    if (!popValueRaw(e, reg, kind)) return false;
    *reg = held;
    return true;
}

void dropCalleeEntry(Emit *e) {
    if (e->valueDepth > 0) {
        e->fpSrc &= ~(1u << (e->valueDepth - 1));
        e->fTwo  &= ~(1u << (e->valueDepth - 1));
    }
    e->stack[e->depth - 2]      = e->stack[e->depth - 1];
    e->stackShape[e->depth - 2] = 0;
    e->stackClass[e->depth - 2] = NULL;
    e->stackSeen[e->depth - 2]  = NULL_VAL;
    e->stackLocal[e->depth - 2] = -1;
    e->stackAscii[e->depth - 2] = e->stackAscii[e->depth - 1];
    e->stackUnit[e->depth - 2]  = e->stackUnit[e->depth - 1];
    e->stackObjType[e->depth - 2] = e->stackObjType[e->depth - 1];
    e->stackElem[e->depth - 2] = e->stackElem[e->depth - 1];
    e->stackElemDecl[e->depth - 2] = e->stackElemDecl[e->depth - 1];
    if (e->stack[e->depth - 1] == SLOT_DYNAMIC) {
        unsigned from = dynHome(e, e->depth - 1), to = dynHome(e, e->depth - 2);
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, 31, from));
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, 31, from + 8u));
        emit(e, jaiA64StrX(JIT_SCRATCH_C, 31, to));
        emit(e, jaiA64StrX(JIT_SCRATCH_D, 31, to + 8u));
    }
    e->depth--;
}

int64_t stackSignatureAt(const Emit *e, unsigned depth) {
    unsigned mode = jitJoinMode();
    if (mode == 0) {
        int64_t sig = (int64_t)(depth & 0xfu);
        for (unsigned i = 0; i < depth && i < 9; i++) {
            sig |= (int64_t)((uint32_t)e->stack[i] & 3u) << (4 + 2 * i);
        }
        return sig;
    }
    int64_t sig = (int64_t)(depth & 0x1fu);
    if (mode >= 2) {
        unsigned seen = 0;
        for (unsigned i = 0; i < depth; i++) {
            if (holdsRegister(e->stack[i])) seen++;
        }
        sig |= (int64_t)(seen & 0x1fu) << 5;
    }
    uint64_t kinds = 0;
    for (unsigned i = 0; i < depth; i++) {
        uint64_t k = (uint64_t)e->stack[i] & 0x1fu;
        if (i < 10) kinds |= k << (5 * i);
        else kinds ^= (k + 1u) * 0x9E3779B97F4A7C15ull >> (14 + i);
    }
    sig |= (int64_t)((kinds & ((1ull << 50) - 1u)) << 10);
    return sig;
}

int64_t stackSignature(const Emit *e) {
    return stackSignatureAt(e, e->depth);
}

static bool pinsClass(SlotKind k) {
    return k == SLOT_INST || k == SLOT_MAYBE_INST || k == SLOT_CLASS;
}

static unsigned signatureDepth(int64_t sig) {
    return jitJoinMode() == 0 ? (unsigned)sig & 0xfu : (unsigned)sig & 0x1fu;
}

static uint32_t joinShapeOf(const Emit *e, unsigned i) {
    return pinsClass(e->stack[i]) ? e->stackShape[i] : 0;
}

static bool joinCarriesFacts(const Emit *e, unsigned i) {
    return joinShapeOf(e, i) != 0 || e->stackLocal[i] >= 0;
}

void recordJoinFacts(const Emit *e, Fixup *f) {
    f->joinDeep = false;
    for (unsigned k = 0; k < JIT_JOIN_FACTS; k++) {
        f->joinShape[k] = 0;
        f->joinLocal[k] = -1;
    }
    if (f->depth < 0) return;
    unsigned d = signatureDepth(f->depth);
    if (d > e->depth) d = e->depth;
    for (unsigned i = 0; i < d; i++) {
        unsigned k = d - 1u - i;
        if (k >= JIT_JOIN_FACTS) {
            if (joinCarriesFacts(e, i)) f->joinDeep = true;
            continue;
        }
        f->joinShape[k] = joinShapeOf(e, i);
        f->joinLocal[k] = (int16_t)e->stackLocal[i];
    }
}

static void forgetJoinFacts(Emit *e, unsigned i) {
    if (e->stack[i] == SLOT_CLASS) {
        e->whyNot = "a class on the stack that the paths into a join may not share";
        e->failed = true;
        return;
    }
    if (pinsClass(e->stack[i])) {
        e->stackShape[i] = 0;
        e->stackClass[i] = NULL;
        e->stackSeen[i]  = NULL_VAL;
    }
    e->stackLocal[i] = -1;
}

void forgetDisagreeingJoins(Emit *e, uint32_t off) {
    bool facts = false;
    for (unsigned i = 0; i < e->depth && !facts; i++) {
        facts = joinCarriesFacts(e, i);
    }
    if (!facts) return;
    for (unsigned f = 0; f < e->fixupCount; f++) {
        const Fixup *fx = &e->fixups[f];
        if (fx->targetOffset != off || fx->depth < 0) continue;
        unsigned d = signatureDepth(fx->depth);
        if (d > e->depth || stackSignatureAt(e, d) != fx->depth) continue;
        Fixup here = *fx;
        recordJoinFacts(e, &here);
        for (unsigned i = 0; i < d; i++) {
            unsigned k = d - 1u - i;
            bool agree = k < JIT_JOIN_FACTS
                ? here.joinShape[k] == fx->joinShape[k] &&
                  here.joinLocal[k] == fx->joinLocal[k]
                : !here.joinDeep && !fx->joinDeep;
            if (!agree) forgetJoinFacts(e, i);
        }
    }
}

#endif
