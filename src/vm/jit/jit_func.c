// The local-slot model: emitting words, where each local lives, reading and writing
// locals through their X and FP homes, and what is known about each local's kind.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool elemDeclOn(void) {
    return true;
}

const char *slotKindName(SlotKind k) {
    switch (k) {
    case SLOT_INT:        return "int";
    case SLOT_FLOAT:      return "float";
    case SLOT_INST:       return "instance";
    case SLOT_MAYBE_INST: return "instance-or-null";
    case SLOT_MAYBE_OBJ:  return "object-or-null";
    case SLOT_SELF:       return "self";
    case SLOT_OPAQUE:     return "opaque";
    case SLOT_CLOSURE:    return "closure";
    case SLOT_CLASS:      return "class";
    case SLOT_FUNC:       return "function";
    case SLOT_NATIVE:     return "builtin";
    case SLOT_ITER:       return "iterator";
    case SLOT_BOOL:       return "bool";
    case SLOT_NULL:       return "null";
    case SLOT_OBJ:        return "object";
    case SLOT_LIST:       return "list";
    case SLOT_VREF:       return "sunk instance";
    case SLOT_DYNAMIC:    return "dynamic";
    }
    return "an unnamed kind";
}

bool holdsRegister(SlotKind k) {
    return k != SLOT_SELF && k != SLOT_CLASS && k != SLOT_FUNC &&
           k != SLOT_NATIVE && k != SLOT_VREF && k != SLOT_DYNAMIC;
}

void emit(Emit *e, uint32_t word) {
    if (e->count >= JIT_MAX_INSTS) {
        e->whyNot = "the body needs more instructions than the buffer holds";
        e->failed = true;
        return;
    }
    if ((word & 0xfffffc1fu) == 0xd63f0000u ||
        (word & 0xfc000000u) == 0x94000000u) {
        if (e->callExempt) e->callExempt = false;
        else e->mayCollect = true;
    }
    e->code[e->count++] = word;
}

unsigned osrReserved(const Emit *e) {
    unsigned acc = e->accWanted ? 1u : 0u;
    if (!e->hasIter) return 1u + acc;
    if (e->iterKind == 1) return 3u + acc;
    if (e->iterKind == 3 || e->iterKind == 4) return 2u + acc;
    return 5u + acc;
}

unsigned osrAccReg(const Emit *e) {
    return JIT_FIRST_SAVED + osrReserved(e) - 1u;
}

unsigned regBase(const Emit *e) {
    if (e->osr) return osrReserved(e) + e->xLocals;
    return e->spilled ? e->xLocals : e->locals;
}

static unsigned localReg(const Emit *e, unsigned slot) {
    if (e->osr || e->spilled) return e->slotXReg[slot];
    return JIT_FIRST_SAVED + (slot - e->base);
}

unsigned localFrameOff(const Emit *e, unsigned slot) {
    return e->localsFrameOffset + (slot - e->base) * 16u;
}

bool localTagInFrame(const Emit *e, unsigned slot) {
    return e->dynamicLocal[slot];
}

bool localRootedByTag(const Emit *e, unsigned slot) {
    if (e->osr || slot > JIT_MAX_SLOTS || !e->dynamicLocal[slot]) return false;
    if (e->slotXReg[slot] != 0 || e->slotFpReg[slot] != 0) return false;
    return e->localKind[slot] == SLOT_DYNAMIC ||
           (slot < 64u && (e->dynWritten & (1ull << slot)) != 0);
}

void noteSlotCost(Emit *e, unsigned slot, unsigned saveX,
                  unsigned saveFp) {
    if (!e->measuring || (e->inlining && !e->inlHomes)) return;
    if (slot > JIT_MAX_SLOTS) return;
    unsigned w = 1u;
    if (e->loopDepth != NULL && e->curOffset < e->loopDepthCount) {
        unsigned d = e->loopDepth[e->curOffset];
        if (d > 6u) d = 6u;
        w = 1u << (2u * d);
    }
    e->slotSaveX[slot]  += w * saveX;
    e->slotSaveFp[slot] += w * saveFp;
}

void emitTagFor(Emit *e, SlotKind kind, unsigned payloadReg,
                       unsigned tagReg, unsigned spare) {
    if (kind == SLOT_DYNAMIC) {
        e->whyNot = "a dynamic value tagged as if its kind were known";
        e->failed = true;
        return;
    }
    if (kind != SLOT_MAYBE_INST && kind != SLOT_MAYBE_OBJ) {
        unsigned tag = kind == SLOT_INT    ? VAL_INT
                     : kind == SLOT_FLOAT  ? VAL_FLOAT
                     : kind == SLOT_BOOL   ? VAL_BOOL
                     : kind == SLOT_OPAQUE ? VAL_NULL
                     : kind == SLOT_NULL   ? VAL_NULL
                                           : VAL_OBJ;
        emit(e, jaiA64MovzX(tagReg, tag, 0));
        return;
    }
    emit(e, jaiA64SubsXImm(31, payloadReg, 0));
    emit(e, jaiA64MovzX(tagReg, VAL_OBJ, 0));
    emit(e, jaiA64MovzX(spare, VAL_NULL, 0));
    emit(e, jaiA64CselX(tagReg, spare, tagReg, JAI_A64_EQ));
}

unsigned localTagFor(const Emit *e, unsigned slot) {
    SlotKind k = e->localKind[slot];
    return k == SLOT_INT    ? VAL_INT
         : k == SLOT_FLOAT  ? VAL_FLOAT
         : k == SLOT_BOOL   ? VAL_BOOL
         : k == SLOT_OPAQUE ? VAL_NULL
         : k == SLOT_NULL   ? VAL_NULL
                            : VAL_OBJ;
}

static bool jitDynMemo(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DYN_MEMO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void localGuardDynamic(Emit *e, unsigned slot, unsigned scratch,
                              unsigned base, unsigned off) {
    if (slot < 64u && (e->dynGuarded & (1ull << slot)) != 0) return;
    if (e->localKind[slot] == SLOT_DYNAMIC) {
        e->whyNot = "a dynamic local read as if its kind were known";
        e->failed = true;
        return;
    }
    for (unsigned i = 0; i < 32u; i++) {
        if (((e->kPend | e->xBorrow) & (1u << i)) == 0) continue;
        if (valueXReg(e, i) != scratch) continue;
        e->whyNot = "a deferred value is in the register a local's guard needs";
        e->failed = true;
        return;
    }
    settleAll(e);
    emit(e, jaiA64LdrW(scratch, base, off));
    emit(e, jaiA64SubsXImm(31, scratch, localTagFor(e, slot)));
    branchOnDeopt(e, JAI_A64_NE);

    if (e->localKind[slot] == SLOT_LIST) {
        emit(e, jaiA64LdrX(scratch, base, off + 8));
        emit(e, jaiA64LdrW(scratch, scratch, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, scratch, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);
    } else if (e->localKind[slot] == SLOT_INST ||
               e->localKind[slot] == SLOT_MAYBE_INST) {
        emit(e, jaiA64LdrX(scratch, base, off + 8));
        if (e->localKind[slot] == SLOT_MAYBE_INST) {
            emit(e, jaiA64SubsXImm(31, scratch, 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }
        emit(e, jaiA64LdrW(JIT_SCRATCH_D, scratch, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_INSTANCE));
        branchOnDeopt(e, JAI_A64_NE);
        if (e->localShape[slot] != 0) {
            emit(e, jaiA64LdrX(scratch, scratch,
                               (unsigned)offsetof(ObjInstance, klass)));
            emit(e, jaiA64LdrW(scratch, scratch,
                               (unsigned)offsetof(ObjClass, shapeId)));
            emitConst64(e, JIT_SCRATCH_D, (int64_t)e->localShape[slot]);
            emit(e, jaiA64SubsXReg(31, scratch, JIT_SCRATCH_D));
            branchOnDeopt(e, JAI_A64_NE);
        }
    }
    if (slot < 64u && !e->failed && jitDynMemo()) {
        e->dynGuarded |= 1ull << slot;
    }
}

unsigned localIn(Emit *e, unsigned slot, unsigned scratch) {
    if (e->osr) {
        noteSlotCost(e, slot, 1u, 0u);
        if (e->slotXReg[slot] != 0) return e->slotXReg[slot];
        if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64FmovXD(scratch, e->slotFpReg[slot]));
            return scratch;
        }
        if (e->dynamicLocal[slot]) {
            localGuardDynamic(e, slot, scratch, JIT_SLOTS_REG, slot * 16u);
        }
        if (e->localKind[slot] == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(scratch, JIT_SLOTS_REG, slot * 16u + 8u));
        } else {
            emit(e, jaiA64LdrX(scratch, JIT_SLOTS_REG, slot * 16u + 8u));
        }
        return scratch;
    }
    noteSlotCost(e, slot, 1u, 0u);
    if (!e->spilled) return localReg(e, slot);
    if (e->slotXReg[slot] != 0) return e->slotXReg[slot];
    if (e->slotFpReg[slot] != 0) {
        emit(e, jaiA64FmovXD(scratch, e->slotFpReg[slot]));
        return scratch;
    }
    if (e->dynamicLocal[slot]) {
        localGuardDynamic(e, slot, scratch, 31, localFrameOff(e, slot));
    }
    emit(e, jaiA64LdrX(scratch, 31, localFrameOff(e, slot) + 8));
    return scratch;
}

unsigned localDest(const Emit *e, unsigned slot) {
    if (e->osr) {
        return e->slotXReg[slot] != 0 ? e->slotXReg[slot] : JIT_SCRATCH_C;
    }
    if (e->spilled) {
        return e->slotXReg[slot] != 0 ? e->slotXReg[slot] : JIT_SCRATCH_C;
    }
    return localReg(e, slot);
}

static void xHomeWritten(Emit *e, unsigned reg) {
    if (e->xBorrow == 0 || reg == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->xBorrow & (1u << i)) == 0) continue;
        if (e->xBorrowReg[i] != reg) continue;
        e->whyNot = "a local was written under a borrow of its register";
        e->failed = true;
        return;
    }
}

void forgetFieldKinds(Emit *e) { e->knownCount = 0; }

static bool jitLeanReset(void) {
    return true;
}

void jitEmitReset(Emit *e) {
    _Static_assert(offsetof(Emit, code) == 0,
                   "jitEmitReset skips the instruction buffer at offset 0");
    if (!jitLeanReset()) {
        memset(e, 0, sizeof *e);
        return;
    }
    const size_t codeEnd = sizeof e->code;
    const size_t fixStart = offsetof(Emit, fixups);
    const size_t fixEnd = fixStart + sizeof e->fixups;
    memset((char *)e + codeEnd, 0, fixStart - codeEnd);
    memset((char *)e + fixEnd, 0, sizeof *e - fixEnd);
}

static void forgetFieldKindsOfLocal(Emit *e, unsigned slot) {
    unsigned out = 0;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == (int)slot) continue;
        e->known[out++] = e->known[i];
    }
    e->knownCount = out;
}

static void noteSlotWrite(Emit *e, unsigned slot) {
    e->localEpoch++;
    if (slot < 64u) e->dynGuarded &= ~(1ull << slot);
    if (e->knownCount != 0) forgetFieldKindsOfLocal(e, slot);
    if (slot > JIT_MAX_SLOTS) return;
    if (!e->measuring) {
        for (unsigned i = 0; i < e->hoistCount; i++) {
            if (e->hoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->hoist[i].top) continue;
            if (e->curOffset >= e->hoist[i].end) continue;
            e->whyNot = "a hoisted list header's local was written after all";
            e->failed = true;
        }
        for (unsigned i = 0; i < e->pushHoistCount; i++) {
            if (e->pushHoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->pushHoist[i].top) continue;
            if (e->curOffset >= e->pushHoist[i].end) continue;
            e->whyNot = "a pushed list's local was written after all";
            e->failed = true;
        }
        for (unsigned i = 0; i < e->closHoistCount; i++) {
            if (e->closHoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->closHoist[i].top) continue;
            if (e->curOffset >= e->closHoist[i].end) continue;
            e->whyNot = "a hoisted closure's local was written after all";
            e->failed = true;
        }
        return;
    }
    if (e->inlining) return;
    if (e->curOffset < e->slotWriteLo[slot]) e->slotWriteLo[slot] = e->curOffset;
    if (e->curOffset > e->slotWriteHi[slot]) e->slotWriteHi[slot] = e->curOffset;
}

void noteIndexSpan(Emit *e, int slot, bool shaped, int32_t off,
                          uint8_t base) {
    if (!e->measuring || e->inlining) return;
    if (slot < 0 || slot > (int)JIT_MAX_SLOTS) return;
    if (!shaped) return;
    if (!e->spanSeen[slot]) {
        e->spanSeen[slot] = true;
        e->spanBase[slot] = base;
    } else if (e->spanBase[slot] != base) {
        e->spanOk[slot] = false;
        return;
    }
    if (off < e->spanLo[slot]) e->spanLo[slot] = off;
    if (off > e->spanHi[slot]) e->spanHi[slot] = off;
}

void noteSlotIndexed(Emit *e, int slot) {
    if (!e->measuring || e->inlining || slot < 0 || slot > (int)JIT_MAX_SLOTS) {
        return;
    }
    unsigned w = 1u;
    if (e->loopDepth != NULL && e->curOffset < e->loopDepthCount) {
        unsigned d = e->loopDepth[e->curOffset];
        if (d > 6u) d = 6u;
        w = 1u << (2u * d);
    }
    e->slotIndexUse[slot] += w;
    if (e->curOffset < e->slotIndexLo[slot]) e->slotIndexLo[slot] = e->curOffset;
    if (e->curOffset > e->slotIndexHi[slot]) e->slotIndexHi[slot] = e->curOffset;
}

void noteSlotStored(Emit *e, int slot) {
    if (!e->measuring || e->inlining || slot < 0 || slot > (int)JIT_MAX_SLOTS) {
        return;
    }
    if (e->curOffset < e->slotStoreLo[slot]) e->slotStoreLo[slot] = e->curOffset;
    if (e->curOffset > e->slotStoreHi[slot]) e->slotStoreHi[slot] = e->curOffset;
}

void localOut(Emit *e, unsigned slot, unsigned src) {
    noteSlotWrite(e, slot);
    xHomeWritten(e, e->osr ? e->slotXReg[slot]
                           : (e->spilled
                                  ? (e->inlHomeLo != 0 && slot >= e->inlHomeLo
                                         ? e->slotXReg[slot] : 0u)
                                  : localReg(e, slot)));
    if (e->osr) {
        noteSlotCost(e, slot, 2u, 2u);
        if (e->slotFpReg[slot] != 0) fpReleaseHome(e, e->slotFpReg[slot]);
        if (e->slotXReg[slot] != 0) {
            if (src != e->slotXReg[slot]) {
                emit(e, jaiA64MovX(e->slotXReg[slot], src));
            }
            return;
        }
        if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64FmovDX(e->slotFpReg[slot], src));
            return;
        }
        SlotKind k = e->localKind[slot];
        emitTagFor(e, k, src, JIT_SCRATCH_D, JIT_SCRATCH_C);
        emit(e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, slot * 16u));
        emit(e, jaiA64StrX(src, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    noteSlotCost(e, slot, 1u, 0u);
    if (!e->spilled) {
        if (src != localReg(e, slot)) emit(e, jaiA64MovX(localReg(e, slot), src));
        return;
    }
    if (e->slotFpReg[slot] != 0) fpReleaseHome(e, e->slotFpReg[slot]);
    if (e->slotXReg[slot] != 0) {
        if (src != e->slotXReg[slot]) emit(e, jaiA64MovX(e->slotXReg[slot], src));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        emit(e, jaiA64FmovDX(e->slotFpReg[slot], src));
        return;
    }
    if (localTagInFrame(e, slot)) {
        emitTagFor(e, e->localKind[slot], src, JIT_SCRATCH_D, JIT_SCRATCH_C);
        emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
    }
    emit(e, jaiA64StrX(src, 31, localFrameOff(e, slot) + 8));
}

bool localValueHome(const Emit *e, unsigned slot, unsigned *base,
                    unsigned *off) {
    if (slot > JIT_MAX_SLOTS) return false;
    if (e->measuring) {
        *base = 31;
        *off  = 16u;
        return true;
    }
    if (!e->dynamicLocal[slot]) return false;
    if (e->osr) {
        if (e->slotXReg[slot] != 0 || e->slotFpReg[slot] != 0) return false;
        *base = JIT_SLOTS_REG;
        *off  = slot * 16u;
        return true;
    }
    if (!e->spilled) return false;
    if (e->slotXReg[slot] != 0 || e->slotFpReg[slot] != 0) return false;
    *base = 31;
    *off  = localFrameOff(e, slot);
    return true;
}

void localOutValue(Emit *e, unsigned slot, unsigned srcBase, unsigned srcOff) {
    unsigned base, off;
    if (!localValueHome(e, slot, &base, &off)) {
        e->whyNot = "a dynamic value bound to a local with no memory home";
        e->failed = true;
        return;
    }
    noteSlotWrite(e, slot);
    noteSlotCost(e, slot, 2u, 0u);
    if (slot < 64u) e->dynWritten |= 1ull << slot;
    emit(e, jaiA64LdrX(JIT_SCRATCH_C, srcBase, srcOff));
    emit(e, jaiA64LdrX(JIT_SCRATCH_D, srcBase, srcOff + 8u));
    emit(e, jaiA64StrX(JIT_SCRATCH_C, base, off));
    emit(e, jaiA64StrX(JIT_SCRATCH_D, base, off + 8u));
}

void localInFp(Emit *e, unsigned slot, unsigned dst) {
    if (e->osr) {
        noteSlotCost(e, slot, 0u, 1u);
        if (e->slotFpReg[slot] != 0) {
            if (dst != e->slotFpReg[slot]) {
                emit(e, jaiA64FmovDD(dst, e->slotFpReg[slot]));
            }
            return;
        }
        if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64FmovDX(dst, e->slotXReg[slot]));
            return;
        }
        emit(e, jaiA64LdrD(dst, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    noteSlotCost(e, slot, 0u, 1u);
    if (!e->spilled) {
        emit(e, jaiA64FmovDX(dst, localReg(e, slot)));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        if (dst != e->slotFpReg[slot]) {
            emit(e, jaiA64FmovDD(dst, e->slotFpReg[slot]));
        }
        return;
    }
    if (e->slotXReg[slot] != 0) {
        emit(e, jaiA64FmovDX(dst, e->slotXReg[slot]));
        return;
    }
    emit(e, jaiA64LdrD(dst, 31, localFrameOff(e, slot) + 8));
}

void localOutFp(Emit *e, unsigned slot, unsigned src) {
    noteSlotWrite(e, slot);
    if (e->osr) {
        noteSlotCost(e, slot, 2u, 2u);
        if (e->slotFpReg[slot] != 0) {
            fpReleaseHome(e, e->slotFpReg[slot]);
            if (src != e->slotFpReg[slot]) {
                emit(e, jaiA64FmovDD(e->slotFpReg[slot], src));
            }
            return;
        }
        if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64FmovXD(e->slotXReg[slot], src));
            return;
        }
        emit(e, jaiA64MovzX(JIT_SCRATCH_D, VAL_FLOAT, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, slot * 16u));
        emit(e, jaiA64StrD(src, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    if (!e->spilled) {
        emit(e, jaiA64FmovXD(localReg(e, slot), src));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        fpReleaseHome(e, e->slotFpReg[slot]);
        if (src != e->slotFpReg[slot]) {
            emit(e, jaiA64FmovDD(e->slotFpReg[slot], src));
        }
        return;
    }
    if (e->slotXReg[slot] != 0) {
        emit(e, jaiA64FmovXD(e->slotXReg[slot], src));
        return;
    }
    if (localTagInFrame(e, slot)) {
        emit(e, jaiA64MovzX(JIT_SCRATCH_D, VAL_FLOAT, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
    }
    emit(e, jaiA64StrD(src, 31, localFrameOff(e, slot) + 8));
}

bool localInRange(Emit *e, unsigned slot) {
    if (e->osr) {
        if (slot >= e->locals) return false;
        if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
        if (e->measuring && !e->inlining && e->loopDepth != NULL &&
            e->curOffset < e->loopDepthCount && slot <= JIT_MAX_SLOTS) {
            unsigned d = e->loopDepth[e->curOffset];
            if (d > 6u) d = 6u;
            e->slotUse[slot] += 1u << (2u * d);
        }
        return true;
    }
    if (slot < e->base || slot >= e->base + e->locals) return false;
    if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
    return true;
}

uint8_t localStgOf(const Emit *e, unsigned slot) {
    if (slot > JIT_MAX_SLOTS || e->observed == NULL) return LIST_STORE_BOXED;
    if (e->localKind[slot] != SLOT_LIST) return LIST_STORE_BOXED;
    Value v = e->observed[slot];
    if (!IS_LIST(v)) return LIST_STORE_BOXED;
    return AS_LIST(v)->stg;
}

static bool localObserved(Emit *e, unsigned slot) {
    if (e->osr) return slot < e->locals && e->observed != NULL;
    if (slot < e->base || slot > e->arity) return false;
    if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
    return e->observed != NULL;
}

Value seenLocal(Emit *e, unsigned slot) {
    Value v = localObserved(e, slot) ? e->observed[slot] : e->localSeen[slot];
    if (IS_OBJ(v) && AS_OBJ(v) == NULL) return NULL_VAL;
    return v;
}

unsigned closureReg(const Emit *e) {
    return JIT_FIRST_SAVED + regBase(e);
}

static bool jitSpillBorrowOn(void) {
    return true;
}

unsigned localHomeX(const Emit *e, unsigned slot) {
    if (e->osr) return e->slotXReg[slot];
    if (e->spilled) {
        if (!jitSpillBorrowOn() || slot > JIT_MAX_SLOTS ||
            e->dynamicLocal[slot] || e->inlHomeLo == 0 ||
            slot < e->inlHomeLo) {
            return 0u;
        }
        return e->slotXReg[slot];
    }
    return localReg(e, slot);
}

void noteLocalBorrowed(Emit *e, unsigned slot) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_BORROW_CREDIT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    if (cached) noteSlotCost(e, slot, 1u, 0u);
}

void xBorrowLocal(Emit *e, unsigned idx, unsigned reg) {
    e->xBorrow |= 1u << idx;
    e->xBorrowReg[idx] = (uint8_t)reg;
}

void kPendLocal(Emit *e, unsigned idx, int64_t k) {
    e->kPend |= 1u << idx;
    e->kPendVal[idx] = k;
}

#else

#endif
