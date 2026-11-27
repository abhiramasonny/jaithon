// Inline dict leaves a subscript arm places in front of its descriptor call: probes, stores, adds, and the fused augmented add.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool jitLeafInReg(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_LEAF_IN_REG");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool leafRegOk(unsigned r) {
    return r >= JIT_FIRST_SAVED && r < JIT_FIRST_SAVED + JIT_MAX_SAVED;
}

static bool dictLeafValueKind(SlotKind k) {
    return k == SLOT_INT || k == SLOT_FLOAT || k == SLOT_BOOL ||
           k == SLOT_INST || k == SLOT_LIST || k == SLOT_OBJ ||
           k == SLOT_MAYBE_INST || k == SLOT_MAYBE_OBJ;
}

static bool dictLeafKeyKind(SlotKind k) {
    return k == SLOT_OBJ || k == SLOT_INT;
}

bool dictLeafKeyAt(const Emit *e, unsigned idx) {
    SlotKind k = e->stack[idx];
    if (k == SLOT_INT) return true;
    if (k != SLOT_OBJ) return false;
    uint8_t ot = e->stackObjType[idx];
    if (ot != 0 && ot != (uint8_t)(OBJ_STRING + 1)) return false;
    Value v = e->stackSeen[idx];
    if (IS_OBJ(v) && AS_OBJ(v) != NULL && !IS_STRING(v)) return false;
    return true;
}

static void dictLeafKeyGuard(Emit *e, unsigned rKey, SlotKind keyKind,
                             LeafFix *fx) {
    if (keyKind == SLOT_INT) return;
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rKey, (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
    fx->slow[0] = (int)e->count;
    fx->cond[0] = JAI_A64_NE;
    emit(e, jaiA64BCond(JAI_A64_NE, 0));
}

static void dictLeafCall(Emit *e, void *helper, LeafFix *fx) {
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)helper);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
    fx->slow[1] = (int)e->count;
    fx->cond[1] = JAI_A64_NE;
    emit(e, jaiA64BCond(JAI_A64_NE, 0));
    fx->done = (int)e->count;
    emit(e, jaiA64B(0));
    fx->on = true;
}

static bool jitDictAddInline(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_ADD_INLINE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitDictSlotInline(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_SLOT_INLINE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

typedef struct {
    int      at[16];
    unsigned n;
} AddMiss;

static void addMissHere(Emit *e, AddMiss *m) {
    if (e->count > JIT_MAX_INSTS) return;
    for (unsigned i = 0; i < m->n; i++) {
        int at = m->at[i];
        if (at < 0 || at >= (int)e->count) continue;
        int32_t rel = (int32_t)((int)e->count - at);
        uint32_t w = e->code[at];
        if ((w & 0xff000010u) == 0x54000000u) {
            e->code[at] = jaiA64BCond(w & 0xfu, rel);
        } else if ((w & 0x7e000000u) == 0x34000000u) {
            e->code[at] = jaiA64CbzRetarget(w, rel);
        } else {
            e->code[at] = (w & 0xfff8001fu) |
                          (((uint32_t)rel & 0x3fffu) << 5);
        }
    }
}

static void addMissBranch(Emit *e, AddMiss *m, uint32_t word) {
    if (m->n < sizeof m->at / sizeof m->at[0]) {
        m->at[m->n++] = (int)e->count;
    } else {
        e->failed = true;
    }
    emit(e, word);
}

_Static_assert(OBJ_STRING == 0 && offsetof(Obj, type) == 0 &&
                   sizeof(ObjType) == 4,
               "a string key is tested as a zero 32-bit word at offset 0");

static bool dictSlotProbeFits(void) {
    return offsetof(ObjDict, valKind) == offsetof(ObjDict, keyKind) + 1 &&
           (offsetof(ObjDict, keyKind) & 1u) == 0 && sizeof(JaiEntry) == 48;
}

static void emitDictSlotProbe(Emit *e, unsigned rDict, unsigned rKey,
                              bool intKey, AddMiss *m) {
    const unsigned tableAt = (unsigned)offsetof(ObjDict, table);
    emit(e, jaiA64LdrW(11, rDict,
                       tableAt + (unsigned)offsetof(JaiTable, capacity)));
    addMissBranch(e, m, 0x34000000u | 11u);
    if (intKey) {
        emit(e, jaiA64EorXLsr(10, rKey, rKey, 30));
        emitConst64(e, 9, (int64_t)UINT64_C(0xBF58476D1CE4E5B9));
        emit(e, jaiA64MulX(10, 10, 9));
        emit(e, jaiA64EorXLsr(10, 10, 10, 27));
        emitConst64(e, 9, (int64_t)UINT64_C(0x94D049BB133111EB));
        emit(e, jaiA64MulX(10, 10, 9));
        emit(e, jaiA64EorXLsr(10, 10, 10, 31));
    } else {
        emit(e, jaiA64LdrX(10, rKey, (unsigned)offsetof(ObjString, hash)));
    }
    emit(e, jaiA64LdrX(12, rDict,
                       tableAt + (unsigned)offsetof(JaiTable, entries)));
    emit(e, jaiA64SubXImm(11, 11, 1));
    emit(e, jaiA64AndX(9, 10, 11));
    emit(e, jaiA64AddXLsl(9, 9, 9, 1));
    emit(e, jaiA64AddXLsl(12, 12, 9, 4));
    emit(e, jaiA64LdrW(9, 12, (unsigned)offsetof(JaiEntry, order)));
    addMissBranch(e, m, jaiA64Tbnz(9, 31, 0));
    emit(e, jaiA64LdrX(9, 12,
                       (unsigned)(offsetof(JaiEntry, key) +
                                  offsetof(Value, as))));
    emit(e, jaiA64SubsXReg(31, 9, rKey));
    addMissBranch(e, m, jaiA64BCond(JAI_A64_NE, 0));
    emit(e, jaiA64LdrW(9, 12, (unsigned)offsetof(JaiEntry, key)));
    emit(e, jaiA64SubsXImm(31, 9, intKey ? VAL_INT : VAL_OBJ));
    addMissBranch(e, m, jaiA64BCond(JAI_A64_NE, 0));
}

static bool emitDictAddInline(Emit *e, unsigned rDict, unsigned rKey,
                              bool intKey, int64_t step, bool checkDict,
                              uint32_t doneOffset, int64_t doneDepth,
                              AddMiss *m) {
    m->n = 0;
    if (!jitDictAddInline() || step < -4095 || step > 4095) return false;
    const unsigned tableAt = (unsigned)offsetof(ObjDict, table);
    if (!dictSlotProbeFits()) return false;
    if (checkDict) {
        emit(e, jaiA64LdrW(9, rDict, 0));
        emit(e, jaiA64SubsXImm(31, 9, OBJ_DICT));
        addMissBranch(e, m, jaiA64BCond(JAI_A64_NE, 0));
    }
    if (!intKey) {
        emit(e, jaiA64LdrW(9, rKey, 0));
        addMissBranch(e, m, 0x35000000u | 9u);
    }
    emit(e, jaiA64LdrHalf(9, rDict, (unsigned)offsetof(ObjDict, keyKind)));
    addMissBranch(e, m, 0x35000000u | 9u);
    emitDictSlotProbe(e, rDict, rKey, intKey, m);
    const unsigned valAt = (unsigned)offsetof(JaiEntry, value);
    emit(e, jaiA64LdrW(9, 12, valAt));
    emit(e, jaiA64SubsXImm(31, 9, VAL_INT));
    addMissBranch(e, m, jaiA64BCond(JAI_A64_NE, 0));
    emit(e, jaiA64LdrX(10, 12, valAt + (unsigned)offsetof(Value, as)));
    if (step >= 0) {
        emit(e, jaiA64AddsXImm(10, 10, (unsigned)step));
    } else {
        emit(e, jaiA64SubsXImm(10, 10, (unsigned)(-step)));
    }
    addMissBranch(e, m, jaiA64BCond(JAI_A64_VS, 0));
    emit(e, jaiA64StrX(10, 12, valAt + (unsigned)offsetof(Value, as)));
    const unsigned verAt = tableAt + (unsigned)offsetof(JaiTable, version);
    emit(e, jaiA64LdrW(9, rDict, verAt));
    emit(e, jaiA64AddXImm(9, 9, 1));
    emit(e, jaiA64StrW(9, rDict, verAt));
    branchToDepth(e, doneOffset, 14u, doneDepth);
    return true;
}

void emitDictLeafGet(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     int defIdx, SlotKind defKind, bool absentSlow,
                     LeafFix *fx) {
    fx->on = false;
    fx->slow[0] = fx->slow[1] = fx->done = -1;
    if (!jitDictLeaf() || e->inlining) return;
    if (!leafRegOk(rDict) || !leafRegOk(rKey)) return;
    if (e->descOffset + (unsigned)offsetof(JitCallDesc, result) > 4095u) return;
    unsigned rDef = 0;
    if (defIdx >= 0) {
        if (!dictLeafValueKind(defKind)) return;
        rDef = valueXReg(e, (unsigned)defIdx);
        if (!leafRegOk(rDef)) return;
    }
    fpSyncAll(e);
    settleAll(e);

    if (!dictLeafKeyKind(keyKind)) return;
    dictLeafKeyGuard(e, rKey, keyKind, fx);
    AddMiss miss = {.n = 0};
    int hit = -1;
    const unsigned rat =
        e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    if (jitDictSlotInline() && dictSlotProbeFits()) {
        const unsigned valAt = (unsigned)offsetof(JaiEntry, value);
        emitDictSlotProbe(e, rDict, rKey, keyKind == SLOT_INT, &miss);
        emit(e, jaiA64LdrX(9, 12, valAt));
        emit(e, jaiA64LdrX(10, 12, valAt + 8u));
        emit(e, jaiA64StrX(9, 31, rat));
        emit(e, jaiA64StrX(10, 31, rat + 8u));
        hit = (int)e->count;
        emit(e, jaiA64B(0));
    }
    addMissHere(e, &miss);
    emit(e, jaiA64MovX(0, rDict));
    emit(e, jaiA64MovX(1, rKey));
    emit(e, jaiA64AddXImm(2, 31, e->descOffset +
                                     (unsigned)offsetof(JitCallDesc, result)));
    if (absentSlow) {
        emit(e, jaiA64MovzX(3, JIT_DICT_ABSENT_SLOW, 0));
        emit(e, jaiA64MovzX(4, 0, 0));
    } else if (defIdx < 0) {
        emit(e, jaiA64MovzX(3, VAL_NULL, 0));
        emit(e, jaiA64MovzX(4, 0, 0));
    } else {
        emitTagFor(e, defKind, rDef, 3, JIT_SCRATCH_A);
        emit(e, jaiA64MovX(4, rDef));
    }
    dictLeafCall(e, keyKind == SLOT_INT ? (void *)&jitDictGetInt
                                        : (void *)&jitDictGetStr, fx);
    if (hit >= 0 && fx->done > hit && e->count <= JIT_MAX_INSTS) {
        e->code[hit] = jaiA64B((int32_t)(fx->done - hit));
    }
}

void emitDictLeafSet(Emit *e, unsigned rDict, unsigned rKey,
                     SlotKind keyKind, unsigned rVal, SlotKind vk,
                     LeafFix *fx) {
    fx->on = false;
    fx->slow[0] = fx->slow[1] = fx->done = -1;
    if (!jitDictLeaf() || e->inlining) return;
    if (!dictLeafValueKind(vk) || !dictLeafKeyKind(keyKind)) return;
    if (!leafRegOk(rDict) || !leafRegOk(rKey) || !leafRegOk(rVal)) {
        return;
    }
    fpSyncAll(e);
    settleAll(e);

    dictLeafKeyGuard(e, rKey, keyKind, fx);
    AddMiss miss = {.n = 0};
    int hit = -1;
    if (jitDictSlotInline() && dictSlotProbeFits()) {
        const unsigned valAt = (unsigned)offsetof(JaiEntry, value);
        const unsigned verAt = (unsigned)(offsetof(ObjDict, table) +
                                          offsetof(JaiTable, version));
        emit(e, jaiA64LdrHalf(9, rDict, (unsigned)offsetof(ObjDict, keyKind)));
        addMissBranch(e, &miss, 0x35000000u | 9u);
        emitDictSlotProbe(e, rDict, rKey, keyKind == SLOT_INT, &miss);
        emitTagFor(e, vk, rVal, 10, 11);
        emit(e, jaiA64StrW(10, 12, valAt));
        emit(e, jaiA64StrX(rVal, 12, valAt + 8u));
        emit(e, jaiA64LdrW(9, rDict, verAt));
        emit(e, jaiA64AddXImm(9, 9, 1));
        emit(e, jaiA64StrW(9, rDict, verAt));
        hit = (int)e->count;
        emit(e, jaiA64B(0));
    }
    addMissHere(e, &miss);
    emit(e, jaiA64MovX(0, rDict));
    emit(e, jaiA64MovX(1, rKey));
    emitTagFor(e, vk, rVal, 2, JIT_SCRATCH_A);
    emit(e, jaiA64MovX(3, rVal));
    dictLeafCall(e, keyKind == SLOT_INT ? (void *)&jitDictSetInt
                                        : (void *)&jitDictSetStr, fx);
    if (hit >= 0 && fx->done > hit && e->count <= JIT_MAX_INSTS) {
        e->code[hit] = jaiA64B((int32_t)(fx->done - hit));
    }
}

void emitDictLeafHas(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     bool negate, LeafFix *fx) {
    fx->on = false;
    fx->slow[0] = fx->slow[1] = fx->done = -1;
    if (!jitDictLeaf() || e->inlining || !dictLeafKeyKind(keyKind)) return;
    if (!leafRegOk(rDict) || !leafRegOk(rKey)) return;
    if (e->descOffset + (unsigned)offsetof(JitCallDesc, result) > 4095u) return;
    fpSyncAll(e);
    settleAll(e);

    emit(e, jaiA64MovX(0, rDict));
    emit(e, jaiA64MovX(1, rKey));
    emit(e, jaiA64AddXImm(2, 31, e->descOffset +
                                     (unsigned)offsetof(JitCallDesc, result)));
    emit(e, jaiA64MovzX(3, negate ? 1u : 0u, 0));
    dictLeafCall(e, keyKind == SLOT_INT ? (void *)&jitDictHasInt
                                        : (void *)&jitDictHasStr, fx);
}

static bool jitDictAddFuse(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_ADD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool dictAddLoadsAdjacent(const Emit *e, const Chunk *c, int off,
                                 int dictLocal, int keyLocal) {
    enum { RING = 8 };
    int starts[RING];
    int n = 0;
    int at = 0;
    while (at < off) {
        int len = instructionLength(c, at);
        if (len <= 0) return false;
        starts[n % RING] = at;
        n++;
        at += len;
    }
    if (at != off || n < 2) return false;
    int defAt = starts[(n - 1) % RING];
    uint8_t defOp = c->code[defAt];
    if (defOp != OP_INT && defOp != OP_CONST && defOp != OP_GET_LOCAL) {
        return false;
    }
    int slots[4];
    int got = 0;
    int i = n - 2;
    int firstAt = -1;
    while (got < 4) {
        if (i < 0 || n - 1 - i >= RING) return false;
        int ld = starts[i % RING];
        uint8_t op = c->code[ld];
        int s[2];
        int k;
        if (op == OP_GET_LOCAL) {
            s[0] = (int)jaiReadU16(c->code + ld + 1);
            k = 1;
        } else if (op == OP_GET_LOCAL2) {
            s[0] = (int)jaiReadU16(c->code + ld + 1);
            s[1] = (int)jaiReadU16(c->code + ld + 3);
            k = 2;
        } else {
            return false;
        }
        if (got + k > 4) return false;
        for (int j = k - 1; j >= 0; j--) slots[3 - got - (k - 1 - j)] = s[j];
        got += k;
        firstAt = ld;
        i--;
    }
    if (slots[0] != dictLocal || slots[2] != dictLocal ||
        slots[1] != keyLocal || slots[3] != keyLocal) {
        return false;
    }
    for (int j = i + 2; j < n; j++) {
        int st = starts[j % RING];
        if (st <= firstAt) continue;
        if (offsetIsBranchTarget(c, (uint32_t)st) ||
            popSkipTarget(e, (uint32_t)st)) {
            return false;
        }
    }
    return !offsetIsBranchTarget(c, (uint32_t)off) &&
           !popSkipTarget(e, (uint32_t)off);
}

bool emitDictAddFused(Emit *e, const Chunk *chunk, int off, int count,
                      unsigned ridx) {
    const uint8_t *code = chunk->code;
    if (!jitDictAddFuse() || !jitDictLeaf() || e->inlining) return false;
    if (off + 12 > count || code[off + 7] != OP_INT ||
        code[off + 10] != OP_ADD || code[off + 11] != OP_SET_INDEX) {
        return false;
    }
    if (ridx < 2 || e->depth != ridx + 3 || e->valueDepth < 5) return false;
    if (e->stack[ridx - 2] != SLOT_OBJ || e->stack[ridx] != SLOT_OBJ) {
        return false;
    }
    SlotKind keyKind = e->stack[ridx + 1];
    if (!dictLeafKeyAt(e, ridx + 1) || !dictLeafKeyAt(e, ridx - 1) ||
        e->stack[ridx - 1] != keyKind) {
        return false;
    }
    if (e->stack[ridx + 2] != SLOT_INT) return false;
    if (e->stackLocal[ridx - 2] < 0 ||
        e->stackLocal[ridx - 2] != e->stackLocal[ridx] ||
        e->stackLocal[ridx - 1] < 0 ||
        e->stackLocal[ridx - 1] != e->stackLocal[ridx + 1]) {
        return false;
    }
    if (!dictAddLoadsAdjacent(e, chunk, off, e->stackLocal[ridx - 2],
                              e->stackLocal[ridx - 1])) {
        return false;
    }
    unsigned vd = e->valueDepth;
    unsigned rDict = valueXReg(e, vd - 3);
    unsigned rKey = valueXReg(e, vd - 2);
    unsigned rDef = valueXReg(e, vd - 1);
    if (!leafRegOk(rDict) || !leafRegOk(rKey) || !leafRegOk(rDef)) {
        return false;
    }
    fpSyncAll(e);
    settleAll(e);
    AddMiss miss = {.n = 0};
    if (keyKind == SLOT_OBJ || keyKind == SLOT_INT) {
        (void)emitDictAddInline(e, rDict, rKey, keyKind == SLOT_INT,
                                (int64_t)jaiReadI16(code + off + 8), false,
                                (uint32_t)(off + 12),
                                stackSignatureAt(e, e->depth - 5), &miss);
    }
    addMissHere(e, &miss);
    emit(e, jaiA64MovX(0, rDict));
    emit(e, jaiA64MovX(1, rKey));
    emit(e, jaiA64MovX(2, rDef));
    emitConst64(e, 3, (int64_t)jaiReadI16(code + off + 8));
    emit(e, jaiA64MovzX(4, 0, 0));
    emitConst64(e, JIT_SCRATCH_A,
                keyKind == SLOT_INT ? (int64_t)(uintptr_t)&jitDictAddInt
                                    : (int64_t)(uintptr_t)&jitDictAddStr);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
    branchToDepth(e, (uint32_t)(off + 12), JAI_A64_EQ,
                  stackSignatureAt(e, e->depth - 5));
    e->wroteHeap = true;
    return true;
}

bool emitDictAugAddFused(Emit *e, const uint8_t *code, int off, int count) {
    if (!jitDictAddFuse() || !jitDictLeaf() || e->inlining) return false;
    if (off + 7 > count || code[off + 1] != OP_GET_INDEX ||
        code[off + 2] != OP_INT || code[off + 5] != OP_ADD ||
        code[off + 6] != OP_SET_INDEX) {
        return false;
    }
    if (e->depth < 2 || e->valueDepth < 2) return false;
    SlotKind keyKind = e->stack[e->depth - 1];
    if (e->stack[e->depth - 2] != SLOT_OBJ || !dictLeafKeyAt(e, e->depth - 1) ||
        !JIT_SEEN_OR_PREDICTED_DICT(e, e->depth - 2)) {
        return false;
    }
    unsigned rDict = valueXReg(e, e->valueDepth - 2);
    unsigned rKey = valueXReg(e, e->valueDepth - 1);
    if (!leafRegOk(rDict) || !leafRegOk(rKey)) return false;
    fpSyncAll(e);
    settleAll(e);
    AddMiss miss = {.n = 0};
    if (keyKind == SLOT_OBJ || keyKind == SLOT_INT) {
        (void)emitDictAddInline(e, rDict, rKey, keyKind == SLOT_INT,
                                (int64_t)jaiReadI16(code + off + 3), true,
                                (uint32_t)(off + 7),
                                stackSignatureAt(e, e->depth - 2), &miss);
    }
    addMissHere(e, &miss);
    emit(e, jaiA64MovX(0, rDict));
    emit(e, jaiA64MovX(1, rKey));
    emit(e, jaiA64MovzX(2, 0, 0));
    emitConst64(e, 3, (int64_t)jaiReadI16(code + off + 3));
    emit(e, jaiA64MovzX(4, 1, 0));
    emitConst64(e, JIT_SCRATCH_A,
                keyKind == SLOT_INT ? (int64_t)(uintptr_t)&jitDictAddInt
                                    : (int64_t)(uintptr_t)&jitDictAddStr);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
    branchToDepth(e, (uint32_t)(off + 7), JAI_A64_EQ,
                  stackSignatureAt(e, e->depth - 2));
    e->wroteHeap = true;
    return true;
}

void leafSlowHere(Emit *e, LeafFix *fx) {
    if (!fx->on || e->count > JIT_MAX_INSTS) return;
    for (unsigned i = 0; i < 2; i++) {
        int at = fx->slow[i];
        if (at < 0 || at >= (int)e->count) continue;
        e->code[at] = jaiA64BCond(fx->cond[i], (int32_t)((int)e->count - at));
    }
}

void leafDoneHere(Emit *e, LeafFix *fx) {
    if (!fx->on || e->count > JIT_MAX_INSTS) return;
    int at = fx->done;
    if (at < 0 || at >= (int)e->count) return;
    e->code[at] = jaiA64B((int32_t)((int)e->count - at));
}

#endif /* __aarch64__ || __arm64__ */
