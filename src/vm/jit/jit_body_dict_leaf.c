/* jit_body_dict_leaf.c -- the inline dict leaves a subscript arm places in front
 * of its descriptor call: probes, stores, adds and the fused augmented add. */

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* ------------------------------------------------------------------ */
/* The string-keyed dict leaf                                           */
/* ------------------------------------------------------------------ */

/* A string-keyed probe placed in FRONT of a dict arm's descriptor call, which
 * stays where it was as the slow path:
 *
 *        key not a string ----------------------------\
 *        x0..x4 <- dict, key, ...;  blr leaf            |
 *        leaf said "can't" -------------------------\   |
 *        b done                                      |   |
 *   slow: <the descriptor call, unchanged>  <-------/---/
 *   done: <whatever followed the call>
 *
 * Both paths meet with a read's answer in the descriptor's result slot, where
 * the code after the call already looks, and a store done; so nothing after
 * the call changes and a deopt that reads the result from the descriptor
 * still finds it there.
 *
 * The leaf clobbers x0..x17 and the slow path after it still reads the
 * operands, so every operand must be in a callee-saved register. A site that
 * calls is planned that way already (noteScratchClobber); an operand anywhere
 * else -- an inlined body's own bank -- emits no leaf at all, which leaves the
 * site exactly as it was. */
/* JAITHON_JIT_LEAF_IN_REG=0 hands a string leaf's answer back through the
 * descriptor's result slot, as the descriptor call does, instead of moving it
 * into the result's register and joining after the load. A one-binary A/B. */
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

/* dictLeafKeyKind for stack entry `idx`, minus the object keys the compiler
 * can already see are not strings: a tuple built in the body, or a local whose
 * value was one when this compiled. The leaves would only guard or call and
 * come back unanswered, every time -- a dict keyed by `(x, y)` paid ~25
 * instructions an access for nothing. A prediction, so a key that turns out
 * to be a string is merely not answered by a leaf. */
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

/* The key must really be a string; anything else takes the slow path, which
 * is not a deopt, so a dict keyed by tuples at this site costs one compare.
 * An int key needs no guard: its kind is the register's. */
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

/* JAITHON_JIT_DICT_ADD_INLINE=0 leaves the counting arms below with their
 * leaf call alone, for a one-binary A/B of emitDictAddInline. */
static bool jitDictAddInline(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_ADD_INLINE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* JAITHON_JIT_DICT_SLOT_INLINE=0 leaves the string-keyed get and store leaves
 * with their call alone, for a one-binary A/B of the inline slot hit in front
 * of them (emitDictLeafGet, emitDictLeafSet). */
static bool jitDictSlotInline(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_SLOT_INLINE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* The branches emitDictAddInline sends to the leaf call, patched once the call
 * is placed. Each keeps the word it was emitted as, so the patch re-encodes
 * the same test with the real displacement. */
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
        if ((w & 0xff000010u) == 0x54000000u) {          /* b.cond */
            e->code[at] = jaiA64BCond(w & 0xfu, rel);
        } else if ((w & 0x7e000000u) == 0x34000000u) {   /* cbz / cbnz */
            e->code[at] = jaiA64CbzRetarget(w, rel);
        } else {                                         /* tbz / tbnz */
            e->code[at] = (w & 0xfff8001fu) |
                          (((uint32_t)rel & 0x3fffu) << 5);
        }
    }
}

static void addMissBranch(Emit *e, AddMiss *m, uint32_t word) {
    if (m->n < sizeof m->at / sizeof m->at[0]) {
        m->at[m->n++] = (int)e->count;
    } else {
        /* A branch nobody would patch is a branch to itself: refuse the
         * body rather than emit one. */
        e->failed = true;
    }
    emit(e, word);
}

/* The layout emitDictSlotProbe and its users assume, checked where they are
 * emitted rather than trusted: a 48-byte entry, and keyKind and valKind as
 * one aligned halfword. */
/* The inline string-key test is `ldr w; cbnz` on the object's first word:
 * the type, which is a string's exactly when it is zero. */
_Static_assert(OBJ_STRING == 0 && offsetof(Obj, type) == 0 &&
                   sizeof(ObjType) == 4,
               "a string key is tested as a zero 32-bit word at offset 0");

static bool dictSlotProbeFits(void) {
    return offsetof(ObjDict, valKind) == offsetof(ObjDict, keyKind) + 1 &&
           (offsetof(ObjDict, keyKind) & 1u) == 0 && sizeof(JaiEntry) == 48;
}

/* The first slot a key's hash names, when it is live and holds that very
 * key: its address in x12, and every other case -- an empty table, a
 * collision, a tombstone, an absent key -- one of the branches in `m`. The
 * dict must already be known to be a dict, and the key a string (its object
 * in `rKey`) or, with `intKey`, an int (its value in `rKey`).
 *
 * A string's hash is the one it carries; one never computed still holds zero
 * there, which names slot 0, and the identity test is what makes any slot's
 * answer right, so that is only a miss. An int's is jaiHashU64Inline of it,
 * computed here as jaiTableFindIntQuick computes it. The test is the stored
 * key's tag and payload: the same string object, or an int of the same
 * value -- an equal float stored there is the leaf's to judge. Writes
 * x9..x12. */
static void emitDictSlotProbe(Emit *e, unsigned rDict, unsigned rKey,
                              bool intKey, AddMiss *m) {
    const unsigned tableAt = (unsigned)offsetof(ObjDict, table);
    emit(e, jaiA64LdrW(11, rDict,
                       tableAt + (unsigned)offsetof(JaiTable, capacity)));
    addMissBranch(e, m, 0x34000000u | 11u);                      /* cbz w11 */
    /* The slot: entries + (hash & (capacity - 1)) * 48. */
    if (intKey) {
        /* splitmix64's finaliser, jaiHashU64Inline. */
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
    /* Live, and holding this very string. */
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

/* The update half of jitDictAddStr, inline: the key's own slot -- the first
 * one its hash names -- holding that very string and an int, which gets the
 * step added in place. That is every iteration of a counting loop but a
 * key's first, and here it costs no call, no argument moves and none of the
 * leaf's re-checks of what the guards in front of it already proved. Every
 * other case -- a key that is not a string, a typed dict, an empty table, a
 * collision, a tombstone, an absent key, a value that is not an int, an add
 * that overflows -- branches to the leaf call, which settles it as before:
 * the inline path only ever answers what the leaf would have answered the
 * same way. Lands on `done` (branchToDepth, always) when it answers.
 *
 * Only x9..x12 are written, scratch the call that follows clobbers anyway.
 * False, having emitted nothing, for a step no add/sub immediate holds. */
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
    /* A string key (OBJ_STRING is 0) -- an int key's kind is its
     * register's -- and an untyped dict. */
    if (!intKey) {
        emit(e, jaiA64LdrW(9, rKey, 0));
        addMissBranch(e, m, 0x35000000u | 9u);                   /* cbnz w9 */
    }
    emit(e, jaiA64LdrHalf(9, rDict, (unsigned)offsetof(ObjDict, keyKind)));
    addMissBranch(e, m, 0x35000000u | 9u);                       /* cbnz w9 */
    emitDictSlotProbe(e, rDict, rKey, intKey, m);
    /* An int value, and a sum that does not overflow. */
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
    /* insertAt's update half bumps the version; so does the leaf. */
    const unsigned verAt = tableAt + (unsigned)offsetof(JaiTable, version);
    emit(e, jaiA64LdrW(9, rDict, verAt));
    emit(e, jaiA64AddXImm(9, 9, 1));
    emit(e, jaiA64StrW(9, rDict, verAt));
    branchToDepth(e, doneOffset, 14u /* always */, doneDepth);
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
    /* A present string key in its first slot: the entry's value copied
     * whole into the result, as the leaf writes it, with no call. Anything
     * else is the leaf call below, unchanged -- including an absent key,
     * whose default or KeyError is the leaf's to give. */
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
    /* The hit joins the leaf's answered path at its branch over the
     * descriptor call. */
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
    /* The update of a present string key in its first slot of an untyped
     * dict -- jitDictSetStr's call-free half -- inline: the tag and payload
     * stored and the version bumped. Anything else is the leaf call. */
    AddMiss miss = {.n = 0};
    int hit = -1;
    if (jitDictSlotInline() && dictSlotProbeFits()) {
        const unsigned valAt = (unsigned)offsetof(JaiEntry, value);
        const unsigned verAt = (unsigned)(offsetof(ObjDict, table) +
                                          offsetof(JaiTable, version));
        emit(e, jaiA64LdrHalf(9, rDict, (unsigned)offsetof(ObjDict, keyKind)));
        addMissBranch(e, &miss, 0x35000000u | 9u);               /* cbnz w9 */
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

/* `k in d`: the leaf checks the container and the key itself (see
 * jitDictHasStr), so nothing is guarded here and a miss on either is the
 * descriptor call, not a deopt. */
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

/* JAITHON_JIT_DICT_ADD=0 turns the fused counting arm below off, for a
 * one-binary A/B. */
static bool jitDictAddFuse(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_ADD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Proves from the BYTECODE that the four entries under the get's default are
 * the same two locals loaded twice, back to back: the instructions that end
 * at `off` are exactly `<loads of a, b, a, b> <default>`, where the loads are
 * OP_GET_LOCAL/OP_GET_LOCAL2 and the default is a literal or a local read --
 * nothing that can write a local -- and nothing but fall-through reaches any
 * of them past the first. stackLocal alone is not this proof: it says where
 * an entry was read from, not that the local still holds it, and an
 * if-expression between the two loads can write `k` or `d` and join back
 * with the stack settled. */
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
    /* The default: one instruction that pushes without writing. */
    int defAt = starts[(n - 1) % RING];
    uint8_t defOp = c->code[defAt];
    if (defOp != OP_INT && defOp != OP_CONST && defOp != OP_GET_LOCAL) {
        return false;
    }
    /* Then, walking back, loads until exactly four slots are named. */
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
        /* Filled from the back: the last slot named is the fourth entry. */
        for (int j = k - 1; j >= 0; j--) slots[3 - got - (k - 1 - j)] = s[j];
        got += k;
        firstAt = ld;
        i--;
    }
    if (slots[0] != dictLocal || slots[2] != dictLocal ||
        slots[1] != keyLocal || slots[3] != keyLocal) {
        return false;
    }
    /* Straight-line from the first load to the INVOKE. */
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

/* `d[k] = d.get(k, n) + c`, at the OP_INVOKE of the `get`: the bytecode is
 *
 *     GET d, GET k, GET d, GET k, <n>, INVOKE get 2, INT c, ADD, SET_INDEX
 *
 * and when the two loads of `d` and of `k` are of the same locals, back to
 * back (dictAddLoadsAdjacent), the whole statement is jitDictAddStr. Emitted
 * in FRONT of the get's own code: on success it branches past the SET_INDEX,
 * to where the statement ends with the five entries consumed; on anything
 * else it falls into the unfused sequence, which the walk goes on to emit
 * exactly as before -- so a refusal costs one call, never an answer. The
 * caller has guarded the receiver as a dict. True when the fused call was
 * emitted. */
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
    /* The same dict and the same key, read from the same locals, and (see
     * dictAddLoadsAdjacent) nothing between the two loads can have written
     * either. */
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
    /* Done: past the SET_INDEX, where the statement leaves the stack five
     * entries shallower than it is here. */
    branchToDepth(e, (uint32_t)(off + 12), JAI_A64_EQ,
                  stackSignatureAt(e, e->depth - 5));
    e->wroteHeap = true;
    return true;
}

/* `d[k] += c`, at its OP_DUP2: the bytecode is
 *
 *     <d>, <k>, DUP2, GET_INDEX, INT c, ADD, SET_INDEX
 *
 * and when `d` was a dict and `k` an object when this compiled, the whole
 * statement is jitDictAddStr with no default -- an absent key is the read's
 * KeyError, so the leaf hands it back. The leaf checks both kinds itself, as
 * nothing here has guarded `d`. Same layout as emitDictAddFused: in front of
 * the unfused code, branching past the SET_INDEX on success. */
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
    /* Done: past the SET_INDEX, which leaves the container and the key
     * consumed. */
    branchToDepth(e, (uint32_t)(off + 7), JAI_A64_EQ,
                  stackSignatureAt(e, e->depth - 2));
    e->wroteHeap = true;
    return true;
}

/* Where the descriptor call begins: both "can't" branches land here. */
void leafSlowHere(Emit *e, LeafFix *fx) {
    if (!fx->on || e->count > JIT_MAX_INSTS) return;
    for (unsigned i = 0; i < 2; i++) {
        int at = fx->slow[i];
        if (at < 0 || at >= (int)e->count) continue;
        e->code[at] = jaiA64BCond(fx->cond[i], (int32_t)((int)e->count - at));
    }
}

/* Just past the descriptor call: the leaf's answered path rejoins here. */
void leafDoneHere(Emit *e, LeafFix *fx) {
    if (!fx->on || e->count > JIT_MAX_INSTS) return;
    int at = fx->done;
    if (at < 0 || at >= (int)e->count) return;
    e->code[at] = jaiA64B((int32_t)((int)e->count - at));
}

#endif /* __aarch64__ || __arm64__ */
