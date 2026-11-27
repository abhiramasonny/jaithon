/* jit_body_iter_pair.c -- the arms of the opcode walk that step a `for (a, b)`
 * loop: over a list of pairs, and over enumerate. */

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* `for (i, x) in xs.enumerate()` over the ITER_LIST_ENUM snapshot OP_INVOKE
 * built: the index is the first component, read off the iterator, and the
 * element the second, guarded exactly as OP_FOR_ITER_BIND's list arms guard
 * theirs -- tag, then object type, then class where one is pinned -- with
 * every guard BEFORE anything is written, so a deopt resumes at this very
 * instruction. As the head of the OSR loop (iterKind 5) the list, index and
 * limit ride in the reserved registers a list head uses; nested in a compiled
 * function the index lives in the ObjIter, as it does for every other
 * iterator the body built itself. No version guard either way: the snapshot
 * is the iterator's own and nothing else can reach it. */
static bool emitForIterPairEnum(Emit *e, unsigned pslotA, unsigned pslotB,
                                int16_t pjump, int off, bool head) {
    Value sample = head ? e->elemSample : e->stackSeen[e->depth - 1];
    SlotKind ek;
    unsigned etag;
    uint32_t esh = 0;
    ObjClass *ecl = NULL;
    if (IS_INT(sample))        { ek = SLOT_INT;   etag = VAL_INT; }
    else if (IS_FLOAT(sample)) { ek = SLOT_FLOAT; etag = VAL_FLOAT; }
    else if (IS_BOOL(sample))  { ek = SLOT_BOOL;  etag = VAL_BOOL; }
    else if (IS_LIST(sample))  { ek = SLOT_LIST;  etag = VAL_OBJ; }
    else if (rawObjValue(sample)) { ek = SLOT_OBJ; etag = VAL_OBJ; }
    else if (IS_INSTANCE(sample) && AS_INSTANCE(sample)->klass != NULL) {
        ek = SLOT_INST; etag = VAL_OBJ;
        ecl = AS_INSTANCE(sample)->klass;
        esh = ecl->shapeId;
    } else {
        e->whyNot = "enumerating an element of a kind with no slot";
        return false;
    }
    /* Several classes in the list: the element is an instance of no class
     * in particular. Only the head may widen -- see the list head arm. */
    if (ek == SLOT_INST && head && e->elemMixed) {
        esh = 0;
        ecl = NULL;
        e->localTyped[pslotB] = false;
    }
    if (!adoptLocalKindSeen(e, pslotA, SLOT_INT, 0, NULL, INT_VAL(0)) ||
        !adoptLocalKindSeen(e, pslotB, ek, esh, ecl, sample)) {
        return subWhy(e, "an enumerate loop's variables (locals %u and %u) "
                         "have kinds %s and %s", pslotA, pslotB,
                      slotKindName(e->localKind[pslotA]),
                      slotKindName(e->localKind[pslotB]));
    }
    uint32_t exit = (uint32_t)((int32_t)(off + 7) + pjump);

    if (head) {
        e->iterSlot = pslotB;
        e->iterExit = exit;
        emit(e, jaiA64SubsXReg(31, JIT_IDX_REG, JIT_LIM_REG));
        branchTo(e, exit, true, JAI_A64_GE);
        /* Boxed by construction (jaiIterNewListEnum), and jaiJitEnterOsr
         * refused anything else at entry, so the stride is 16. */
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_START_REG,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C, JIT_IDX_REG, 4));
    } else {
        unsigned rIter = pushReg(e) - 1;
        int exitDepth = (int)stackSignatureAt(e, e->depth - 1);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                           (unsigned)offsetof(ObjIter, kind)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_LIST_ENUM));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, source) + 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, limit)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        /* The exhausted arm drops the iterator, so the target is reached
         * one entry shallower than this branch leaves from. */
        branchToDepth(e, exit, JAI_A64_GE, exitDepth);
        emitListBoxedGuard(e, JIT_SCRATCH_B, JIT_SCRATCH_A);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_B, JIT_SCRATCH_C, 4));
        /* From here both forms hold the element's address in JIT_SCRATCH_C;
         * the nested one keeps the index in the iterator and re-reads it
         * once the guards are past. */
    }

    emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, etag));
    branchOnDeopt(e, JAI_A64_NE);
    if (ek == SLOT_INST) {
        /* VAL_OBJ is every heap object, so the type is checked before
         * `klass` is read; the class only when one was pinned. */
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
        branchOnDeopt(e, JAI_A64_NE);
        if (esh != 0) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjInstance, klass)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjClass, shapeId)));
            emitConst64(e, JIT_SCRATCH_A, (int64_t)esh);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_A));
            branchOnDeopt(e, JAI_A64_NE);
        }
    } else if (ek == SLOT_LIST) {
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);
    }

    /* Past the last guard: from here nothing may fail. localOut spends
     * JIT_SCRATCH_C and JIT_SCRATCH_D on a frame-resident slot's tag, so the
     * element is loaded and bound first, off the address in C, and the index
     * comes from a register localOut cannot touch: the reserved one at the
     * head, and a fresh read of the iterator otherwise -- the advance below
     * is the only heap write, and it goes before either bind. A bool is one
     * byte (see OP_GET_INDEX); the rest of its payload word is stale. */
    if (!head) {
        unsigned rIter = pushReg(e) - 1;
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64AddXImm(JIT_SCRATCH_D, JIT_SCRATCH_B, 1));
        emit(e, jaiA64StrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, index)));
    }
    if (ek == SLOT_BOOL) {
        emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_C, 8));
    } else {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_C, 8));
    }
    localOut(e, pslotB, JIT_SCRATCH_A);
    if (head) {
        localOut(e, pslotA, JIT_IDX_REG);
        emit(e, jaiA64AddXImm(JIT_IDX_REG, JIT_IDX_REG, 1));
    } else {
        localOut(e, pslotA, JIT_SCRATCH_B);
        e->wroteHeap = true;
    }
    return true;
}

bool emitForIterPair(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        /* `for (a, b) in xs` over a list of 2-tuples, stepped inline.
         *
         * Deliberately not a call-out to a helper that steps the iterator.
         * OP_FOR_ITER_BIND's list arm used to be one, and it is inline for
         * the same reason this is: such a helper advances the iterator
         * before returning, so a component-kind guard after it would deopt
         * to an instruction that has already happened -- and under
         * JAITHON_JIT_DEOPT_STRESS every guard is turned into an
         * unconditional branch, which would then skip an element on every
         * pass. Every guard here is placed BEFORE anything is written, so
         * resuming at this very instruction is exact whether the guard
         * failed for a real reason or because the stress flag forced it.
         *
         * The reachable iterator is always a list one -- shape != 0 comes
         * only from OP_GET_ITER's jitMakeIter, over a SLOT_LIST -- but the
         * kind is guarded anyway rather than assumed, because that fact
         * lives two arms away. */
        /* As the head of an OSR loop the iterator is not on the modelled
         * operand stack at all -- it arrives in a reserved register and
         * stays on the interpreter's stack, which is what lets an exit
         * leave without unwinding anything. Only a PAIR head gets here --
         * iterKind 3 (a dict-items view), 4 (a list of 2-tuples) or 5 (an
         * enumerate snapshot); a range or a plain list head is an
         * OP_FOR_ITER_BIND. */
        bool pairHead = e->osr && e->hasIter &&
                        (e->iterKind == 3 || e->iterKind == 4) &&
                        (uint32_t)off == e->osrTop;
        /* iterKind 5 is the enumerate head, and it is kept apart from 3 and 4
         * rather than added to them: those two read the index out of the
         * ObjIter every iteration, while this one is a list head whose list,
         * index and limit ride in the reserved registers the prologue filled.
         * Everything below the arm belongs to the other two. */
        bool enumHead = e->osr && e->hasIter && e->iterKind == 5 &&
                        (uint32_t)off == e->osrTop;
        if (!pairHead && !enumHead &&
            (e->depth == 0 || e->stack[e->depth - 1] != SLOT_ITER)) {
            return false;
        }
        if (!pairHead && !enumHead && e->stackShape[e->depth - 1] == 0) {
            /* A range head yields ints, which never destructure. */
            e->whyNot = "destructuring what a range yields";
            return false;
        }
        int16_t  pjump = jaiReadI16(code + off + 1);
        unsigned pslotA = jaiReadU16(code + off + 3);
        unsigned pslotB = jaiReadU16(code + off + 5);
        if (!localInRange(e, pslotA) || !localInRange(e, pslotB)) {
            return false;
        }
        if (pslotA == pslotB) {
            /* `for (x, x) in …`: legal, and the second write wins. Not
             * worth a special case; the interpreter keeps it. */
            e->whyNot = "a pair loop binding one slot twice";
            return false;
        }
        /* Away from a head, SLOT_ITER shape 5 is the enumerate snapshot
         * OP_INVOKE's arm pushed. That numbering is the function tier's own
         * and has nothing to do with iterKind: shape 4 there is the dict view,
         * whose head is iterKind 3. */
        if (enumHead || (!pairHead && e->stackShape[e->depth - 1] == 5)) {
            if (!emitForIterPairEnum(e, pslotA, pslotB, pjump, off,
                                     enumHead)) {
                return false;
            }
            off += 7;
            break;
        }

        /* Component kinds come from the pair the source was holding when
         * the iterator was built (OP_GET_ITER / OP_GET_ITER_ITEMS carries
         * it forward), and the guards below are what make that a
         * specialisation rather than an assumption. */
        /* At a head the container is settled by the iterKind the driver chose
         * and there is no operand-stack entry to ask; away from a head it is
         * settled by the shape OP_GET_ITER left. Kept as two questions rather
         * than one OR, because a head's iterKind 4 is a LIST and would
         * otherwise be read as the shape-4 dict it happens to share a digit
         * with. */
        bool pairIsDict = pairHead ? e->iterKind == 3
                                   : e->stackShape[e->depth - 1] == 4;
        Value psample = pairHead ? e->elemSample : e->stackSeen[e->depth - 1];
        SlotKind pk[2];
        unsigned ptag[2];
        Value pseen[2];
        ObjClass *pcls[2] = {NULL, NULL};
        uint32_t pshape[2] = {0, 0};
        if (pairIsDict) {
            /* Shape 4 carries the dict itself, so the sample is its first
             * live entry -- the one the loop is about to yield. */
            if (!IS_DICT(psample) ||
                !firstLiveEntry(&AS_DICT(psample)->table,
                                &pseen[0], &pseen[1])) {
                e->whyNot = "iterating a dict with nothing to look at";
                if (jitIterSoft() && !e->osr && !e->inlining) {
                    e->iterUnarmed = true;
                }
                return false;
            }
        } else {
            if (!IS_TUPLE(psample) || AS_TUPLE(psample)->count != 2) {
                e->whyNot = "pair element is not a 2-tuple";
                return false;
            }
            pseen[0] = AS_TUPLE(psample)->items[0];
            pseen[1] = AS_TUPLE(psample)->items[1];
        }
        for (unsigned i = 0; i < 2; i++) {
            Value v = pseen[i];
            if (IS_INT(v))        { pk[i] = SLOT_INT;   ptag[i] = VAL_INT; }
            else if (IS_FLOAT(v)) { pk[i] = SLOT_FLOAT; ptag[i] = VAL_FLOAT; }
            else if (IS_BOOL(v))  { pk[i] = SLOT_BOOL;  ptag[i] = VAL_BOOL; }
            else if (pairIsDict && jitPairInstance() && IS_INSTANCE(v) &&
                     AS_INSTANCE(v)->klass != NULL) {
                /* An instance, by class: `for (name, node) in d.items()`
                 * then reads `node`'s fields, and a loop variable a frame
                 * already holds as that class -- which is what an OSR head
                 * finds -- no longer clashes with a bare SLOT_OBJ. The tag
                 * says only "a heap object", so the dict step below also
                 * proves OBJ_INSTANCE and the shape before binding. */
                pk[i] = SLOT_INST; ptag[i] = VAL_OBJ;
                pcls[i] = AS_INSTANCE(v)->klass;
                pshape[i] = pcls[i]->shapeId;
            }
            else if (IS_OBJ(v) && AS_OBJ(v) != NULL) {
                /* Held raw, like any other SLOT_OBJ: the tag guard is the
                 * whole of what this promises, and an arm that wants to
                 * know WHICH object type checks that itself. */
                pk[i] = SLOT_OBJ; ptag[i] = VAL_OBJ;
            } else {
                e->whyNot = "pair component kind unknown";
                return false;
            }
        }
        if (!adoptLocalKindSeen(e, pslotA, pk[0], pshape[0], pcls[0],
                                pseen[0]) ||
            !adoptLocalKindSeen(e, pslotB, pk[1], pshape[1], pcls[1],
                                pseen[1])) {
            return subWhy(e, "a pair's loop variables (locals %u and %u) "
                             "have kinds %s and %s", pslotA, pslotB,
                          slotKindName(e->localKind[pslotA]),
                          slotKindName(e->localKind[pslotB]));
        }

        unsigned rIter = pairHead ? JIT_PAIR_ITER_REG : pushReg(e) - 1;
        uint32_t pairExit = (uint32_t)((int32_t)(off + 7) + pjump);
        /* A head's exit leaves the model at the depth it is already at --
         * the iterator it drops was never in the model. Registering it as
         * iterExit is what makes the exit stub tell the interpreter to pop
         * the exhausted iterator off its own stack. */
        int pairExitDepth = pairHead
                                ? (int)stackSignature(e)
                                : (int)stackSignatureAt(e, e->depth - 1);
        if (pairHead) e->iterExit = pairExit;

        if (pairIsDict) {
            /* iterStepPairFast's ITER_DICT_ITEMS case plus the jaiTableNext
             * it calls, inline. Same discipline as the list arm below:
             * every guard, and the whole scan, runs before the index is
             * written back, so a deopt -- forced or real -- resumes at this
             * instruction with the iterator exactly as the interpreter left
             * it and re-does the scan. */
            _Static_assert(sizeof(JaiEntry) == 48,
                           "the dict-items step scales the order index by "
                           "hand: slot * 16 * 3");
            const unsigned tOff = (unsigned)offsetof(ObjDict, table);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                               (unsigned)offsetof(ObjIter, kind)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_DICT_ITEMS));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                               (unsigned)offsetof(ObjIter, source) + 8));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
            branchOnDeopt(e, JAI_A64_NE);

            /* A dict that changed under the loop must raise, and only the
             * version says so. jaiIterNext owns that message, so the guard
             * hands the whole instruction back unadvanced. */
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, version)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, version)));
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_C));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, index)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_B,
                               tOff +
                                   (unsigned)offsetof(JaiTable, orderCount)));

            /* The scan. `order` holds an entry index per insertion
             * position, negative where a delete left a hole, so a dict with
             * deletions in it costs one extra pass per hole and nothing
             * else. orderCount is hoisted because only a mutation can move
             * it and the version guard above has already excluded one.
             *
             * branchToDepth inside a loop is sound only because it settles
             * nothing here: the branchOnDeopt three lines up fails the
             * compile outright if a deferred value is live, so the settle
             * it performs is a no-op and cannot be re-executed. */
            unsigned scanTop = e->count;
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
            /* The exhausted arm drops the iterator, so the target is
             * reached one entry shallower than this branch leaves from. */
            branchToDepth(e, pairExit, JAI_A64_GE, pairExitDepth);
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, order)));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                  JIT_SCRATCH_C, 2));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 1));
            /* A hole: the slot is int32 and negative, which after the
             * zero-extending load is bit 31 set. Measured against e->count
             * so an instruction added above cannot rot the distance. */
            emit(e, jaiA64Tbnz(JIT_SCRATCH_A, 31,
                               (int32_t)scanTop - (int32_t)e->count));

            /* entries + slot * sizeof(JaiEntry): slot << 4, then + itself
             * twice over, which is the 48 the assert above pins. */
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, entries)));
            emit(e, jaiA64LslX(JIT_SCRATCH_A, JIT_SCRATCH_A, 4));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                  JIT_SCRATCH_A, 1));
            emit(e, jaiA64AddX(JIT_SCRATCH_B, JIT_SCRATCH_D, JIT_SCRATCH_A));

            /* Key and value carry the kinds sampled off the first live
             * entry; a dict that later holds another kind fails here with
             * nothing written. */
            for (unsigned i = 0; i < 2; i++) {
                unsigned at = i == 0 ? (unsigned)offsetof(JaiEntry, key)
                                     : (unsigned)offsetof(JaiEntry, value);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ptag[i]));
                branchOnDeopt(e, JAI_A64_NE);
                if (pk[i] == SLOT_INST) {
                    /* Object type first: reading `klass` off a string lands
                     * in its length and dereferences it. JIT_SCRATCH_C holds
                     * the scan index and JIT_SCRATCH_B the entry; A and D are
                     * free until the bind below. */
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at + 8u));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_A,
                                       (unsigned)offsetof(Obj, type)));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_INSTANCE));
                    branchOnDeopt(e, JAI_A64_NE);
                    emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_A,
                                       (unsigned)offsetof(ObjInstance, klass)));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                       (unsigned)offsetof(ObjClass, shapeId)));
                    emitConst64(e, JIT_SCRATCH_A, (int64_t)pshape[i]);
                    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_A));
                    branchOnDeopt(e, JAI_A64_NE);
                }
            }

            /* Past the last guard. The index goes first because localOut
             * spends JIT_SCRATCH_C and JIT_SCRATCH_D on a frame-resident
             * slot's tag; only JIT_SCRATCH_B survives it. */
            emit(e, jaiA64StrX(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, index)));
            for (unsigned i = 0; i < 2; i++) {
                unsigned at = (i == 0 ? (unsigned)offsetof(JaiEntry, key)
                                      : (unsigned)offsetof(JaiEntry, value))
                              + 8u;
                /* A bool is one byte (see OP_GET_INDEX) -- the rest of its
                 * payload word is stale, and a SLOT_BOOL register must hold
                 * 0 or 1. */
                if (pk[i] == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                } else {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                }
                localOut(e, i == 0 ? pslotA : pslotB, JIT_SCRATCH_A);
            }
            e->wroteHeap = true;
            off += 7;
            break;
        }

        /* Really a list iterator, and its source really a list. */
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                           (unsigned)offsetof(ObjIter, kind)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_LIST));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, source) + 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);

        /* A list that grew or shrank under the loop must raise, and the
         * version is the only thing that says so. Nothing has happened
         * yet, so the interpreter raises it from this instruction. */
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, version)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, version)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_C));
        branchOnDeopt(e, JAI_A64_NE);

        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, limit)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        /* The exhausted arm drops the iterator, so the target is reached
         * one entry shallower than this branch leaves from. */
        branchToDepth(e, pairExit, JAI_A64_GE, pairExitDepth);

        /* items is reloaded rather than hoisted: a reallocation bumps the
         * version, which the guard above covers, and one ldr removes the
         * question. */
        emitListBoxedGuard(e, JIT_SCRATCH_B, JIT_SCRATCH_A);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_B, JIT_SCRATCH_B,
                              JIT_SCRATCH_C, 4));

        /* The element is a 2-tuple whose components have the sampled
         * kinds. Object type is checked before `count` is read: VAL_OBJ
         * covers every heap object, so a string beside the sampled tuple
         * would otherwise have `count` read out of an ObjString. */
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, 0));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B, 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_TUPLE));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjTuple, count)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 2));
        branchOnDeopt(e, JAI_A64_NE);
        for (unsigned i = 0; i < 2; i++) {
            unsigned at = (unsigned)offsetof(ObjTuple, items) +
                          i * (unsigned)sizeof(Value);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ptag[i]));
            branchOnDeopt(e, JAI_A64_NE);
        }

        /* Past the last guard: from here nothing may fail, and every write
         * below is what the interpreter would have left behind. The index
         * goes first because localOut spends JIT_SCRATCH_C and
         * JIT_SCRATCH_D on the tag of a slot that lives in the frame; only
         * the element pointer in JIT_SCRATCH_B survives it. */
        emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 1));
        emit(e, jaiA64StrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        /* A bool is one byte (see OP_GET_INDEX) -- the rest of its payload
         * word is stale, and a SLOT_BOOL register must hold 0 or 1. */
        for (unsigned i = 0; i < 2; i++) {
            unsigned at = (unsigned)offsetof(ObjTuple, items) +
                          i * (unsigned)sizeof(Value) + 8u;
            if (pk[i] == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            } else {
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            }
            localOut(e, i == 0 ? pslotA : pslotB, JIT_SCRATCH_A);
        }
        e->wroteHeap = true;
        off += 7;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif /* __aarch64__ || __arm64__ */
