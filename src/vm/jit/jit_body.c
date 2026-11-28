// The opcode walk behind the arm64 JIT: compileBody and the helpers only it uses.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitDupOn(void) {
    return true;
}

static bool jitBreakIter(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_BREAK_ITER");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool offsetIsProtected(const ObjFunction *fn, uint32_t off) {
    for (uint16_t i = 0; i < fn->exceptionCount; i++) {
        const ExceptionEntry *x = &fn->exceptions[i];
        if (off >= x->start && off < x->end) return true;
    }
    return false;
}

static int bodyEntryOffset(const ObjFunction *fn) {
    const Chunk *c = &fn->chunk;
    if (fn->defaultCount == 0 || fn->defaultOffsets == NULL) return 0;
    if (c->count < 3 || c->code[0] != OP_JUMP) return 0;
    int target = 3 + (int)jaiReadI16(c->code + 1);
    if (target <= 3 || target >= c->count) return 0;
    for (unsigned d = 0; d < fn->defaultCount; d++) {
        uint32_t at = fn->defaultOffsets[d];
        if (at < 3u || at >= (uint32_t)target) return 0;
    }
    for (int at = 3; at < target;) {
        if (offsetIsBranchTarget(c, (uint32_t)at)) return 0;
        int len = instructionLength(c, at);
        if (len <= 0) return 0;
        at += len;
    }
    return target;
}

bool compileBody(Emit *e, ObjClosure *closure) {
    ObjFunction *fn = closure->fn;
    const uint8_t *code = fn->chunk.code;
    int count = fn->chunk.count;

    int start = (!e->inlining && e->osr) ? (int)e->osrTop
              : (!e->inlining && e->walkFrom != 0) ? (int)e->walkFrom
              : bodyEntryOffset(fn);
    int stop  = (!e->inlining && e->osr) ? (int)e->osrEnd : count;
    bool afterUncond = false;
    int prevOff = -1, thisOff = -1;
    for (int off = start; off < stop && !e->failed;) {
        prevOff = thisOff;
        thisOff = off;
        bool fellIn = !afterUncond;
        if (afterUncond) reconcileAfterUncond(e, (uint32_t)off);
        if (!e->inlining || offsetIsBranchTarget(&fn->chunk, (uint32_t)off)) {
            forgetDisagreeingJoins(e, (uint32_t)off);
        }
        if (!modelAgreesWithChunk(e, (uint32_t)off)) {
            if (fellIn) {
                e->whyNot = "the operand model disagrees with the bytecode";
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr,
                            "[jit] at %d: model depth %u, the bytecode says %d\n",
                            off, e->depth, e->chunkDepth[off]);
                }
                return false;
            }
            break;
        }
        uint8_t op = code[off];
        afterUncond = !jaiOpFallsThrough(op);
        for (unsigned ci = 0; ci < e->chainSkipCount; ci++) {
            if (e->chainSkip[ci] == (uint32_t)off) {
                e->curOffset = (uint32_t)off;
                e->lastOp = op;
                fpSyncAll(e);
                settleAll(e);
                goto unarmedOpcode;
            }
        }
        if (!e->inlining) {
            e->inProtected = offsetIsProtected(fn, (uint32_t)off);
        }
        if (anyStackProof(e) &&
            (offsetIsBranchTarget(&fn->chunk, (uint32_t)off) ||
             popSkipTarget(e, (uint32_t)off))) {
            clearStackProofs(e);
        }
        if ((e->fpSrc != 0 || e->dynGuarded != 0) &&
            (!fellIn || offsetIsBranchTarget(&fn->chunk, (uint32_t)off) ||
             popSkipTarget(e, (uint32_t)off))) {
            e->fpSrc = 0;
            e->dynGuarded = 0;
        }
        if ((e->fTwo != 0 || e->kKnown != 0) &&
            (!fellIn || offsetIsBranchTarget(&fn->chunk, (uint32_t)off) ||
             popSkipTarget(e, (uint32_t)off))) {
            e->fTwo = 0;
            e->kKnown = 0;
        }
        if (e->knownCount != 0 &&
            (offsetIsBranchTarget(&fn->chunk, (uint32_t)off) ||
             popSkipTarget(e, (uint32_t)off))) {
            forgetFieldKinds(e);
        }
        if (anyDeferred(e)) {
            bool joinsHere = false;
            if (!e->inlining || e->inlHomes) {
                for (unsigned f = 0; f < e->fixupCount && !joinsHere; f++) {
                    joinsHere = (e->fixups[f].targetOffset == (uint32_t)off);
                }
            }
            if (joinsHere || e->inProtected ||
                (!deferSurvives(op) &&
                 !(op == OP_GET_UPVALUE &&
                   closUpHoisted(e, closure, code[off + 1]))) ||
                e->deferCarryCount >= jitCarryLimit()) {
                settleAll(e);
            } else if (!e->inlining || e->inlHomes) {
                e->deferCarry[e->deferCarryCount++] = (uint32_t)off;
            }
        }
        if (e->fpLive != 0 && (!e->inlining || e->inlHomes)) {
            for (unsigned f = 0; f < e->fixupCount; f++) {
                if (e->fixups[f].targetOffset != (uint32_t)off) continue;
                fpSyncAll(e);
                break;
            }
        }
        emitHoistsAt(e, (uint32_t)off);
        if (op == OP_FOR_RANGE_BIND) emitVectorHead(e, fn, (uint32_t)off);
        e->offsetToInst[off]  = (int)e->count;
        e->offsetToDepth[off] = stackSignature(e);
        e->lastOp = op;
        e->whySub[0] = '\0';
        if (e->fpBorrow != 0 &&
            (e->inProtected ||
             !(fpBorrowSurvives(op) ||
               (op == OP_GET_INDEX && jitBorrowGuardsOn())))) {
            fpReleaseAll(e);
        }
        e->curOffset = (uint32_t)off;
        e->instDepth = e->depth;
        e->instValueDepth = e->valueDepth;
        e->instClean = (e->kPend == 0 && e->xBorrow == 0 && e->fpBorrow == 0);

        if (e->fpLive != 0) {
            if (e->inlining && op == OP_RETURN) {
            } else if ((!fpFastOp(op) && !sinkFpFast(e, code, off, op)) ||
                       e->inProtected) {
                fpSyncAll(e);
            } else if (e->fpCarryCount < jitCarryLimit()) {
                e->fpCarry[e->fpCarryCount++] = (uint32_t)off;
            } else {
                fpSyncAll(e);
            }
        }

        if (e->inlining && !e->inlHomes &&
            (op == OP_GET_LOCAL || op == OP_GET_LOCAL2 ||
             op == OP_ADD_LOCALS || op == OP_BIND)) {
            if (!inlineLocalOp(e, code, off)) return false;
            off += instructionLength(&fn->chunk, off);
            continue;
        }
        if (e->inlining && !e->inlHomes &&
            (op == OP_GET_FIELD_LOCAL || op == OP_GET_FIELD)) {
            if (!inlineFieldRead(e, fn, code, off, stop)) return false;
            off += instructionLength(&fn->chunk, off);
            continue;
        }
        if (e->inlining && !e->inlHomes &&
            (op == OP_ADD_INT_CONST || op == OP_SUB_INT_CONST ||
             op == OP_MUL_INT_CONST)) {
            if (!inlineIntConstOp(e, code, off)) return false;
            off += instructionLength(&fn->chunk, off);
            continue;
        }
        if (e->inlHomes && op == OP_RETURN) {
            bool last = off + 1 >= stop;
            if (!inlineLoopReturn(e, last)) return false;
            if (last) break;
            off += 1;
            continue;
        }
        if (e->inlining && op == OP_RETURN) {
            if (e->depth > 0 && e->stack[e->depth - 1] == SLOT_VREF) break;
            if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) {
                e->whyNot = "an inlined body returning a value with no register";
                return false;
            }
            if (!(e->fpLive & (1u << (e->valueDepth - 1)))) {
                fpSyncOne(e, e->valueDepth - 1);
            }
            settleAll(e);
            break;
        }

        if (operatorCallsMethod(e, code, off)) {
            JitArmResult r = emitOperatorCall(e, fn, code, &off, count,
                                              &afterUncond);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            continue;
        }

        if (dynamicTouches(e, code, off)) {
            JitArmResult dr = emitDynamicOp(e, fn, closure, code, &off, stop);
            if (dr == JIT_ARM_REFUSED) return false;
            if (dr == JIT_ARM_OK) continue;
            fpSyncAll(e);
            settleAll(e);
            goto unarmedOpcode;
        }

        ArmMark mark;
        if (dynamicFallbackOp(op)) armMark(e, &mark);

        switch (op) {
        case OP_GET_LOCAL:
            if (!emitGetLocal(e, code, &off, stop)) return false;
            break;

        case OP_INT: {
            int16_t k = jaiReadI16(code + off + 1);
            if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
            e->kKnown |= 1u << (e->valueDepth - 1);
            e->kKnownVal[e->valueDepth - 1] = k;
            if (off + 3 < stop && foldsIntLiteral(code[off + 3]) &&
                k >= -4095 && k <= 4095) {
                kPendLocal(e, e->valueDepth - 1, k);
            } else {
                emitConst64(e, pushReg(e) - 1, k);
            }
            off += 3;
            break;
        }

        case OP_TRUE:
        case OP_FALSE: {
            if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
            emitConst64(e, pushReg(e) - 1, op == OP_TRUE ? 1 : 0);
            off += 1;
            break;
        }

        case OP_SET_LOCAL:
            if (!emitSetLocal(e, code, &off)) return false;
            break;

        case OP_ADD_LOCALS:
            if (!emitAddLocals(e, code, &off)) return false;
            break;

        case OP_ADD_BIND:
            if (!emitAddBind(e, code, &off)) return false;
            break;

        case OP_ELEM_KIND: {
            JitArmResult r = emitElemKind(e, code, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_CMP_LOCAL_CONST_LT:
            if (!emitCmpLocalConstLt(e, code, &off)) return false;
            break;

        case OP_ADD_INT_CONST:
            if (!emitAddIntConst(e, fn, code, &off)) return false;
            break;

        case OP_SUB_INT_CONST:
            if (!emitSubIntConst(e, fn, code, &off)) return false;
            break;

        case OP_MUL_INT_CONST:
            if (!emitMulIntConst(e, code, &off)) return false;
            break;

        case OP_MUL_BIND:
            if (!emitMulBind(e, code, &off)) return false;
            break;

        case OP_SUB_BIND:
            if (!emitSubBind(e, code, &off)) return false;
            break;

        case OP_BIND:
            if (!emitBind(e, code, &off)) return false;
            break;

        case OP_INC_LOCAL:
            if (!emitIncLocal(e, fn, code, &off)) return false;
            break;

        case OP_EQ: case OP_NE:
        case OP_LT: case OP_LE: case OP_GT: case OP_GE:
            if (!emitCompare(e, op, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_IS:
        case OP_IS_NOT:
            if (!emitIsTest(e, op, &off)) return false;
            break;

        case OP_JUMP_IF_FALSE:
        case OP_JUMP_IF_TRUE:
        case OP_JUMP_IF_FALSE_KEEP:
        case OP_JUMP_IF_TRUE_KEEP: {
            int16_t jump = jaiReadI16(code + off + 1);
            bool keep = (op == OP_JUMP_IF_FALSE_KEEP ||
                         op == OP_JUMP_IF_TRUE_KEEP);
            bool wantTrue = (op == OP_JUMP_IF_TRUE ||
                             op == OP_JUMP_IF_TRUE_KEEP);
            if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_BOOL) {
                return subWhy(e, "a branch on a %s, not a bool",
                              e->depth > 0
                                  ? slotKindName(e->stack[e->depth - 1])
                                  : "empty stack");
            }
            unsigned r = pushReg(e) - 1;
            if (!keep) {
                unsigned popped;
                if (!popValue(e, &popped, NULL)) return false;
            }
            emit(e, jaiA64SubsXImm(31, r, 0));
            branchTo(e, (uint32_t)((int32_t)(off + 3) + jump), true,
                     wantTrue ? JAI_A64_NE : JAI_A64_EQ);
            off += 3;
            break;
        }

        case OP_JUMP_IF_CMP_FALSE:
            if (!emitJumpIfCmpFalse(e, code, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) {
                return false;
            }
            break;

        case OP_POP: {
            unsigned r;
            if (e->depth > 0 && holdsRegister(e->stack[e->depth - 1]) &&
                e->valueDepth > 0) {
                unsigned idx = e->valueDepth - 1;
                e->kPend   &= ~(1u << idx);
                e->xBorrow &= ~(1u << idx);
            }
            if (jitBreakIter() && e->osr && e->hasIter && !e->inlining &&
                e->depth == 0 && off + 4 <= stop && code[off + 1] == OP_JUMP) {
                int16_t jump = jaiReadI16(code + off + 2);
                uint32_t target = (uint32_t)((int32_t)(off + 4) + jump);
                if (target == e->iterExit) {
                    branchTo(e, target, false, 0);
                    off += 4;
                    break;
                }
            }
            if (jitBreakIter() && !e->inlining && e->depth > 0 &&
                e->stack[e->depth - 1] == SLOT_ITER && off + 4 <= stop &&
                code[off + 1] == OP_JUMP) {
                uint32_t after = (uint32_t)(off + 4);
                int64_t want = stackSignatureAt(e, e->depth);
                bool reached = false;
                for (unsigned f = 0; f < e->fixupCount && !reached; f++) {
                    reached = e->fixups[f].targetOffset == after &&
                              e->fixups[f].depth == want;
                }
                if (reached) {
                    unsigned t = e->depth - 1;
                    SlotKind k = e->stack[t];
                    uint32_t shape = e->stackShape[t];
                    ObjClass *cls = e->stackClass[t];
                    Value seen = e->stackSeen[t];
                    int fromLocal = e->stackLocal[t];
                    uint8_t objType = e->stackObjType[t];
                    Value elem = e->stackElem[t];
                    uint8_t elemDecl = e->stackElemDecl[t];
                    if (!popValue(e, &r, NULL)) return false;
                    int16_t jump = jaiReadI16(code + off + 2);
                    branchTo(e, (uint32_t)((int32_t)(off + 4) + jump), false, 0);
                    if (!pushValue3(e, k, shape, cls, seen, fromLocal)) {
                        return false;
                    }
                    e->stackObjType[e->depth - 1] = objType;
                    e->stackElem[e->depth - 1] = elem;
                    e->stackElemDecl[e->depth - 1] = elemDecl;
                    off += 4;
                    break;
                }
            }
            if (!popValue(e, &r, NULL)) return false;
            off += 1;
            break;
        }

        case OP_NULL: {
            if (!pushValue(e, SLOT_MAYBE_INST, 0, NULL)) return false;
            emit(e, jaiA64MovzX(pushReg(e) - 1, 0, 0));
            e->stackNullLit[e->depth - 1] = true;
            off += 1;
            break;
        }

        case OP_CONST: {
            uint32_t idx = jaiReadU24(code + off + 1);
            if (idx >= (uint32_t)fn->chunk.constants.count) return false;
            Value k = fn->chunk.constants.data[idx];
            if (IS_INT(k)) {
                if (!pushValue3(e, SLOT_INT, 0, NULL, k, -1)) return false;
                int64_t kv = AS_INT(k);
                if (off + 4 < stop && foldsIntLiteral(code[off + 4]) &&
                    kv >= -4095 && kv <= 4095) {
                    kPendLocal(e, e->valueDepth - 1, kv);
                } else {
                    emitConst64(e, pushReg(e) - 1, kv);
                }
            } else if (IS_FLOAT(k)) {
                double d = AS_FLOAT(k);
                int64_t bits;
                memcpy(&bits, &d, sizeof bits);
                if (!pushValue3(e, SLOT_FLOAT, 0, NULL, k, -1)) return false;
                unsigned imm8;
                if (!e->fpOff && jaiA64FpImm8(d, &imm8) &&
                    fpWorthLoading(e, code, off + 4, stop)) {
                    unsigned at = e->valueDepth - 1;
                    emit(e, jaiA64FmovDImm(fpRegAt(e, at), imm8));
                    fpClaim(e, at);
                } else {
                    emitConst64(e, pushReg(e) - 1, bits);
                }
                if (d == 2.0 && jitFTwo()) {
                    e->fTwo |= 1u << (e->valueDepth - 1);
                }
            } else if (IS_BOOL(k)) {
                if (!pushValue3(e, SLOT_BOOL, 0, NULL, k, -1)) return false;
                emitConst64(e, pushReg(e) - 1, AS_BOOL(k) ? 1 : 0);
            } else if (IS_STRING(k)) {
                if (!pushValue3(e, SLOT_OBJ, 0, NULL, k, -1)) return false;
                emitConst64(e, pushReg(e) - 1, (int64_t)(uintptr_t)AS_OBJ(k));
                ObjString *ks = AS_STRING(k);
                if (jitConstAscii() && ks->length == 1 &&
                    (unsigned char)ks->chars[0] < 128 &&
                    jaiAsciiCharTable()[(unsigned char)ks->chars[0]] == ks) {
                    e->stackAscii[e->depth - 1] = true;
                }
            } else {
                return subWhy(e, "a constant of a kind the tier cannot hold");
            }
            off += 4;
            break;
        }

        case OP_TYPE_GUARD:
            if (!emitTypeGuard(e, fn, code, &off)) return false;
            break;

        case OP_MATCH_TYPE_POP: {
            JitArmResult r = emitMatchTypePop(e, closure, code, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_ENUM_TAG: {
            JitArmResult r = emitEnumTag(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_DUP:
        case OP_DUP2: {
            unsigned n = op == OP_DUP ? 1u : 2u;
            if (!jitDupOn() || e->depth < n) goto unarmedOpcode;
            unsigned first = e->depth - n;
            bool regs = true;
            for (unsigned i = 0; i < n; i++) {
                if (!holdsRegister(e->stack[first + i])) regs = false;
            }
            if (!regs) goto unarmedOpcode;
            if (n == 2) (void)emitDictAugAddFused(e, code, off, stop);
            fpSyncAll(e);
            settleAll(e);
            for (unsigned i = 0; i < n; i++) {
                if (!pushDupOfEntry(e, first + i)) return false;
            }
            off += 1;
            break;
        }

        case OP_SWAP_POP: {
            JitArmResult r = emitSwapPop(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_MATCH_CONST_POP: {
            JitArmResult r = emitMatchConstPop(e, fn, code, &off, &afterUncond);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_FORMAT:
            if (!emitFormat(e, closure, code, &off)) return false;
            break;

        case OP_JUMP: {
            int16_t jump = jaiReadI16(code + off + 1);
            branchTo(e, (uint32_t)((int32_t)(off + 3) + jump), false, 0);
            off += 3;
            break;
        }

        case OP_LOOP: {
            int16_t jump = jaiReadI16(code + off + 1);
            branchTo(e, (uint32_t)((int32_t)(off + 3) + jump), false, 0);
            off += 3;
            break;
        }

        case OP_MUL:
            if (!emitMul(e, fn, code, &off, stop) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_BAND:
        case OP_BOR:
        case OP_BXOR:
        case OP_SHL:
        case OP_SHR:
            if (!emitBitOp(e, fn, op, prevOff, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_ADD:
        case OP_SUB:
        case OP_DIV:
            if (!emitAddSubDiv(e, fn, op, code, &off, stop) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) {
                return false;
            }
            break;

        case OP_JUMP_IF_CMP_LOCAL_K:
            if (!emitJumpIfCmpLocalK(e, fn, code, &off)) return false;
            break;

        case OP_GET_FIELD_LOCAL: {
            JitArmResult r = emitGetFieldLocal(e, fn, code, &off, stop);
            if (r == JIT_ARM_REFUSED &&
                !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) {
                return false;
            }
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_GET_LOCAL2:
            if (off + 5 < stop && code[off + 5] == OP_JUMP_IF_CMP_FALSE &&
                jitTryIfConvert(e, fn, &off)) {
                break;
            }
            if (!emitGetLocal2(e, code, &off, stop)) return false;
            break;

        case OP_SET_FIELD:
            if (!emitSetField(e, fn, code, &off)) return false;
            break;

        case OP_RETURN_NULL:
            if (!emitReturnNull(e, fn, &off)) return false;
            break;

        case OP_POP_RETURN_NULL:
            if (!emitPopReturnNull(e, fn, &off)) return false;
            break;

        case OP_GET_UPVALUE:
            if (!emitGetUpvalue(e, fn, closure, code, &off)) return false;
            break;

        case OP_GET_FIELD:
            if (!emitGetField(e, fn, code, &off, stop) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_BUILD_LIST:
            if (!emitBuildList(e, code, &off)) return false;
            break;

        case OP_IN:
        case OP_NOT_IN: {
            JitArmResult r = emitMembership(e, code, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_BUILD_DICT:
        case OP_BUILD_SET: {
            JitArmResult r = emitBuildDictSet(e, code, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_BUILD_TUPLE: {
            JitArmResult r = emitBuildTuple(e, code, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_ADD_WRAP:
        case OP_SUB_WRAP:
        case OP_MUL_WRAP: {
            JitArmResult r = emitWrapArith(e, op, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_NOT: {
            JitArmResult r = emitNot(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_BNOT: {
            JitArmResult r = emitBitNot(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_POS: {
            JitArmResult r = emitUnaryPlus(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_NEG:
            if (!emitNegate(e, &off)) return false;
            break;

        case OP_TO_FLOAT: {
            JitArmResult r = emitToFloat(e, &off);
            if (r == JIT_ARM_REFUSED) return false;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_POW:
            if (!emitPow(e, &off)) return false;
            break;

        case OP_MOD:
            if (!emitMod(e, fn, prevOff, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_MOD_INT_CONST:
            if (!emitModIntConst(e, code, &off)) return false;
            break;

        case OP_FLOORDIV:
            if (!emitFloorDiv(e, fn, prevOff, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_LIST_APPEND: {
            unsigned back = jaiReadU16(code + off + 1);
            if (e->depth < back + 1u) {
                if (!e->osr || !e->accWanted) {
                    e->whyNot = "an append reaching past the model";
                    return false;
                }
                unsigned rAcc = osrAccReg(e);
                unsigned at = (unsigned)e->accSlot * 16u;
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SLOTS_REG, at));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrX(rAcc, JIT_SLOTS_REG, at + 8u));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, rAcc,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
                branchOnDeopt(e, JAI_A64_NE);
                if (!emitListStore(e, e->stack[e->depth - 1], rAcc,
                                   pushReg(e) - 1, -1, JIT_PUSH_FRESH)) {
                    return false;
                }
                unsigned dropAcc;
                if (!popValue(e, &dropAcc, NULL)) return false;
                off += 3;
                break;
            }
            unsigned lidx = e->depth - 1u - back;
            if (e->stack[lidx] != SLOT_LIST) {
                e->whyNot = "an append to an entry the tier does not know is a list";
                return false;
            }
            if (!emitListStore(e, e->stack[e->depth - 1],
                               valueXReg(e, valueIndexOf(e, lidx)),
                               pushReg(e) - 1, e->stackLocal[lidx],
                               e->stackLocal[lidx] >= 0 ? e->stackLocal[lidx]
                                                        : JIT_PUSH_UNKNOWN)) {
                return false;
            }
            unsigned dropAppend;
            if (!popValue(e, &dropAppend, NULL)) return false;
            off += 3;
            break;
        }

        case OP_INVOKE: {
            JitArmResult r = emitInvoke(e, fn, closure, code, &off, count,
                                        &afterUncond);
            if (r == JIT_ARM_REFUSED && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            if (r == JIT_ARM_REFUSED) break;
            if (r == JIT_ARM_UNARMED) goto unarmedOpcode;
            break;
        }

        case OP_BUILD_RANGE:
            if (!emitBuildRange(e, code, &off, count)) return false;
            break;

        case OP_GET_ITER:
            if (!emitGetIter(e, &off)) {
                if (e->iterUnarmed) {
                    e->iterUnarmed = false;
                    e->whyNot = NULL;
                    if (jitIterEmptySkip() && e->depth >= 1 &&
                        e->stack[e->depth - 1] == SLOT_LIST &&
                        off + 6 <= stop && code[off + 1] == OP_FOR_ITER_BIND) {
                        int16_t fj = jaiReadI16(code + off + 2);
                        uint32_t exitAt = (uint32_t)((int32_t)(off + 1 + 5) + fj);
                        settleAll(e);
                        unsigned rl = xHeldIn(e, e->valueDepth - 1);
                        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rl,
                                           (unsigned)offsetof(ObjList, count)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
                        branchToDepth(e, exitAt, JAI_A64_EQ,
                                      stackSignatureAt(e, e->depth - 1));
                    }
                    goto unarmedOpcode;
                }
                return false;
            }
            break;

        case OP_ITER_RANGE:
            if (!emitIterRange(e, code, &off)) return false;
            break;

        case OP_FOR_RANGE_BIND:
            if (!emitForRangeBind(e, code, &off)) return false;
            break;

        case OP_GET_ITER_ITEMS:
            if (!emitGetIterItems(e, code, &off, stop)) return false;
            break;

        case OP_FOR_ITER_BIND:
            if (!emitForIterBind(e, code, &off)) return false;
            break;

        case OP_FOR_ITER_PAIR:
            if (!emitForIterPair(e, code, &off)) {
                if (e->iterUnarmed) {
                    e->iterUnarmed = false;
                    e->whyNot = NULL;
                    goto unarmedOpcode;
                }
                return false;
            }
            break;

        case OP_GET_INDEX:
            if (!emitGetIndex(e, code, &off, stop) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_SET_INDEX:
            if (!emitSetIndex(e, &off)) return false;
            break;

        case OP_GET_SLICE:
            if (!emitGetSlice(e, code, &off)) return false;
            break;

        case OP_GET_GLOBAL:
            if (!emitGetGlobal(e, fn, closure, code, &off, stop)) return false;
            break;

        case OP_SET_GLOBAL:
            if (!emitSetGlobal(e, closure, code, &off)) return false;
            break;

        case OP_CALL:
            if (!emitCall(e, fn, code, &off) && !armFallback(e, &mark, fn, closure, code, thisOff, &off, stop)) return false;
            break;

        case OP_TAIL_CALL:
            if (!emitTailCall(e, fn, code, &off, count)) return false;
            break;

        case OP_RETURN:
            if (!emitReturn(e, &off)) return false;
            break;

        default:
        unarmedOpcode:
            if (!emitUnarmedDeopt(e, &fn->chunk, &off, stop)) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s declined at %s\n",
                            jitFnLabel(fn),
                            jaiOpName((OpCode)op));
                }
                return false;
            }
            afterUncond = true;
            continue;
        }
    }
    if (e->inlining) {
        unsigned keep = e->valueDepth > 0 ? e->valueDepth - 1 : 32u;
        for (unsigned i = 0; i < 32u; i++) {
            if (i != keep) fpSyncOne(e, i);
        }
        settleAll(e);
        return !e->failed;
    }
    fpSyncAll(e);
    settleAll(e);
    uint8_t *landed = NULL;
    unsigned landedCount = (unsigned)fn->chunk.count + 1u;
    if (e->fpCarryCount + e->homeEarlyCount + e->deferCarryCount > 0) {
        landed = (uint8_t *)calloc(landedCount, 1);
        if (landed == NULL) {
            e->whyNot = "out of memory checking branch targets";
            return false;
        }
        for (unsigned f = 0; f < e->fixupCount; f++) {
            uint32_t t = e->fixups[f].targetOffset;
            if (t < landedCount) landed[t] = 1;
        }
    }
    for (unsigned i = 0; i < e->fpCarryCount; i++) {
        if (e->fpCarry[i] < landedCount && landed[e->fpCarry[i]]) {
            free(landed);
            e->whyNot = "a branch lands inside a float expression";
            return false;
        }
    }
    for (unsigned i = 0; i < e->homeEarlyCount; i++) {
        if (e->homeEarly[i] < landedCount && landed[e->homeEarly[i]]) {
            free(landed);
            e->whyNot = "a branch lands on a bind whose local was written early";
            return false;
        }
    }
    for (unsigned i = 0; i < e->deferCarryCount; i++) {
        if (e->deferCarry[i] < landedCount && landed[e->deferCarry[i]]) {
            free(landed);
            e->whyNot = "a branch lands where a value was deferred";
            return false;
        }
    }
    free(landed);
    return !e->failed;
}

#else

#endif
