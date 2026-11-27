// Shrink-wrapped early return: a body's leading guard runs on its incoming
// argument registers, before the frame is built.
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

static int jitShrinkWrap(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SHRINK_WRAP");
        cached = v == NULL ? 2 : v[0] == '0' ? 0 : v[0] == '1' ? 1 : 2;
    }
    return cached;
}

static bool earlyArmPays(ObjFunction *fn, uint32_t target) {
    const Chunk *c = &fn->chunk;
    if (fn->name == NULL) return false;
    unsigned selfRefs = 0;
    unsigned tailOps = 0;
    for (int at = (int)target; at < c->count;) {
        int len = instructionLength(c, at);
        if (len <= 0) return false;
        uint8_t op = c->code[at];
        if (jaiOpBranchOperandAt(op) >= 0) return false;
        switch (op) {
        case OP_CALL: case OP_INVOKE: case OP_TAIL_CALL:
            tailOps = 0;
            break;
        case OP_RETURN:
        case OP_INT: case OP_CONST: case OP_NULL:
        case OP_TRUE: case OP_FALSE:
        case OP_GET_LOCAL: case OP_GET_LOCAL2:
            break;
        default:
            tailOps++;
            break;
        }
        if (op == OP_GET_GLOBAL && at + 4 <= c->count) {
            uint32_t nameIdx = jaiReadU24(c->code + at + 1);
            if (nameIdx < (uint32_t)c->constants.count) {
                Value nm = c->constants.data[nameIdx];
                if (IS_STRING(nm) &&
                    AS_STRING(nm)->length == fn->name->length &&
                    memcmp(AS_STRING(nm)->chars, fn->name->chars,
                           fn->name->length) == 0) {
                    selfRefs++;
                }
            }
        }
        at += len;
    }
    return selfRefs >= 2 && tailOps <= 1;
}

static bool jitShrinkSkip(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SHRINK_SKIP");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitShrinkWide(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SHRINK_WIDE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static int earlyIntArg(const Emit *e, const Emit *body, unsigned slot,
                       unsigned realArgs) {
    if (slot < e->base || slot - e->base >= realArgs) return -1;
    if (slot > JIT_MAX_SLOTS) return -1;
    if (body->localKind[slot] != SLOT_INT) return -1;
    if (e->dynamicLocal[slot] || e->nullableLocal[slot]) return -1;
    return (int)(slot - e->base);
}

static int earlyNullableArg(const Emit *e, const Emit *body, unsigned slot,
                            unsigned realArgs) {
    if (slot < e->base || slot - e->base >= realArgs) return -1;
    if (slot > JIT_MAX_SLOTS || e->dynamicLocal[slot]) return -1;
    if (body->localKind[slot] != SLOT_MAYBE_INST) return -1;
    return (int)(slot - e->base);
}

bool emitEarlyReturnArm(Emit *e, const Emit *body, ObjFunction *fn,
                        unsigned realArgs) {
    if (!jitShrinkWrap() || e->osr || e->count != 0) return false;
    if (e->dynamicReturn) return false;
    const Chunk *c = &fn->chunk;
    const uint8_t *p = c->code;
    int rs = -1, rs2 = -1;
    int64_t k = 0;
    unsigned cond = 0;
    uint8_t cmp;
    int ret;
    int rel;
    if (c->count >= 11 && p[0] == OP_JUMP_IF_CMP_LOCAL_K) {
        cmp = p[1];
        rel = (int)jaiReadI16(p + 7);
        uint32_t ki = jaiReadU24(p + 4);
        if (ki >= (uint32_t)c->constants.count) return false;
        Value kv = c->constants.data[ki];
        if (!IS_INT(kv) || AS_INT(kv) < 0 || AS_INT(kv) > 4095) return false;
        k = AS_INT(kv);
        rs = earlyIntArg(e, body, jaiReadU16(p + 2), realArgs);
        ret = 9;
    } else if (c->count >= 11 && p[0] == OP_GET_LOCAL2 &&
               p[5] == OP_JUMP_IF_CMP_FALSE) {
        cmp = p[6];
        rel = (int)jaiReadI16(p + 7);
        rs = earlyIntArg(e, body, jaiReadU16(p + 1), realArgs);
        rs2 = earlyIntArg(e, body, jaiReadU16(p + 3), realArgs);
        if (rs2 < 0) return false;
        ret = 9;
    } else if (c->count >= 10 && p[0] == OP_GET_LOCAL && p[3] == OP_NULL &&
               p[4] == OP_JUMP_IF_CMP_FALSE) {
        cmp = p[5];
        if (cmp != OP_EQ && cmp != OP_NE) return false;
        rel = (int)jaiReadI16(p + 6);
        rs = earlyNullableArg(e, body, jaiReadU16(p + 1), realArgs);
        ret = 8;
    } else {
        return false;
    }
    if (rs < 0) return false;
    switch (cmp) {
    case OP_LT: cond = JAI_A64_LT; break;
    case OP_LE: cond = JAI_A64_LE; break;
    case OP_GT: cond = JAI_A64_GT; break;
    case OP_GE: cond = JAI_A64_GE; break;
    case OP_EQ: cond = JAI_A64_EQ; break;
    case OP_NE: cond = JAI_A64_NE; break;
    default: return false;
    }
    int rt = -1;
    int64_t lit = 0;
    SlotKind rk;
    unsigned armLen;
    if (ret + 4 <= c->count && p[ret] == OP_GET_LOCAL &&
        p[ret + 3] == OP_RETURN) {
        rt = earlyIntArg(e, body, jaiReadU16(p + ret + 1), realArgs);
        if (rt < 0) return false;
        rk = SLOT_INT; armLen = 4;
    } else if (ret + 4 <= c->count && p[ret] == OP_INT &&
               p[ret + 3] == OP_RETURN) {
        lit = jaiReadI16(p + ret + 1);
        rk = SLOT_INT; armLen = 4;
    } else if (jitShrinkWide() && ret + 2 <= c->count &&
               (p[ret] == OP_TRUE || p[ret] == OP_FALSE) &&
               p[ret + 1] == OP_RETURN) {
        lit = p[ret] == OP_TRUE ? 1 : 0;
        rk = SLOT_BOOL; armLen = 2;
    } else if (jitShrinkWide() && ret + 1 <= c->count &&
               p[ret] == OP_RETURN_NULL && (fn->flags & FN_INIT) == 0) {
        rk = SLOT_NULL; armLen = 1;
    } else if (jitShrinkWide() && ret + 2 <= c->count &&
               p[ret] == OP_NULL && p[ret + 1] == OP_RETURN &&
               body->returnKind == SLOT_MAYBE_INST) {
        rk = SLOT_MAYBE_INST; armLen = 2;
    } else {
        return false;
    }
    if (body->returnKind != rk) return false;
    uint32_t target = (uint32_t)ret + armLen;
    if (ret + rel != (int)target || target >= (uint32_t)c->count) return false;
    if (jitShrinkWrap() != 1 && !earlyArmPays(fn, target)) return false;
    if (rs2 >= 0) emit(e, jaiA64SubsXReg(31, (unsigned)rs, (unsigned)rs2));
    else emit(e, jaiA64SubsXImm(31, (unsigned)rs, (unsigned)k));
    unsigned skip = e->count;
    emit(e, jaiA64BCond(cond ^ 1u, 0));
    if (rt < 0) emitConst64(e, 0, lit);
    else if (rt != 0) emit(e, jaiA64MovX(0, (unsigned)rt));
    emit(e, jaiA64MovzX(1, 0, 0));
    emit(e, jaiA64Ret());
    if (e->failed || e->count > JIT_MAX_INSTS) return false;
    e->code[skip] = jaiA64BCond(cond ^ 1u, (int32_t)(e->count - skip));
    bool entered = false;
    for (uint32_t at = 0; at < target; at++) {
        if (offsetIsBranchTarget(c, at)) entered = true;
    }
    if (!entered && jitShrinkSkip() && rk != SLOT_MAYBE_INST &&
        mergeReturnKind(e, rk, 0)) {
        e->walkFrom = target;
    }
    return true;
}

#endif
