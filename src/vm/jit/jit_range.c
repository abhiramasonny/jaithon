// Proves from dominating comparisons that an int local cannot overflow in a step, so the check is skipped.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool rangeFactsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_RANGE_FACTS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool writesSlot(const Chunk *c, int off, unsigned slot) {
    uint8_t op = c->code[off];
    switch (op) {
    case OP_GET_LOCAL: case OP_GET_LOCAL2: case OP_GET_FIELD_LOCAL:
    case OP_ADD_LOCALS: case OP_ADD_INT_CONST: case OP_SUB_INT_CONST:
    case OP_MUL_INT_CONST: case OP_CMP_LOCAL_CONST_LT:
    case OP_JUMP_IF_CMP_LOCAL_K:
        return false;
    default:
        break;
    }
    int at[3];
    int n = jaiOpSlotOperands(op, at);
    for (int i = 0; i < n; i++) {
        if (jaiReadU16(c->code + off + 1 + at[i]) == slot) return true;
    }
    return false;
}

bool jitOpWritesSlot(const Chunk *c, int off, unsigned slot) {
    return writesSlot(c, off, slot);
}

static bool hasClosures(const Chunk *c) {
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return true;
        if (c->code[off] == OP_CLOSURE || c->code[off] == OP_CLOSE_UPVALUE) {
            return true;
        }
        off += len;
    }
    return false;
}

static bool intLocal(const Emit *e, unsigned s) {
    return s <= JIT_MAX_SLOTS && e->localKind[s] == SLOT_INT &&
           !e->dynamicLocal[s];
}

static void boundFromConst(uint8_t cmp, bool truth, int64_t k,
                           int64_t *lo, int64_t *hi) {
    if (!truth) {
        switch (cmp) {
        case OP_LT: cmp = OP_GE; break;
        case OP_LE: cmp = OP_GT; break;
        case OP_GT: cmp = OP_LE; break;
        case OP_GE: cmp = OP_LT; break;
        case OP_EQ: cmp = OP_NE; break;
        case OP_NE: cmp = OP_EQ; break;
        default: return;
        }
    }
    switch (cmp) {
    case OP_LT: if (k == INT64_MIN) return; if (k - 1 < *hi) *hi = k - 1; break;
    case OP_LE: if (k < *hi) *hi = k; break;
    case OP_GT: if (k == INT64_MAX) return; if (k + 1 > *lo) *lo = k + 1; break;
    case OP_GE: if (k > *lo) *lo = k; break;
    case OP_EQ: if (k < *hi) *hi = k; if (k > *lo) *lo = k; break;
    default: break;
    }
}

static void boundFromLocal(uint8_t cmp, bool truth, bool slotLeft,
                           int64_t *lo, int64_t *hi) {
    if (!truth) {
        switch (cmp) {
        case OP_LT: cmp = OP_GE; break;
        case OP_LE: cmp = OP_GT; break;
        case OP_GT: cmp = OP_LE; break;
        case OP_GE: cmp = OP_LT; break;
        default: return;
        }
    }
    if (!slotLeft) {
        switch (cmp) {
        case OP_LT: cmp = OP_GT; break;
        case OP_LE: cmp = OP_GE; break;
        case OP_GT: cmp = OP_LT; break;
        case OP_GE: cmp = OP_LE; break;
        default: return;
        }
    }
    if (cmp == OP_LT && INT64_MAX - 1 < *hi) *hi = INT64_MAX - 1;
    if (cmp == OP_GT && INT64_MIN + 1 > *lo) *lo = INT64_MIN + 1;
}

static bool rangeCounterOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_RANGE_COUNTER");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool pushesOneValue(uint8_t op) {
    switch (op) {
    case OP_INT: case OP_CONST: case OP_GET_LOCAL: case OP_GET_GLOBAL:
    case OP_ADD_INT_CONST: case OP_SUB_INT_CONST: case OP_MUL_INT_CONST:
        return true;
    default:
        return false;
    }
}

static void counterBounds(const Chunk *c, unsigned cur, int64_t *lo,
                          int64_t *hi) {
    bool allExclusive = true, allLiteral = true, any = false;
    int64_t least = INT64_MAX;
    int prev2 = -1, prev1 = -1;
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return;
        if (c->code[off] == OP_ITER_RANGE &&
            jaiReadU16(c->code + off + 2) == cur) {
            any = true;
            if (c->code[off + 1] != 0) allExclusive = false;
            if (prev2 >= 0 && c->code[prev2] == OP_INT &&
                pushesOneValue(c->code[prev1]) &&
                !offsetIsBranchTarget(c, (uint32_t)prev1) &&
                !offsetIsBranchTarget(c, (uint32_t)off)) {
                int64_t k = jaiReadI16(c->code + prev2 + 1);
                if (k < least) least = k;
            } else {
                allLiteral = false;
            }
        }
        prev2 = prev1;
        prev1 = off;
        off += len;
    }
    if (!any) return;
    if (allLiteral && least > *lo) *lo = least;
    if (allExclusive && INT64_MAX - 1 < *hi) *hi = INT64_MAX - 1;
}

static void guardBound(const Emit *e, const ObjFunction *fn, const JaiBlock *p,
                       uint32_t into, unsigned slot, int64_t *lo, int64_t *hi) {
    const Chunk *c = &fn->chunk;
    int g = -1, prev = -1;
    for (int off = (int)p->start; off < (int)p->end;) {
        int len = instructionLength(c, off);
        if (len <= 0) return;
        prev = g;
        g = off;
        off += len;
    }
    if (g < 0) return;
    uint8_t op = c->code[g];
    if (op == OP_FOR_RANGE_BIND && rangeCounterOn()) {
        if (into != (uint32_t)(g + instructionLength(c, g))) return;
        if (jaiReadU16(c->code + g + 3) != slot) return;
        counterBounds(c, jaiReadU16(c->code + g + 5), lo, hi);
        return;
    }
    if (op != OP_JUMP_IF_CMP_LOCAL_K && op != OP_JUMP_IF_CMP_FALSE) return;
    int len = instructionLength(c, g);
    int rel = jaiOpBranchOperandAt(op);
    if (rel < 0) return;
    uint32_t fall  = (uint32_t)(g + len);
    uint32_t taken = (uint32_t)((int32_t)(g + len) +
                                jaiReadI16(c->code + g + 1 + rel));
    if (fall == taken) return;
    bool truth;
    if (into == fall) truth = true;
    else if (into == taken) truth = false;
    else return;
    uint8_t cmp = c->code[g + 1];

    if (op == OP_JUMP_IF_CMP_LOCAL_K) {
        unsigned s = jaiReadU16(c->code + g + 2);
        uint32_t k = jaiReadU24(c->code + g + 4);
        if (s != slot || k >= (uint32_t)c->constants.count) return;
        Value kv = c->constants.data[k];
        if (!IS_INT(kv)) return;
        boundFromConst(cmp, truth, AS_INT(kv), lo, hi);
        return;
    }
    if (prev < 0 || c->code[prev] != OP_GET_LOCAL2) return;
    unsigned a = jaiReadU16(c->code + prev + 1);
    unsigned b = jaiReadU16(c->code + prev + 3);
    if (a == b || !intLocal(e, a) || !intLocal(e, b)) return;
    if (a == slot) boundFromLocal(cmp, truth, true, lo, hi);
    else if (b == slot) boundFromLocal(cmp, truth, false, lo, hi);
}

static const ObjFunction *sCfgFn;
static JaiChunkCfg        *sCfg;
static bool                sCfgClosures;

void jitRangeReset(void) {
    if (sCfg != NULL) jaiChunkCfgFree(sCfg);
    sCfg = NULL;
    sCfgFn = NULL;
}

static JaiChunkCfg *rangeCfg(const ObjFunction *fn, bool *closures) {
    if (sCfgFn != fn) {
        jitRangeReset();
        sCfgFn = fn;
        sCfgClosures = hasClosures(&fn->chunk);
        sCfg = sCfgClosures ? NULL : jaiChunkCfg(fn);
    }
    *closures = sCfgClosures;
    return sCfg;
}

static bool jitSlotBoundsAt(const Emit *e, const ObjFunction *fn, uint32_t q,
                            unsigned slot, int64_t *loOut, int64_t *hiOut) {
    if (!rangeFactsOn() || (e->inlining && !e->inlHomes) ||
        !intLocal(e, slot)) {
        return false;
    }
    if (fn->exceptionCount > 0 || fn->defaultCount > 0) return false;
    const Chunk *c = &fn->chunk;
    if (q >= (uint32_t)c->count) return false;

    bool closures = false;
    JaiChunkCfg *cfg = rangeCfg(fn, &closures);
    if (closures || cfg == NULL) return false;
    int64_t lo = INT64_MIN, hi = INT64_MAX;
    uint32_t bi = cfg->blockAt[q];
    uint32_t upto = q;
    for (unsigned steps = 0; steps < 64; steps++) {
        const JaiBlock *b = &cfg->blocks[bi];
        if (e->osr && e->osrTop >= b->start && e->osrTop <= upto) break;
        bool wrote = false;
        for (int off = (int)b->start; off < (int)upto;) {
            int len = instructionLength(c, off);
            if (len <= 0 || writesSlot(c, off, slot)) { wrote = true; break; }
            off += len;
        }
        if (wrote || b->predCount != 1) break;
        uint32_t pi = cfg->preds[b->predFirst];
        const JaiBlock *p = &cfg->blocks[pi];
        if (pi == bi) break;
        guardBound(e, fn, p, b->start, slot, &lo, &hi);
        bi = pi;
        upto = p->end;
    }
    *loOut = lo;
    *hiOut = hi;
    return lo != INT64_MIN || hi != INT64_MAX;
}

bool jitSlotAddSafe(const Emit *e, const ObjFunction *fn, uint32_t q,
                    unsigned slot, int64_t k) {
    int64_t lo, hi;
    if (!jitSlotBoundsAt(e, fn, q, slot, &lo, &hi)) return false;
    if (k >= 0) return hi <= INT64_MAX - k;
    return lo >= INT64_MIN - k;
}

#endif
