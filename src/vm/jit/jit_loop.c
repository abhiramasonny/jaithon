// arm64 JIT loop tier: compiles and enters counted and range-for loops that match one exact opcode shape.

#include "vm/jit/jit.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "vm/bytecode/chunk.h"
#include "vm/jit/jit_arm64.h"
#include "vm/vm.h"

#if defined(__aarch64__) || defined(__arm64__)

typedef struct {
    unsigned accSlot, iSlot;
    int64_t  limit, divisor;
    uint32_t exitOffset;
} LoopShape;

static bool matchLoop(const Chunk *c, uint32_t at, LoopShape *out) {
    const uint8_t *p = c->code;
    if (at + 27 > (uint32_t)c->count) return false;

    if (p[at] != OP_JUMP_IF_CMP_LOCAL_K || p[at + 1] != OP_LT) return false;
    out->iSlot = (unsigned)p[at + 2] | ((unsigned)p[at + 3] << 8);
    uint32_t kIndex = (uint32_t)p[at + 4] | ((uint32_t)p[at + 5] << 8) |
                      ((uint32_t)p[at + 6] << 16);
    int16_t exitJump = (int16_t)((uint16_t)p[at + 7] | ((uint16_t)p[at + 8] << 8));

    uint32_t q = at + 9;
    if (p[q] != OP_GET_LOCAL2) return false;
    out->accSlot = (unsigned)p[q + 1] | ((unsigned)p[q + 2] << 8);
    if (((unsigned)p[q + 3] | ((unsigned)p[q + 4] << 8)) != out->iSlot) return false;

    q += 5;
    if (p[q] != OP_MOD_INT_CONST) return false;
    int16_t divisor = (int16_t)((uint16_t)p[q + 1] | ((uint16_t)p[q + 2] << 8));
    if (divisor <= 0) return false;
    out->divisor = divisor;

    q += 3;
    if (p[q] != OP_ADD_BIND) return false;
    if (((unsigned)p[q + 1] | ((unsigned)p[q + 2] << 8)) != out->accSlot) return false;

    q += 3;
    if (p[q] != OP_INC_LOCAL) return false;
    if (((unsigned)p[q + 1] | ((unsigned)p[q + 2] << 8)) != out->iSlot) return false;
    if ((int8_t)p[q + 3] != 1) return false;

    q += 4;
    if (p[q] != OP_LOOP) return false;
    if (q + 3 != at + 27) return false;

    if (kIndex >= (uint32_t)c->constants.count) return false;
    Value k = c->constants.data[kIndex];
    if (!IS_INT(k)) return false;
    out->limit = AS_INT(k);
    out->exitOffset = (uint32_t)((int32_t)at + 9 + exitJump);
    return true;
}

static bool matchRangeLoop(const Chunk *c, uint32_t at, LoopShape *out) {
    const uint8_t *p = c->code;
    if (at + 19 > (uint32_t)c->count) return false;
    if (p[at] != OP_FOR_ITER_BIND) return false;

    int16_t jump = (int16_t)((uint16_t)p[at + 1] | ((uint16_t)p[at + 2] << 8));
    out->iSlot = (unsigned)p[at + 3] | ((unsigned)p[at + 4] << 8);

    uint32_t q = at + 5;
    if (p[q] != OP_GET_LOCAL2) return false;
    out->accSlot = (unsigned)p[q + 1] | ((unsigned)p[q + 2] << 8);
    if (((unsigned)p[q + 3] | ((unsigned)p[q + 4] << 8)) != out->iSlot) return false;

    q += 5;
    if (p[q] != OP_MOD_INT_CONST) return false;
    int16_t divisor = (int16_t)((uint16_t)p[q + 1] | ((uint16_t)p[q + 2] << 8));
    if (divisor <= 0) return false;
    out->divisor = divisor;

    q += 3;
    if (p[q] != OP_ADD_BIND) return false;
    if (((unsigned)p[q + 1] | ((unsigned)p[q + 2] << 8)) != out->accSlot) return false;

    q += 3;
    if (p[q] != OP_LOOP) return false;
    if (q + 3 != at + 19) return false;

    out->limit = 0;
    out->exitOffset = (uint32_t)((int32_t)at + 5 + jump);
    return true;
}

static int emitConst(uint32_t *w, int n, unsigned reg, uint64_t value) {
    w[n++] = jaiA64MovzX(reg, (unsigned)(value & 0xffff), 0);
    for (unsigned shift = 1; shift < 4; shift++) {
        unsigned part = (unsigned)((value >> (16 * shift)) & 0xffff);
        if (part != 0) w[n++] = jaiA64MovkX(reg, part, shift);
    }
    return n;
}

typedef int (*JaiCompiledLoop)(Value *slots, int64_t limit);

static bool magicDivide(int64_t d, int64_t *magic, unsigned *shift) {
    if (d < 2) return false;

    const uint64_t two63 = (uint64_t)1 << 63;
    uint64_t ad = (uint64_t)d;
    uint64_t anc = two63 - 1 - two63 % ad;
    unsigned p = 63;
    uint64_t q1 = two63 / anc, r1 = two63 % anc;
    uint64_t q2 = two63 / ad,  r2 = two63 % ad;
    uint64_t delta;

    do {
        p++;
        q1 *= 2; r1 *= 2;
        if (r1 >= anc) { q1++; r1 -= anc; }
        q2 *= 2; r2 *= 2;
        if (r2 >= ad) { q2++; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));

    *magic = (int64_t)(q2 + 1);
    *shift = p - 64;
    return true;
}

static void *compileLoop(const LoopShape *shape) {
    JaiCodeArena *arena = jaiJitArena();
    if (arena == NULL || !jaiCodeArenaUnseal(arena)) return NULL;

    unsigned accInt = shape->accSlot * 16 + 8, accTag = shape->accSlot * 16;
    unsigned iInt   = shape->iSlot * 16 + 8,   iTag   = shape->iSlot * 16;

    uint32_t w[96];
    int n = 0;

    // Stash the limit in x3 before x1 becomes the accumulator.
    w[n++] = jaiA64MovX(3, 1);

    w[n++] = jaiA64LdrW(5, 0, accTag);
    w[n++] = jaiA64SubsXImm(31, 5, VAL_INT);
    int toBailNoWrite1 = n++;
    w[n++] = jaiA64LdrW(5, 0, iTag);
    w[n++] = jaiA64SubsXImm(31, 5, VAL_INT);
    int toBailNoWrite2 = n++;

    w[n++] = jaiA64LdrX(2, 0, iInt);
    w[n++] = jaiA64LdrX(1, 0, accInt);
    n = emitConst(w, n, 4, (uint64_t)shape->divisor);

    int64_t  magic = 0;
    unsigned magicShift = 0;
    bool useMagic = magicDivide(shape->divisor, &magic, &magicShift);
    if (useMagic) n = emitConst(w, n, 7, (uint64_t)magic);

    int top = n;
    w[n++] = jaiA64SubsX(31, 2, 3);
    int toDone = n++;
    if (useMagic) {
        w[n++] = jaiA64SmulhX(5, 2, 7);
        if (magic < 0) w[n++] = jaiA64AddX(5, 5, 2);
        if (magicShift != 0) w[n++] = jaiA64AsrX(5, 5, magicShift);
        w[n++] = jaiA64LsrX(6, 5, 63);
        w[n++] = jaiA64AddX(5, 5, 6);
    } else {
        w[n++] = jaiA64SdivX(5, 2, 4);
    }
    w[n++] = jaiA64MsubX(5, 5, 4, 2);
    w[n++] = jaiA64AddsX(6, 1, 5);
    int toBailWrite = n++;
    w[n++] = jaiA64MovX(1, 6);
    w[n++] = jaiA64AddXImm(2, 2, 1);
    w[n] = jaiA64B(top - n); n++;

    int done = n;
    w[n++] = jaiA64StrX(1, 0, accInt);
    w[n++] = jaiA64StrX(2, 0, iInt);
    w[n++] = jaiA64MovzX(0, 0, 0);
    w[n++] = jaiA64Ret();

    // x1 and x2 still hold the values from before this iteration.
    int bailWrite = n;
    w[n++] = jaiA64StrX(1, 0, accInt);
    w[n++] = jaiA64StrX(2, 0, iInt);
    w[n++] = jaiA64MovzX(0, 1, 0);
    w[n++] = jaiA64Ret();

    int bailNoWrite = n;
    w[n++] = jaiA64MovzX(0, 1, 0);
    w[n++] = jaiA64Ret();

    w[toBailNoWrite1] = jaiA64BCond(JAI_A64_NE, bailNoWrite - toBailNoWrite1);
    w[toBailNoWrite2] = jaiA64BCond(JAI_A64_NE, bailNoWrite - toBailNoWrite2);
    w[toDone]         = jaiA64BCond(JAI_A64_GE, done - toDone);
    w[toBailWrite]    = jaiA64BCond(JAI_A64_VS, bailWrite - toBailWrite);

    uint8_t *entry = jaiCodeArenaWrite(arena, w, (size_t)n * sizeof w[0]);
    if (entry == NULL) {
        jaiCodeArenaSeal(arena);
        return NULL;
    }
    if (getenv("JAI_JIT_TRACE")) {
        fprintf(stderr, "[jit] loop entry %p (mod 64 = %u)\n", (void *)entry,
                (unsigned)((uintptr_t)entry & 63u));
    }
    if (!jaiCodeArenaSeal(arena)) return NULL;
    return entry;
}

bool jaiJitEnterLoop(ObjClosure *closure, uint32_t targetOffset) {
    ObjFunction *fn = closure->fn;
    if (fn->jitLoop == NULL) {
        LoopShape shape;
        uint8_t kind = 0;
        if (matchLoop(&fn->chunk, targetOffset, &shape)) {
            kind = 0;
        } else if (matchRangeLoop(&fn->chunk, targetOffset, &shape)) {
            kind = 1;
        } else {
            return false;
        }
        void *code = compileLoop(&shape);
        if (code == NULL) return false;
        fn->jitLoop = code;
        fn->jitLoopExit = shape.exitOffset;
        fn->jitLoopTop = targetOffset;
        fn->jitLoopLimit = shape.limit;
        fn->jitLoopKind = kind;
    }
    if (fn->jitLoopTop != targetOffset) return false;

    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    int64_t limit = fn->jitLoopLimit;
    ObjIter *iter = NULL;
    unsigned iSlot = 0;

    if (fn->jitLoopKind == 1) {
        Value it = vm.stackTop[-1];
        if (!IS_ITER(it)) return false;
        iter = AS_ITER(it);
        if (iter->kind != ITER_RANGE || !IS_RANGE(iter->source)) return false;
        ObjRange *r = AS_RANGE(iter->source);
        if (r->start != 0 || r->step != 1) return false;

        limit = iter->limit;
        iSlot = (unsigned)((fn->chunk.code[targetOffset + 3]) |
                           (fn->chunk.code[targetOffset + 4] << 8));
        frame->slots[iSlot] = INT_VAL(iter->index);
    }

    int status = ((JaiCompiledLoop)(uintptr_t)fn->jitLoop)(frame->slots, limit);

    if (iter != NULL) {
        iter->index = (status == 0) ? limit : AS_INT(frame->slots[iSlot]);
    }

    frame->ip = fn->chunk.code +
                (status == 0 ? fn->jitLoopExit : fn->jitLoopTop);
    return true;
}

#else

bool jaiJitEnterLoop(ObjClosure *closure, uint32_t targetOffset) {
    (void)closure;
    (void)targetOffset;
    return false;
}

#endif
