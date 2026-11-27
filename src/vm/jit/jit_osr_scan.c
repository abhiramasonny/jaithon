/* jit_osr_scan.c -- bytecode scans the OSR tier makes over a chunk: instruction
 * lengths, loop ends, loop depths and the captures a loop must respect. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

int instructionLength(const Chunk *c, int off) {
    uint8_t op = c->code[off];
    if (op != OP_CLOSURE) {
        int size = jaiOpOperandSize((OpCode)op);
        return size < 0 ? 0 : 1 + size;
    }
    if (off + 4 > c->count) return 0;
    uint32_t index = jaiReadU24(c->code + off + 1);
    if (index >= (uint32_t)c->constants.count) return 0;
    Value fnv = c->constants.data[index];
    if (!IS_FUNCTION(fnv)) return 0;
    return 4 + 3 * (int)AS_FUNCTION(fnv)->upvalueCount;
}

/* A list comprehension's accumulator, if this loop region has exactly one.
 *
 * `OP_BUILD_LIST` pushes the accumulator, then `OP_GET_ITER` the iterator, and
 * only then does the loop head follow -- so at an `OP_LIST_APPEND` inside the
 * body the container sits at an operand depth the OSR model never saw. The
 * model's depth at an offset is `chunkDepth[off] - chunkDepth[top]`, so the
 * container is out of its reach exactly when that difference is <= `back`, and
 * the append arm has to read the frame instead.
 *
 * The operand stack begins at slot `locals`, so the container's absolute frame
 * slot is `locals + chunkDepth[off] - 1 - back`. Confirmed against the
 * interpreter, which knows the answer outright: on `[c for c in src]` the
 * compile-time formula and `&PEEK(back) - frame->slots` both give 10.
 *
 * Refuses (returns false, so the append keeps refusing as before) when the
 * region holds appends to two DIFFERENT slots, because only one register is
 * reserved. Must be called BEFORE the measuring probe, which may shrink
 * `e.locals` to the slots actually used and would then give a different -- and
 * wrong -- absolute slot. */
bool findComprehensionAcc(const ObjFunction *fn, const int *chunkDepth,
                          uint32_t top, uint32_t end, unsigned locals,
                          int *slotOut) {
    int found = -1;
    if (chunkDepth == NULL || top >= end) return false;
    int dTop = chunkDepth[top];
    if (dTop < 0) return false;
    for (uint32_t off = top; off < end; ) {
        int len = instructionLength(&fn->chunk, (int)off);
        if (len <= 0) return false;
        if (fn->chunk.code[off] == OP_LIST_APPEND) {
            unsigned back = jaiReadU16(fn->chunk.code + off + 1);
            int d = chunkDepth[off];
            if (d < 0) return false;
            if (d - dTop > (int)back) { off += (uint32_t)len; continue; }
            int pos = d - 1 - (int)back;
            if (pos < 0) return false;
            int abs = (int)locals + pos;
            if (abs < 0 || abs > JIT_MAX_SLOTS) return false;
            if (found >= 0 && found != abs) return false;
            found = abs;
        }
        off += (uint32_t)len;
    }
    if (found < 0) return false;
    *slotOut = found;
    return true;
}

bool chunkByRefCaptures(const Chunk *c, bool *byRef, unsigned nslots) {
    for (unsigned i = 0; i < nslots; i++) byRef[i] = false;
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return false;
        if (c->code[off] == OP_CLOSURE) {
            for (int u = off + 4; u + 3 <= off + len; u += 3) {
                uint8_t how = c->code[u];
                if ((how & 1u) == 0 || (how & 2u) != 0) continue;
                unsigned slot = jaiReadU16(c->code + u + 1);
                if (slot < nslots) byRef[slot] = true;
            }
        }
        off += len;
    }
    return true;
}

bool isInstructionStart(const Chunk *c, uint32_t top) {
    for (int off = 0; off < c->count;) {
        if ((uint32_t)off == top) return true;
        int len = instructionLength(c, off);
        if (len <= 0) return false;
        off += len;
    }
    return false;
}

uint32_t findLoopEnd(const Chunk *c, uint32_t top, bool wholeBody) {
    uint32_t end = 0;
    for (int off = (int)top; off < c->count;) {
        uint8_t op = c->code[off];
        int len = instructionLength(c, off);
        if (len <= 0) return end;
        if (op == OP_LOOP) {
            int16_t jump = jaiReadI16(c->code + off + 1);
            if ((uint32_t)((int32_t)(off + 3) + jump) == top) {
                end = (uint32_t)(off + 3);
                if (!wholeBody) return end;
            }
        }
        off += len;
    }
    return end;
}

uint8_t gLoopDepth[JIT_MAX_DEPTH_MAP];

unsigned loopDepthTable(const Chunk *c) {
    int n = c->count + 1 < JIT_MAX_DEPTH_MAP ? c->count + 1 : JIT_MAX_DEPTH_MAP;
    for (int i = 0; i < n; i++) gLoopDepth[i] = 0;
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) break;
        if (c->code[off] == OP_LOOP) {
            int16_t jump = jaiReadI16(c->code + off + 1);
            int target = off + 3 + jump;
            if (target >= 0 && target <= off && off < n) {
                for (int j = target; j <= off; j++) {
                    if (gLoopDepth[j] < 200) gLoopDepth[j]++;
                }
            }
        }
        off += len;
    }
    return (unsigned)n;
}

const uint8_t *loopDepthFor(const Chunk *c, unsigned *count) {
    *count = loopDepthTable(c);
    return gLoopDepth;
}

#endif /* __aarch64__ || __arm64__ */
