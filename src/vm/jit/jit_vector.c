// jit_vector.c emits a two-doubles-per-instruction prologue for the simplest counted
// float loop, and falls through to the scalar loop when a runtime check fails.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

_Thread_local bool gVectorUsed;
_Thread_local bool gNoVector;

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitVectorOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_VECTOR");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

#define VEC_MAX_LISTS 6u
#define VEC_MAX_INV   4u
#define VEC_MAX_OPS   32u
#define VEC_MAX_DEPTH 8u
#define VEC_MAX_OFF   12
#define VEC_MAX_STREAMS 6u
#define VEC_NO_BASE   0xffffu

enum { VS_LIST, VS_IDX, VS_INT, VS_INV, VS_VEC, VS_IREF };

typedef struct {
    uint8_t  kind;
    uint8_t  list;
    uint8_t  inv;
    uint16_t base;
    int64_t  k;
} VecSym;

enum { VO_LOAD, VO_ADD, VO_SUB, VO_MUL, VO_STORE };

typedef struct {
    uint8_t op;
    uint8_t dst;
    uint8_t list;
    uint8_t stream;
    int8_t  off;
    uint8_t a, b;
    bool    aInv, bInv;
} VecOp;

typedef struct {
    unsigned listCount;
    uint16_t listSlot[VEC_MAX_LISTS];
    bool     read[VEC_MAX_LISTS];
    unsigned streamCount;
    uint8_t  streamList[VEC_MAX_STREAMS];
    uint16_t streamBase[VEC_MAX_STREAMS];
    int      lo[VEC_MAX_STREAMS], hi[VEC_MAX_STREAMS];
    unsigned invCount;
    bool     invIsLocal[VEC_MAX_INV];
    uint16_t invSlot[VEC_MAX_INV];
    int64_t  invBits[VEC_MAX_INV];
    unsigned opCount;
    VecOp    ops[VEC_MAX_OPS];
    unsigned maxDepth;
    unsigned storeList;
    uint16_t storeBase;
    int      storeOff;
    uint16_t var, cur, end;
    int      failAt;
} VecPlan;

static bool vecListIndex(VecPlan *p, uint16_t slot, unsigned *out) {
    for (unsigned i = 0; i < p->listCount; i++) {
        if (p->listSlot[i] == slot) { *out = i; return true; }
    }
    if (p->listCount >= VEC_MAX_LISTS) return false;
    p->listSlot[p->listCount] = slot;
    p->read[p->listCount] = false;
    *out = p->listCount++;
    return true;
}

static bool vecStream(VecPlan *p, unsigned list, uint16_t base, int k,
                      unsigned *out) {
    unsigned i;
    for (i = 0; i < p->streamCount; i++) {
        if (p->streamList[i] == list && p->streamBase[i] == base) break;
    }
    if (i == p->streamCount) {
        if (p->streamCount >= VEC_MAX_STREAMS) return false;
        p->streamList[i] = (uint8_t)list;
        p->streamBase[i] = base;
        p->lo[i] = INT32_MAX;
        p->hi[i] = INT32_MIN;
        p->streamCount++;
    }
    if (k < p->lo[i]) p->lo[i] = k;
    if (k > p->hi[i]) p->hi[i] = k;
    *out = i;
    return true;
}

static bool vecIntBase(const Emit *e, const VecPlan *p, uint16_t slot) {
    if (slot > JIT_MAX_SLOTS || slot >= e->base + e->locals) return false;
    if (e->dynamicLocal[slot] || e->nullableLocal[slot]) return false;
    if (slot == p->var || slot == p->cur || slot == p->end) return false;
    return e->localKind[slot] == SLOT_INT;
}

static bool vecPushLocal(const Emit *e, VecPlan *p, VecSym *st, unsigned *d,
                         uint16_t slot) {
    if (*d >= VEC_MAX_DEPTH) return false;
    if (slot > JIT_MAX_SLOTS || slot >= e->base + e->locals) return false;
    if (e->dynamicLocal[slot] || e->nullableLocal[slot]) return false;
    if (slot == p->cur || slot == p->end) return false;
    VecSym s = { 0 };
    s.base = VEC_NO_BASE;
    if (slot == p->var) {
        s.kind = VS_IDX;
        s.k = 0;
    } else if (vecIntBase(e, p, slot)) {
        s.kind = VS_IREF;
        s.base = slot;
        s.k = 0;
    } else if (e->localKind[slot] == SLOT_LIST) {
        unsigned li;
        if (!vecListIndex(p, slot, &li)) return false;
        s.kind = VS_LIST;
        s.list = (uint8_t)li;
    } else if (e->localKind[slot] == SLOT_FLOAT) {
        unsigned i;
        for (i = 0; i < p->invCount; i++) {
            if (p->invIsLocal[i] && p->invSlot[i] == slot) break;
        }
        if (i == p->invCount) {
            if (p->invCount >= VEC_MAX_INV) return false;
            p->invIsLocal[i] = true;
            p->invSlot[i] = slot;
            p->invCount++;
        }
        s.kind = VS_INV;
        s.inv = (uint8_t)i;
    } else {
        return false;
    }
    st[(*d)++] = s;
    return true;
}

static bool vecMatch(const Emit *e, ObjFunction *fn, uint32_t off, VecPlan *p) {
    const Chunk *c = &fn->chunk;
    const uint8_t *code = c->code;
    if (off + 9u > (uint32_t)c->count) return false;
    int16_t jump = jaiReadI16(code + off + 1);
    p->var = jaiReadU16(code + off + 3);
    p->cur = jaiReadU16(code + off + 5);
    p->end = jaiReadU16(code + off + 7);
    if (p->var > JIT_MAX_SLOTS || p->cur > JIT_MAX_SLOTS ||
        p->end > JIT_MAX_SLOTS) {
        return false;
    }
    if (e->localKind[p->var] != SLOT_INT || e->localKind[p->cur] != SLOT_INT ||
        e->localKind[p->end] != SLOT_INT) {
        return false;
    }
    if (e->dynamicLocal[p->var] || e->dynamicLocal[p->cur] ||
        e->dynamicLocal[p->end]) {
        return false;
    }
    int32_t exitAt = (int32_t)off + 9 + jump;
    int32_t loopAt = exitAt - 3;
    if (loopAt <= (int32_t)off + 9 || exitAt > c->count) return false;
    if (code[loopAt] != OP_LOOP) return false;
    if (loopAt + 3 + jaiReadI16(code + loopAt + 1) != (int32_t)off) {
        return false;
    }

    VecSym st[VEC_MAX_DEPTH];
    unsigned d = 0;
    bool stored = false;
    p->listCount = p->invCount = p->opCount = p->streamCount = 0;
    p->maxDepth = 0;
    p->failAt = -1;
    for (int32_t at = (int32_t)off + 9; at < loopAt;) {
        int len = instructionLength(c, at);
        if (len <= 0 || stored) return false;
        uint8_t op = code[at];
        p->failAt = at;
        if (p->opCount >= VEC_MAX_OPS) return false;
        switch (op) {
        case OP_GET_LOCAL:
            if (len != 3) return false;
            if (!vecPushLocal(e, p, st, &d, jaiReadU16(code + at + 1))) {
                return false;
            }
            break;
        case OP_GET_LOCAL2:
            if (len != 5) return false;
            if (!vecPushLocal(e, p, st, &d, jaiReadU16(code + at + 1))) {
                return false;
            }
            if (!vecPushLocal(e, p, st, &d, jaiReadU16(code + at + 3))) {
                return false;
            }
            break;
        case OP_ADD_INT_CONST:
        case OP_SUB_INT_CONST: {
            if (len != 5 || d >= VEC_MAX_DEPTH) return false;
            uint16_t ks = jaiReadU16(code + at + 1);
            int64_t k = jaiReadI16(code + at + 3);
            if (op == OP_SUB_INT_CONST) k = -k;
            if (k < -VEC_MAX_OFF || k > VEC_MAX_OFF) return false;
            if (ks == p->var) {
                st[d].kind = VS_IDX;
                st[d].base = VEC_NO_BASE;
            } else if (vecIntBase(e, p, ks)) {
                st[d].kind = VS_IREF;
                st[d].base = ks;
            } else {
                return false;
            }
            st[d].k = k;
            d++;
            break;
        }
        case OP_INT:
            if (len != 3 || d >= VEC_MAX_DEPTH) return false;
            st[d].kind = VS_INT;
            st[d].k = jaiReadI16(code + at + 1);
            d++;
            break;
        case OP_CONST: {
            if (len != 4 || d >= VEC_MAX_DEPTH) return false;
            uint32_t idx = jaiReadU24(code + at + 1);
            if (idx >= (uint32_t)c->constants.count) return false;
            Value k = c->constants.data[idx];
            if (IS_INT(k)) {
                st[d].kind = VS_INT;
                st[d].k = AS_INT(k);
            } else if (IS_FLOAT(k)) {
                if (p->invCount >= VEC_MAX_INV) return false;
                double f = AS_FLOAT(k);
                int64_t bits;
                memcpy(&bits, &f, sizeof bits);
                unsigned i = p->invCount++;
                p->invIsLocal[i] = false;
                p->invBits[i] = bits;
                st[d].kind = VS_INV;
                st[d].inv = (uint8_t)i;
            } else {
                return false;
            }
            d++;
            break;
        }
        case OP_ADD:
        case OP_SUB:
        case OP_MUL: {
            if (d < 2) return false;
            VecSym *a = &st[d - 2], *b = &st[d - 1];
            bool aIx = a->kind == VS_IDX || a->kind == VS_IREF;
            bool bIx = b->kind == VS_IDX || b->kind == VS_IREF;
            if (op != OP_MUL && aIx && b->kind == VS_INT) {
                int64_t k;
                if (op == OP_ADD ? __builtin_add_overflow(a->k, b->k, &k)
                                 : __builtin_sub_overflow(a->k, b->k, &k)) {
                    return false;
                }
                if (k < -VEC_MAX_OFF || k > VEC_MAX_OFF) return false;
                a->k = k;
                d--;
                break;
            }
            if (op == OP_ADD && a->kind == VS_INT && bIx) {
                int64_t k;
                if (__builtin_add_overflow(a->k, b->k, &k)) return false;
                if (k < -VEC_MAX_OFF || k > VEC_MAX_OFF) return false;
                *a = *b;
                a->k = k;
                d--;
                break;
            }
            if (op == OP_ADD &&
                ((a->kind == VS_IDX && a->base == VEC_NO_BASE &&
                  b->kind == VS_IREF) ||
                 (a->kind == VS_IREF && b->kind == VS_IDX &&
                  b->base == VEC_NO_BASE))) {
                int64_t k = a->k + b->k;
                if (k < -VEC_MAX_OFF || k > VEC_MAX_OFF) return false;
                a->base = a->kind == VS_IREF ? a->base : b->base;
                a->kind = VS_IDX;
                a->k = k;
                d--;
                break;
            }
            if ((a->kind != VS_VEC && a->kind != VS_INV) ||
                (b->kind != VS_VEC && b->kind != VS_INV)) {
                return false;
            }
            VecOp *o = &p->ops[p->opCount++];
            o->op = op == OP_ADD ? VO_ADD : op == OP_SUB ? VO_SUB : VO_MUL;
            o->dst = (uint8_t)(d - 2);
            o->aInv = a->kind == VS_INV;
            o->a = o->aInv ? a->inv : (uint8_t)(d - 2);
            o->bInv = b->kind == VS_INV;
            o->b = o->bInv ? b->inv : (uint8_t)(d - 1);
            a->kind = VS_VEC;
            d--;
            break;
        }
        case OP_GET_INDEX: {
            if (d < 2) return false;
            VecSym *l = &st[d - 2], *ix = &st[d - 1];
            if (l->kind != VS_LIST || ix->kind != VS_IDX) return false;
            unsigned li = l->list;
            int k = (int)ix->k;
            unsigned si;
            if (!vecStream(p, li, ix->base, k, &si)) return false;
            VecOp *o = &p->ops[p->opCount++];
            o->op = VO_LOAD;
            o->dst = (uint8_t)(d - 2);
            o->list = (uint8_t)li;
            o->stream = (uint8_t)si;
            o->off = (int8_t)k;
            l->kind = VS_VEC;
            d--;
            break;
        }
        case OP_SET_INDEX: {
            if (d != 3 || at + len != loopAt) return false;
            VecSym *l = &st[0], *ix = &st[1], *v = &st[2];
            if (l->kind != VS_LIST || ix->kind != VS_IDX) return false;
            if (v->kind != VS_VEC && v->kind != VS_INV) return false;
            unsigned li = l->list;
            int k = (int)ix->k;
            unsigned si;
            if (!vecStream(p, li, ix->base, k, &si)) return false;
            VecOp *o = &p->ops[p->opCount++];
            o->op = VO_STORE;
            o->list = (uint8_t)li;
            o->stream = (uint8_t)si;
            o->off = (int8_t)k;
            o->aInv = v->kind == VS_INV;
            o->a = o->aInv ? v->inv : 2u;
            p->storeList = li;
            p->storeBase = ix->base;
            p->storeOff = k;
            stored = true;
            d = 0;
            break;
        }
        default:
            return false;
        }
        if (d > p->maxDepth) p->maxDepth = d;
        at += len;
    }
    p->failAt = -1;
    if (!stored) return false;
    for (unsigned i = 0; i < p->opCount; i++) {
        const VecOp *o = &p->ops[i];
        if (o->op != VO_LOAD) continue;
        if (o->list == p->storeList &&
            (o->off != p->storeOff ||
             p->streamBase[o->stream] != p->storeBase)) {
            return false;
        }
        if (o->list != p->storeList) p->read[o->list] = true;
    }
    return true;
}

static unsigned vecFreeX(const Emit *e, uint8_t *out) {
    static const uint8_t order[] = { 13, 14, 15, 16, 17, 0, 1, 2, 3, 4, 5,
                                     6, 7, 8, 11, 12 };
    unsigned n = 0;
    for (unsigned i = 0; i < sizeof order; i++) {
        unsigned r = order[i];
        bool taken = false;
        for (unsigned h = 0; h < e->hoistTaken && !taken; h++) {
            taken = e->hoistPool[h] == r;
        }
        for (unsigned s = 0; s < e->base + e->locals && s <= JIT_MAX_SLOTS &&
                             !taken; s++) {
            taken = e->slotXReg[s] == r;
        }
        if (!taken) out[n++] = (uint8_t)r;
    }
    return n;
}

static void vecPatch(Emit *e, unsigned at, unsigned cond, unsigned to) {
    if (at < e->count && to <= JIT_MAX_INSTS) {
        e->code[at] = jaiA64BCond(cond, (int32_t)(to - at));
    }
}

static void vecBody(Emit *e, const VecPlan *p, const uint8_t *dense,
                    unsigned U, unsigned nU, const unsigned *xP) {
#define VREG(pos, u) (16u + (unsigned)dense[(pos)] * U + (u))
    for (unsigned i = 0; i < p->opCount; i++) {
        const VecOp *o = &p->ops[i];
        for (unsigned u = 0; u < nU; u++) {
            int32_t at = 8 * o->off + 16 * (int32_t)u;
            unsigned ra = 0, rb = 0;
            if (o->op != VO_LOAD) ra = o->aInv ? 31u - o->a : VREG(o->a, u);
            if (o->op != VO_LOAD && o->op != VO_STORE)
                rb = o->bInv ? 31u - o->b : VREG(o->b, u);
            switch (o->op) {
            case VO_LOAD:
                emit(e, jaiA64LdurQ(VREG(o->dst, u), xP[o->stream], at));
                break;
            case VO_ADD:
                emit(e, jaiA64Fadd2D(VREG(o->dst, u), ra, rb));
                break;
            case VO_SUB:
                emit(e, jaiA64Fsub2D(VREG(o->dst, u), ra, rb));
                break;
            case VO_MUL:
                emit(e, jaiA64Fmul2D(VREG(o->dst, u), ra, rb));
                break;
            case VO_STORE:
                emit(e, jaiA64SturQ(ra, xP[o->stream], at));
                break;
            }
        }
    }
#undef VREG
}

void emitVectorHead(Emit *e, ObjFunction *fn, uint32_t off) {
    if (!jitVectorOn() || gNoVector || e->measuring || e->inlining ||
        e->failed) {
        return;
    }
    if (e->depth != 0 || e->valueDepth != 0) return;
    if (e->count > JIT_MAX_INSTS / 4u) return;
    VecPlan p;
    p.failAt = -1;
    if (!vecMatch(e, fn, off, &p)) {
        if (p.failAt > (int)off + 9 && getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s at %u: not vectorised, %s at %d\n",
                    jitFnLabel(fn), off,
                    jaiOpName((OpCode)fn->chunk.code[p.failAt]), p.failAt);
        }
        return;
    }

    uint8_t dense[VEC_MAX_DEPTH];
    unsigned nPos = 0;
    memset(dense, 0xff, sizeof dense);
    for (unsigned i = 0; i < p.opCount; i++) {
        const VecOp *o = &p.ops[i];
        if (o->op == VO_STORE || o->dst >= VEC_MAX_DEPTH) continue;
        if (dense[o->dst] == 0xff) dense[o->dst] = (uint8_t)nPos++;
    }
    unsigned U = 4;
    while (U > 0 && 16u + nPos * U > 32u - p.invCount) U /= 2;
    if (U == 0) return;
    unsigned lgG = U == 4 ? 3u : U == 2 ? 2u : 1u;

    uint8_t freeX[16];
    unsigned nFree = vecFreeX(e, freeX);
    bool anyBase = false, anyPlain = false;
    for (unsigned si = 0; si < p.streamCount; si++) {
        if (p.streamBase[si] != VEC_NO_BASE) anyBase = true;
        else anyPlain = true;
    }
    if (nFree < p.streamCount + 3u + (anyBase ? 1u : 0u)) return;
    const unsigned tA = JIT_SCRATCH_A, tB = JIT_SCRATCH_B;
    unsigned fi = 0;
    unsigned xC = freeX[fi++], xE = freeX[fi++], xN = freeX[fi++];
    unsigned xS = anyBase ? freeX[fi++] : 0u;
    unsigned xP[VEC_MAX_STREAMS];
    for (unsigned si = 0; si < p.streamCount; si++) xP[si] = freeX[fi++];

    unsigned skips[6 + 7 * VEC_MAX_STREAMS + VEC_MAX_LISTS];
    unsigned nSkip = 0;
#define VEC_SKIP(cond)                                                       \
    do {                                                                     \
        skips[nSkip] = e->count;                                             \
        skipCond[nSkip++] = (cond);                                          \
        emit(e, jaiA64BCond((cond), 0));                                     \
    } while (0)
    unsigned skipCond[sizeof skips / sizeof skips[0]];

    unsigned r = localIn(e, p.cur, xC);
    if (r != xC) emit(e, jaiA64MovX(xC, r));
    r = localIn(e, p.end, xE);
    if (r != xE) emit(e, jaiA64MovX(xE, r));

    emit(e, jaiA64SubsX(xN, xE, xC));
    VEC_SKIP(JAI_A64_VS);
    emit(e, jaiA64SubsXImm(31, xN, 2u));
    VEC_SKIP(JAI_A64_LT);
    {
        unsigned ro = 0;
        bool haveRo = false;
        for (unsigned l = 0; l < p.listCount; l++) {
            if (l == p.storeList || !p.read[l]) continue;
            if (!haveRo) {
                ro = localIn(e, p.listSlot[p.storeList], tA);
                haveRo = true;
            }
            unsigned rl = localIn(e, p.listSlot[l], tB);
            emit(e, jaiA64SubsXReg(31, ro, rl));
            VEC_SKIP(JAI_A64_EQ);
        }
    }
    if (anyPlain) {
        int minLo = 0;
        for (unsigned si = 0; si < p.streamCount; si++) {
            if (p.streamBase[si] == VEC_NO_BASE && p.lo[si] < minLo) {
                minLo = p.lo[si];
            }
        }
        emit(e, jaiA64SubsXImm(31, xC, (unsigned)(-minLo)));
        VEC_SKIP(JAI_A64_LT);
    }
    if (anyBase) {
        uint16_t seen[VEC_MAX_STREAMS];
        unsigned nSeen = 0;
        for (unsigned v = 0; v < 2u + p.streamCount; v++) {
            unsigned rv;
            if (v == 0) {
                rv = xC;
            } else if (v == 1) {
                rv = xE;
            } else {
                uint16_t b = p.streamBase[v - 2u];
                bool dup = b == VEC_NO_BASE;
                for (unsigned i = 0; i < nSeen && !dup; i++) dup = seen[i] == b;
                if (dup) continue;
                seen[nSeen++] = b;
                rv = localIn(e, b, tA);
            }
            emit(e, jaiA64AsrX(tB, rv, 62));
            emit(e, jaiA64AddXImm(tB, tB, 1));
            emit(e, jaiA64SubsXImm(31, tB, 2u));
            VEC_SKIP(JAI_A64_HS);
        }
    }

    for (unsigned si = 0; si < p.streamCount; si++) {
        unsigned rl = localIn(e, p.listSlot[p.streamList[si]], tA);
        emit(e, jaiA64LdrByte(tB, rl, (unsigned)offsetof(ObjList, stg)));
        emit(e, jaiA64SubsXImm(31, tB, LIST_STORE_F64));
        VEC_SKIP(JAI_A64_NE);
        emit(e, jaiA64LdrW(tB, rl, (unsigned)offsetof(ObjList, count)));
        if (p.hi[si] > 0) {
            emit(e, jaiA64SubXImm(tB, tB, (unsigned)p.hi[si]));
        } else if (p.hi[si] < 0) {
            emit(e, jaiA64AddXImm(tB, tB, (unsigned)(-p.hi[si])));
        }
        emit(e, jaiA64LdrX(xP[si], rl, (unsigned)offsetof(ObjList, items)));
        if (p.streamBase[si] == VEC_NO_BASE) {
            emit(e, jaiA64SubsXReg(31, xE, tB));
            VEC_SKIP(JAI_A64_GT);
            emit(e, jaiA64AddXLsl(xP[si], xP[si], xC, 3));
            continue;
        }
        unsigned rb = localIn(e, p.streamBase[si], tA);
        emit(e, jaiA64AddsX(xS, xE, rb));
        VEC_SKIP(JAI_A64_VS);
        emit(e, jaiA64SubsXReg(31, xS, tB));
        VEC_SKIP(JAI_A64_GT);
        emit(e, jaiA64AddsX(xS, xC, rb));
        VEC_SKIP(JAI_A64_VS);
        emit(e, jaiA64SubsXImm(31, xS,
                               p.lo[si] < 0 ? (unsigned)(-p.lo[si]) : 0u));
        VEC_SKIP(JAI_A64_LT);
        emit(e, jaiA64AddXLsl(xP[si], xP[si], xS, 3));
    }
    for (unsigned i = 0; i < p.invCount; i++) {
        unsigned vr = 31u - i;
        if (p.invIsLocal[i]) {
            unsigned ri = localIn(e, p.invSlot[i], tA);
            emit(e, jaiA64Dup2DX(vr, ri));
        } else {
            emitConst64(e, tA, p.invBits[i]);
            emit(e, jaiA64Dup2DX(vr, tA));
        }
    }

    emit(e, jaiA64LsrX(xN, xN, lgG));
    unsigned noGroup = e->count;
    emit(e, jaiA64CbzX(xN, 0));
    emit(e, jaiA64AddXLsl(xC, xC, xN, lgG));

    unsigned top = e->count;
    vecBody(e, &p, dense, U, U, xP);
    for (unsigned si = 0; si < p.streamCount; si++) {
        emit(e, jaiA64AddXImm(xP[si], xP[si], 16u * U));
    }
    emit(e, jaiA64SubsXImm(xN, xN, 1));
    emit(e, jaiA64BCond(JAI_A64_NE, (int32_t)top - (int32_t)e->count));
    if (noGroup < e->count) {
        e->code[noGroup] = jaiA64CbzX(xN, (int32_t)(e->count - noGroup));
    }

    if (U > 1) {
        emit(e, jaiA64SubX(xN, xE, xC));
        emit(e, jaiA64LsrX(xN, xN, 1));
        emit(e, jaiA64SubsXImm(31, xN, 0));
        unsigned none = e->count;
        emit(e, jaiA64BCond(JAI_A64_EQ, 0));
        emit(e, jaiA64AddXLsl(xC, xC, xN, 1));
        unsigned pairTop = e->count;
        vecBody(e, &p, dense, U, 1, xP);
        for (unsigned si = 0; si < p.streamCount; si++) {
            emit(e, jaiA64AddXImm(xP[si], xP[si], 16u));
        }
        emit(e, jaiA64SubsXImm(xN, xN, 1));
        emit(e, jaiA64BCond(JAI_A64_NE,
                            (int32_t)pairTop - (int32_t)e->count));
        vecPatch(e, none, JAI_A64_EQ, e->count);
    }

    emit(e, jaiA64MovX(tA, xC));
    emit(e, jaiA64SubXImm(tB, xC, 1));
    localOut(e, p.cur, tA);
    localOut(e, p.var, tB);
    {
        unsigned ro = localIn(e, p.listSlot[p.storeList], tB);
        emit(e, jaiA64LdrW(tA, ro, (unsigned)offsetof(ObjList, version)));
        emit(e, jaiA64AddXImm(tA, tA, 1));
        emit(e, jaiA64StrW(tA, ro, (unsigned)offsetof(ObjList, version)));
    }
    for (unsigned i = 0; i < nSkip; i++) {
        vecPatch(e, skips[i], skipCond[i], e->count);
    }
#undef VEC_SKIP
    gVectorUsed = true;
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s %s at %u: vectorised %u lists, %u streams "
                "x %u lanes\n", e->osr ? "osr" : "func", jitFnLabel(fn), off,
                p.listCount, p.streamCount, 2u * U);
    }
}

#else
void emitVectorHead(Emit *e, ObjFunction *fn, uint32_t off) {
    (void)e; (void)fn; (void)off;
}
#endif
