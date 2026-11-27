/* jit_call_inline_loop.c -- inlining a callee whose body branches or loops, and
 * retiring a loop inline whose guards keep failing. */

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool gLoopInlineFailed;
const ObjFunction *gLoopInlineRefused[JIT_LOOP_REFUSED_MAX];
unsigned gLoopInlineRefusedCount;

/* A loop inline whose guards keep failing re-runs its whole call in the
 * interpreter each time, and the rest of the caller with it: a helper called
 * with lists of two storages in turn deoptimised on every other call through
 * the storage pin, 2.25x slower than not inlining it. Each loop inline the
 * function tier emits is remembered by caller and call offset; when one has
 * deoptimised LOOP_SITE_DEOPTS times its caller's form is retired and the
 * next call compiles it again with that callee behind a real call, where a
 * failing guard costs only the callee's own remainder. Not counted under
 * JAITHON_JIT_DEOPT_STRESS, which fails every guard on purpose and would
 * retire every inline it is there to test. JAITHON_JIT_INLINE_RETIRE=0 never
 * retires one. Keyed on raw pointers: a recycled ObjFunction can inherit a
 * stale entry, which at worst refuses one loop inline it did not need to. */
enum { LOOP_SITE_TABLE = 64, LOOP_SITE_DEOPTS = 64 };

typedef struct {
    const ObjFunction *fn;
    const ObjFunction *callee;
    uint32_t           ip;
    uint32_t           deopts;
    bool               refused;
} LoopInlineSite;

static LoopInlineSite sLoopSites[LOOP_SITE_TABLE];
static unsigned       sLoopSiteNext;

static bool jitInlineRetireOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_RETIRE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static void loopSiteRemember(const ObjFunction *fn, uint32_t ip,
                             const ObjFunction *callee) {
    for (unsigned i = 0; i < LOOP_SITE_TABLE; i++) {
        LoopInlineSite *s = &sLoopSites[i];
        if (s->fn == fn && s->ip == ip) {
            if (s->callee != callee) {
                s->callee = callee;
                s->deopts = 0;
                s->refused = false;
            }
            return;
        }
    }
    LoopInlineSite *s = &sLoopSites[sLoopSiteNext++ % LOOP_SITE_TABLE];
    s->fn = fn;
    s->callee = callee;
    s->ip = ip;
    s->deopts = 0;
    s->refused = false;
}

void jitLoopInlineSeedRefusals(const ObjFunction *fn) {
    gLoopInlineRefusedCount = 0;
    for (unsigned i = 0; i < LOOP_SITE_TABLE; i++) {
        const LoopInlineSite *s = &sLoopSites[i];
        if (s->fn != fn || !s->refused) continue;
        if (gLoopInlineRefusedCount >= JIT_LOOP_REFUSED_MAX) break;
        gLoopInlineRefused[gLoopInlineRefusedCount++] = s->callee;
    }
}

bool jitLoopInlineNoteDeopt(const ObjFunction *fn, int64_t ip) {
    if (!jitInlineRetireOn() || jitDeoptStressOn()) return false;
    for (unsigned i = 0; i < LOOP_SITE_TABLE; i++) {
        LoopInlineSite *s = &sLoopSites[i];
        if (s->fn != fn || (int64_t)s->ip != ip || s->refused) continue;
        if (++s->deopts < LOOP_SITE_DEOPTS) return false;
        s->refused = true;
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s: the loop inline of %s at %u deoptimised "
                    "%u times -- compiling it again without\n",
                    jitFnLabel(fn),
                    s->callee->name ? s->callee->name->chars : "<anon>",
                    s->ip, s->deopts);
        }
        return true;
    }
    return false;
}

static bool loopInlineRefused(const ObjFunction *fn) {
    if (gLoopInlineRefusedCount >= JIT_LOOP_REFUSED_MAX) return true;
    for (unsigned i = 0; i < gLoopInlineRefusedCount; i++) {
        if (gLoopInlineRefused[i] == fn) return true;
    }
    return false;
}
/* ------------------------------------------------------------------ */
/* Loop-bearing callees                                                */
/* ------------------------------------------------------------------ */

/* JAITHON_JIT_INLINE_LOOPS=0 keeps every callee with a branch or a loop in
 * it behind a real call, as before. */
static bool jitInlineLoopsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_LOOPS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_INLINE_STG_PIN=0: every element read inside a loop-bearing
 * inline dispatches on its list's storage, as a function-tier read does. */
static bool jitInlineStgPinOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_STG_PIN");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* Whether the callee's code writes `slot` anywhere (its own numbering). */
static bool calleeWritesSlot(const Chunk *c, unsigned slot) {
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return true;
        if (jitOpWritesSlot(c, off, slot)) return true;
        off += len;
    }
    return false;
}

/* Bounds on code growth: the arena is shared, and a full one changes which
 * tier compiles everything after it. A callee this small with a loop in it
 * is the shape the call overhead dominates (queens' `safe` is 78 bytes);
 * anything bigger pays its frame back over its own loop. */
#define JIT_INLINE_LOOP_MAX_CODE  160
#define JIT_INLINE_LOOP_MAX_SITES 4
/* A body that only branches (`and`/`or`, an early return) is a predicate of
 * a dozen instructions; it gets its own, larger allowance. */
#define JIT_INLINE_BRANCH_MAX_SITES 8
/* Highest home slot: the deopt stub's skip mask is one bit per local below
 * 64, and every per-slot table is JIT_MAX_SLOTS + 1 wide. */
#define JIT_INLINE_LOOP_MAX_SLOT  62u

/* The opcodes a loop-bearing body may hold. Nothing that stores to the heap
 * and nothing that calls: a guard anywhere in the body resumes at the
 * caller's OP_CALL and runs the whole call again in the interpreter, which
 * is sound only if the first, partial run left nothing behind -- and the
 * body's locals live in homes no root fill names, so nothing in it may
 * collect either (noteScratchClobber refuses any call that slips through).
 * Writes to its OWN locals are fine: they are renumbered into homes the
 * interpreter never sees. */
static bool inlinableLoopBody(ObjClosure *callee, unsigned argc, bool method,
                              unsigned *maxSlotOut, bool *loopsOut) {
    /* Slot 0 is the closure itself for a function, which nothing can read
     * through a home; for a method it is the receiver, bound like any
     * parameter. */
    unsigned lo = method ? 0u : 1u;
    const ObjFunction *cfn = callee->fn;
    const Chunk *c = &cfn->chunk;
    if (cfn->arity != argc || cfn->defaultCount != 0) return false;
    if (cfn->flags & (FN_VARIADIC | FN_KWREST | FN_INIT)) return false;
    if (cfn->upvalueCount != 0 || cfn->exceptionCount > 0) return false;
    if (c->count <= 0 || c->count > JIT_INLINE_LOOP_MAX_CODE) return false;
    if (c->code[c->count - 1] != OP_RETURN) return false;
    unsigned maxSlot = argc;
    bool branches = false;
    bool loops = false;
    unsigned natives = 0;     /* `float`/`int` read and not yet called */
    for (int off = 0; off < c->count;) {
        uint8_t op = c->code[off];
        int len = instructionLength(c, off);
        if (len <= 0 || off + len > c->count) return false;
        unsigned s1 = 0, s2 = 0;
        switch (op) {
        /* `float(i)` and `int(x)`, the two builtins the tier emits as one
         * instruction rather than a call, exactly as the straight-line
         * inliner admits them; the caller's module-version check retires
         * the binding (the callee's module is the caller's). */
        case OP_GET_GLOBAL: {
            Value nv;
            ObjNative *nat = globalNative(callee, jaiReadU24(c->code + off + 1),
                                          &nv);
            if (nat == NULL || nat->name == NULL) return false;
            if (strcmp(nat->name->chars, "float") != 0 &&
                strcmp(nat->name->chars, "int") != 0) {
                return false;
            }
            natives++;
            break;
        }
        case OP_CALL:
            if (c->code[off + 1] != 1 || natives == 0) return false;
            natives--;
            break;
        case OP_GET_LOCAL: case OP_SET_LOCAL: case OP_BIND:
        case OP_INC_LOCAL: case OP_ADD_INT_CONST: case OP_SUB_INT_CONST:
        case OP_MUL_INT_CONST: case OP_CMP_LOCAL_CONST_LT:
        case OP_ADD_BIND: case OP_SUB_BIND: case OP_MUL_BIND:
            s1 = jaiReadU16(c->code + off + 1);
            if (s1 < lo) return false;
            break;
        case OP_GET_LOCAL2: case OP_ADD_LOCALS:
            s1 = jaiReadU16(c->code + off + 1);
            s2 = jaiReadU16(c->code + off + 3);
            if (s1 < lo || s2 < lo) return false;
            break;
        case OP_JUMP_IF_CMP_LOCAL_K:
            s1 = jaiReadU16(c->code + off + 2);
            if (s1 < lo) return false;
            branches = true;
            break;
        /* A field READ: a load behind a guard, which re-runs the call. */
        case OP_GET_FIELD_LOCAL:
            s1 = jaiReadU16(c->code + off + 1);
            if (s1 < lo) return false;
            break;
        case OP_GET_FIELD:
            break;
        /* `for i in a..b`: the counter and the end are hidden LOCALS, not
         * an iterator on the stack, so they take homes like any other. */
        case OP_ITER_RANGE:
            s1 = jaiReadU16(c->code + off + 2);
            s2 = jaiReadU16(c->code + off + 4);
            if (s1 < lo || s2 < lo) return false;
            break;
        case OP_FOR_RANGE_BIND: {
            unsigned s3 = jaiReadU16(c->code + off + 7);
            s1 = jaiReadU16(c->code + off + 3);
            s2 = jaiReadU16(c->code + off + 5);
            if (s1 < lo || s2 < lo || s3 < lo) return false;
            if (s3 > maxSlot) maxSlot = s3;
            branches = true;
            break;
        }
        case OP_LOOP:
            loops = true;
            branches = true;
            break;
        case OP_JUMP: case OP_JUMP_IF_FALSE: case OP_JUMP_IF_TRUE:
        case OP_JUMP_IF_CMP_FALSE:
        /* `and` / `or`: the value stays on the stack across the branch,
         * which the join check already holds both edges to. */
        case OP_JUMP_IF_FALSE_KEEP: case OP_JUMP_IF_TRUE_KEEP:
            branches = true;
            break;
        case OP_NULL: case OP_IS: case OP_IS_NOT:
            break;
        case OP_GET_INDEX:
        case OP_CONST: case OP_INT: case OP_TRUE: case OP_FALSE:
        case OP_POP:
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
        case OP_ADD_WRAP: case OP_SUB_WRAP: case OP_MUL_WRAP:
        case OP_TYPE_GUARD:
        case OP_FLOORDIV: case OP_MOD: case OP_MOD_INT_CONST: case OP_NEG:
        case OP_BAND: case OP_BOR: case OP_BXOR:
        case OP_SHL: case OP_SHR: case OP_BNOT:
        case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
        case OP_NOT:
        case OP_RETURN:
            break;
        default:
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] loop inline of %s refused at %s\n",
                        cfn->name ? cfn->name->chars : "<anon>",
                        jaiOpName((OpCode)op));
            }
            return false;
        }
        if (s1 > maxSlot) maxSlot = s1;
        if (s2 > maxSlot) maxSlot = s2;
        off += len;
    }
    if (!branches) return false;
    *maxSlotOut = maxSlot;
    *loopsOut = loops;
    return true;
}

static void putU16(uint8_t *p, unsigned v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)(v >> 8);
}

/* The callee's code with every slot operand moved up by `hb`, so the
 * ordinary local arms address its homes. Offsets are unchanged. */
static uint8_t *renumberedCode(const Chunk *c, unsigned hb) {
    uint8_t *buf = (uint8_t *)malloc((size_t)c->count);
    if (buf == NULL) return NULL;
    memcpy(buf, c->code, (size_t)c->count);
    for (int off = 0; off < c->count;) {
        uint8_t op = c->code[off];
        int len = instructionLength(c, off);
        int ats[3] = { -1, -1, -1 };
        switch (op) {
        case OP_GET_LOCAL: case OP_SET_LOCAL: case OP_BIND:
        case OP_INC_LOCAL: case OP_ADD_INT_CONST: case OP_SUB_INT_CONST:
        case OP_MUL_INT_CONST: case OP_CMP_LOCAL_CONST_LT:
        case OP_ADD_BIND: case OP_SUB_BIND: case OP_MUL_BIND:
        case OP_GET_FIELD_LOCAL:
            ats[0] = off + 1; break;
        case OP_GET_LOCAL2: case OP_ADD_LOCALS:
            ats[0] = off + 1; ats[1] = off + 3; break;
        case OP_JUMP_IF_CMP_LOCAL_K:
            ats[0] = off + 2; break;
        case OP_ITER_RANGE:
            ats[0] = off + 2; ats[1] = off + 4; break;
        case OP_FOR_RANGE_BIND:
            ats[0] = off + 3; ats[1] = off + 5; ats[2] = off + 7; break;
        default: break;
        }
        for (int k = 0; k < 3; k++) {
            if (ats[k] < 0) continue;
            unsigned v = jaiReadU16(c->code + ats[k]) + hb;
            putU16(buf + ats[k], v);
            if (jaiReadU16(buf + ats[k]) != v) { free(buf); return NULL; }
        }
        off += len;
    }
    return buf;
}

/* Patches one branch word the way the final fixup pass does. */
static void patchBranch(Emit *e, const Fixup *f, int target) {
    int rel = target - f->instIndex;
    uint32_t word = e->code[f->instIndex];
    if ((word & 0xfc000000u) == 0x94000000u) {
        e->code[f->instIndex] = jaiA64Bl(rel);
    } else if (f->conditional && jaiA64IsCbz(word)) {
        e->code[f->instIndex] = jaiA64CbzRetarget(word, rel);
    } else if (f->conditional) {
        e->code[f->instIndex] = jaiA64BCond(word & 0xfu, rel);
    } else {
        e->code[f->instIndex] = jaiA64B(rel);
    }
}

/* An OP_RETURN of a loop-bearing inline: the result goes to the one entry
 * every return agrees on -- just above the callee and its arguments, which
 * stay on the stack for the guards' sake -- and all but the last branch to
 * the exit. Popped again afterwards, so the walk past it starts from the
 * callee's own empty stack, which is what the branch landing there holds. */
bool inlineLoopReturn(Emit *e, bool last) {
    if (e->depth < e->inlDepth + 1u ||
        !holdsRegister(e->stack[e->depth - 1]) ||
        (last && e->depth != e->inlDepth + 1u)) {
        e->whyNot = "an inlined loop returning with more than its result";
        return false;
    }
    SlotKind k = e->stack[e->depth - 1];
    uint32_t shape = e->stackShape[e->depth - 1];
    ObjClass *cls = e->stackClass[e->depth - 1];
    if (!e->inlRetSet) {
        e->inlRetSet = true;
        e->inlRetKind = k;
        e->inlRetShape = shape;
        e->inlRetClass = cls;
    } else if (k != e->inlRetKind || shape != e->inlRetShape ||
               cls != e->inlRetClass) {
        e->whyNot = "an inlined loop's returns disagree about the result";
        return false;
    }
    /* Every entry in its own X register, as a branch wants them. */
    fpSyncAll(e);
    settleAll(e);
    if (last) return true;
    /* Whatever else the body still holds (nothing, for every opcode the
     * whitelist admits today) is dead past a return, so the result can go
     * straight into the register the exit reads it from. */
    unsigned rres = valueXReg(e, e->valueDepth - 1);
    unsigned rexit = valueXReg(e, e->inlRetVi);
    if (rres != rexit) emit(e, jaiA64MovX(rexit, rres));
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = e->inlExitOff;
    e->fixups[e->fixupCount].conditional  = false;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, jaiA64B(0));
    /* The walk carries on from whatever branch lands on the next offset,
     * which holds the body's stack without this result. */
    unsigned r;
    return popValueRaw(e, &r, NULL);
}

/* Inlines a small body that branches and loops. Its locals are renumbered
 * into slots of the caller's frame above the interpreter's window (homes),
 * so the register planner gives them registers or frame slots as it does
 * the caller's own, and the walk uses the ordinary local arms. Its branches
 * resolve against its own offset map before the caller's fixups come back,
 * so the two numberings never meet in one table. */
bool inlineLoopCall(Emit *e, ObjFunction *caller, ObjClosure *callee,
                    unsigned argc, uint32_t callOff, bool method) {
    if (!jitInlineLoopsOn()) return false;
    if (e->osr || e->inlHomeLo == 0 || e->mapKernel) return false;
    ObjFunction *cfn = callee->fn;
    if (cfn == caller) return false;           /* recursion */
    if (loopInlineRefused(cfn)) return false;  /* failed once in this body */
    unsigned maxSlot = 0;
    bool loops = false;
    if (!inlinableLoopBody(callee, argc, method, &maxSlot, &loops)) {
        return false;
    }
    if (loops ? e->inlLoopCount >= JIT_INLINE_LOOP_MAX_SITES
              : e->inlBranchCount >= JIT_INLINE_BRANCH_MAX_SITES) {
        return false;
    }
    unsigned hb = e->inlHomeNext != 0 ? e->inlHomeNext : e->inlHomeLo;
    if (hb + maxSlot > JIT_INLINE_LOOP_MAX_SLOT) return false;
    unsigned need = hb + maxSlot + 1u;         /* one past the highest home */
    if (e->measuring) {
        if (need > e->base + e->locals) e->locals = need - e->base;
    } else if (need > e->base + e->locals) {
        return false;      /* the measuring pass did not inline this one */
    }
    if (e->depth < argc + 1u) return false;
    unsigned cidx = e->depth - argc - 1u;
    for (unsigned i = 0; i < argc; i++) {
        if (!holdsRegister(e->stack[cidx + 1u + i])) return false;
    }

    int count = cfn->chunk.count;
    uint8_t *code = renumberedCode(&cfn->chunk, hb);
    if (code == NULL) return false;
    int *cmap = (int *)malloc(sizeof(int) * (size_t)(count + 1));
    int64_t *cdepths = (int64_t *)malloc(sizeof(int64_t) * (size_t)(count + 1));
    uint8_t *cloop = (uint8_t *)calloc((size_t)count + 1u, 1);
    if (cmap == NULL || cdepths == NULL || cloop == NULL) {
        free(code); free(cmap); free(cdepths); free(cloop);
        return false;
    }
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] inlining loop %s\n",
                cfn->name ? cfn->name->chars : "<anon>");
    }
    for (int i = 0; i <= count; i++) { cmap[i] = -1; cdepths[i] = -1; }

    /* Loop nesting for the slot ranking, on top of the call site's own. */
    unsigned d0 = 0;
    if (e->loopDepth != NULL && callOff < e->loopDepthCount) {
        d0 = e->loopDepth[callOff];
    }
    for (int i = 0; i <= count; i++) cloop[i] = (uint8_t)d0;
    for (int off = 0; off < count;) {
        int len = instructionLength(&cfn->chunk, off);
        if (cfn->chunk.code[off] == OP_LOOP) {
            int top = off + 3 + jaiReadI16(cfn->chunk.code + off + 1);
            for (int x = top; x <= off && x >= 0; x++) {
                if (cloop[x] < 250) cloop[x]++;
            }
        }
        off += len;
    }

    /* Every entry in its own X register, so each argument can be copied
     * into its parameter's home and still stand where the guards need it. */
    fpSyncAll(e);
    settleAll(e);
    for (unsigned s = hb; s <= hb + maxSlot; s++) {
        e->localKind[s]     = SLOT_INT;
        e->localShape[s]    = 0;
        e->localClass[s]    = NULL;
        e->localTyped[s]    = false;
        e->localSeen[s]     = NULL_VAL;
        e->localElemDecl[s] = 0;
        e->localObjType[s]  = 0;
    }
    e->inlHomeNext  = need;
    if (loops) e->inlLoopCount++;
    else e->inlBranchCount++;

    e->inlining      = true;
    e->inlHomes      = true;
    e->inlShared     = false;
    e->inlDepth      = cidx + 1u + argc;
    e->inlPinned     = 0;
    e->inlValueBase  = e->valueDepth;
    e->inlIp         = callOff;
    e->inlClosureReg = -1;
    e->inlExitOff    = (uint32_t)count;
    e->inlRetSet     = false;
    e->inlRetVi      = e->valueDepth;   /* the result's value index */

    bool ok = true;
    unsigned vi = 0;
    for (unsigned idx = 0; idx < cidx + 1u + argc && ok; idx++) {
        if (!holdsRegister(e->stack[idx])) continue;
        unsigned v = vi++;
        if (idx < cidx || (idx == cidx && !method)) continue;
        unsigned slot = hb + (idx - cidx);
        if (!localInRange(e, slot) ||
            !adoptLocalKindSeen(e, slot, e->stack[idx], e->stackShape[idx],
                                e->stackClass[idx], e->stackSeen[idx])) {
            ok = false;
            break;
        }
        e->localElemDecl[slot] = e->stackElemDecl[idx];
        e->localObjType[slot]  = e->stackObjType[idx];
        localOut(e, slot, xHeldIn(e, v));
    }

    /* A list parameter the body never rebinds keeps its storage for the
     * whole inline -- nothing in it stores or calls -- so one check here
     * stands for every element read inside the loop. A miss re-runs the call
     * in the interpreter like any other guard in the body. */
    for (unsigned idx = cidx + 1u; ok && jitInlineStgPinOn() &&
                                   idx < cidx + 1u + argc; idx++) {
        unsigned slot = hb + (idx - cidx);
        e->homeStgPin[slot] = false;
        if (e->stack[idx] != SLOT_LIST || e->dynamicLocal[slot]) continue;
        Value seen = e->stackSeen[idx];
        if (!IS_LIST(seen) || AS_LIST(seen) == NULL) continue;
        if (calleeWritesSlot(&cfn->chunk, idx - cidx)) continue;
        uint8_t stg = AS_LIST(seen)->stg;
        unsigned r = localIn(e, slot, JIT_SCRATCH_C);
        emit(e, jaiA64LdrByte(JIT_SCRATCH_D, r, (unsigned)offsetof(ObjList, stg)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, stg));
        branchOnDeopt(e, JAI_A64_NE);
        e->homeStgPin[slot] = true;
        e->homeStg[slot] = stg;
    }
    if (e->failed) ok = false;

    /* The walk sees only its own fixups. The copy is sized here, after the
     * storage pins above have added one fixup each: sized before them, a
     * callee with two list parameters wrote past its end. */
    unsigned nCaller = e->fixupCount;
    Fixup *saved = (Fixup *)malloc(sizeof(Fixup) * (nCaller + 1u));
    if (saved == NULL) {
        ok = false;                /* the table is untouched; nothing to undo */
    } else {
        memcpy(saved, e->fixups, sizeof(Fixup) * nCaller);
        e->fixupCount = 0;
    }
    unsigned fp0 = e->fpCarryCount, he0 = e->homeEarlyCount;
    unsigned dc0 = e->deferCarryCount;
    int *savedMap = e->offsetToInst;
    int64_t *savedDepths = e->offsetToDepth;
    const uint8_t *savedLoop = e->loopDepth;
    unsigned savedLoopCount = e->loopDepthCount;
    uint32_t savedCurOffset = e->curOffset;
    unsigned savedInstDepth = e->instDepth;
    unsigned savedInstValue = e->instValueDepth;
    e->offsetToInst = cmap;
    e->offsetToDepth = cdepths;
    e->loopDepth = cloop;
    e->loopDepthCount = (unsigned)count + 1u;

    ObjFunction ffn = *cfn;
    ffn.chunk.code = code;
    /* The verifier behind the range facts' graph checks every slot operand
     * against the window; the homes are the window now. */
    ffn.maxSlots = (uint16_t)need;
    ObjClosure fcl = *callee;
    fcl.fn = &ffn;
    /* The range-fact cache keys on the function pointer, and `ffn` is a
     * stack copy whose address the next inline may reuse for another body. */
    jitRangeReset();
    if (ok) ok = compileBody(e, &fcl) && !e->failed;
    jitRangeReset();
    unsigned exitInst = e->count;
    if (ok) {
        cmap[count] = (int)exitInst;
        cdepths[count] = stackSignature(e);
    }

    /* Resolve this body's own branches; keep the sentinels for the end. */
    unsigned kept = 0;
    if (ok) {
        uint8_t *landed = (uint8_t *)calloc((size_t)count + 1u, 1);
        if (landed == NULL) ok = false;
        for (unsigned f = 0; ok && f < e->fixupCount; f++) {
            uint32_t t = e->fixups[f].targetOffset;
            if (t <= (uint32_t)count) landed[t] = 1;
        }
        for (unsigned i = fp0; ok && i < e->fpCarryCount; i++) {
            if (e->fpCarry[i] <= (uint32_t)count && landed[e->fpCarry[i]]) ok = false;
        }
        for (unsigned i = he0; ok && i < e->homeEarlyCount; i++) {
            if (e->homeEarly[i] <= (uint32_t)count && landed[e->homeEarly[i]]) ok = false;
        }
        for (unsigned i = dc0; ok && i < e->deferCarryCount; i++) {
            if (e->deferCarry[i] <= (uint32_t)count && landed[e->deferCarry[i]]) ok = false;
        }
        free(landed);
        if (!ok) e->whyNot = "a branch inside an inlined loop lands mid-expression";
        for (unsigned f = 0; ok && f < e->fixupCount; f++) {
            Fixup fx = e->fixups[f];
            if (fx.targetOffset > (uint32_t)count) {
                e->fixups[kept++] = fx;
                continue;
            }
            int target = cmap[fx.targetOffset];
            if (target < 0 ||
                (fx.depth >= 0 && cdepths[fx.targetOffset] != fx.depth)) {
                e->whyNot = "an inlined loop's branch has no consistent landing";
                ok = false;
                break;
            }
            patchBranch(e, &fx, target);
        }
        if (ok && nCaller + kept > JIT_MAX_FIXUPS) ok = false;
    }
    if (saved == NULL) {
        /* never swapped out */
    } else if (ok) {
        memmove(&e->fixups[nCaller], &e->fixups[0], sizeof(Fixup) * kept);
        memcpy(&e->fixups[0], saved, sizeof(Fixup) * nCaller);
        e->fixupCount = nCaller + kept;
    } else {
        /* The compile is abandoned; the caller's table only has to be whole
         * enough for nothing to read past it. */
        memcpy(&e->fixups[0], saved, sizeof(Fixup) * nCaller);
        e->fixupCount = nCaller;
    }
    e->fpCarryCount = fp0;
    e->homeEarlyCount = he0;
    e->deferCarryCount = dc0;
    e->offsetToInst = savedMap;
    e->offsetToDepth = savedDepths;
    e->loopDepth = savedLoop;
    e->loopDepthCount = savedLoopCount;
    e->curOffset = savedCurOffset;
    e->instDepth = savedInstDepth;
    e->instValueDepth = savedInstValue;
    /* The cache keys on the code pointer, which the next malloc may reuse
     * for a different body. */
    jitBranchTargetsReset();
    free(code); free(cmap); free(cdepths); free(cloop); free(saved);

    if (ok && (e->depth != e->inlDepth + 1u || !e->inlRetSet ||
               e->count != exitInst)) {
        e->whyNot = "an inlined loop ended without its result";
        ok = false;
    }
    if (!ok) {
        e->inlining = false;
        e->inlHomes = false;
        gInlineFailed = true;
        /* Retried without THIS callee rather than without every inline: a
         * body whose loop inline failed lost its straight-line inlines too,
         * and ran 3.4x slower than with no loop inlining at all. */
        gLoopInlineFailed = true;
        if (gLoopInlineRefusedCount < JIT_LOOP_REFUSED_MAX) {
            gLoopInlineRefused[gLoopInlineRefusedCount++] = cfn;
        }
        e->failed = true;
        return false;
    }

    unsigned rres;
    SlotKind kres;
    uint32_t rshape = e->stackShape[e->depth - 1];
    ObjClass *rcls = e->stackClass[e->depth - 1];
    if (!popValue(e, &rres, &kres)) { e->failed = true; return false; }
    while (e->depth > cidx) {
        if (holdsRegister(e->stack[e->depth - 1])) {
            unsigned r;
            if (!popValueRaw(e, &r, NULL)) { e->failed = true; return false; }
        } else {
            e->depth--;
        }
    }
    e->inlining = false;
    e->inlHomes = false;
    if (!pushValue(e, kres, rshape, rcls)) { e->failed = true; return false; }
    unsigned dst = pushReg(e) - 1;
    if (dst != rres) emit(e, jaiA64MovX(dst, rres));
    e->inlined = true;
    if (!e->measuring) loopSiteRemember(caller, callOff, cfn);
    return true;
}

#endif /* __aarch64__ || __arm64__ */
