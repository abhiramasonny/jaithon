/* vm.c — the bytecode interpreter (spec/BYTECODE.md).
 *
 * Three invariants hold everywhere below:
 *   1. ip/stackTop/slots/constants/frame are C locals throughout runLoop();
 *      SAVE_STATE()/LOAD_STATE() sync them with the VM around anything that
 *      can allocate, call, or throw -- the GC scans up to vm.stackTop, so a
 *      stale one is a collected live object, not just a slow path.
 *   2. Every re-entrant helper works off vm.stackTop, not the loop's local,
 *      and restores it after (plus whatever it pushed) -- this is what lets
 *      jaiCallValue and friends be called from native code at any depth.
 *   3. No setjmp/longjmp: a raise sets vm.pendingException and jumps to
 *      `vmThrow`, which walks handlers and frames explicitly.
 */
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>

#include "vm/vm.h"
#include "vm/vm_internal.h"
#include "vm/jit/jit.h"
#include "vm/trace/trace.h"

#include "vm/gc.h"
#include "vm/object/object.h"
#include "vm/table.h"
#include "runtime/runtime.h"

VM vm;

/* Nested runLoop() invocations, one per re-entry from native code. Each costs
 * C stack, so re-entry is bounded by the thread's real stack (runStackFloor):
 * compiled code calling interpreted code re-enters once per call, and a fixed
 * count let a recursion that alternates between the tiers fail long before
 * the interpreter's own frame limit. The count is the bound only on a thread
 * whose stack bounds are unknown. */
#define JAI_MAX_NESTED_RUN 128
/* Below this many nested runs the stack is not checked at all, which keeps
 * the thread-local read off the commonest, shallowest re-entries. runLoop's
 * frame is about 22 KB (its opcode buffers are inline: moving them out
 * changed the loop's shape, so its trained profile no longer applied and the
 * interpreter ran 5-13% slower), so this many fit with room to spare in the
 * smallest stack the margin below allows for, 512 KB. */
#define JAI_RUN_STACK_CHECK_DEPTH 8
int sRunDepth;

/* An exception suspended by a `finally` that was reached while unwinding.
 * OP_END_FINALLY resumes the unwind when this is nonzero. */
int sFinallyPending;

/* Frame index of the default-value thunk currently running, or -1. A thunk
 * shares its function record with the method it belongs to, so OP_RETURN has
 * to know not to apply the initializer's "return self" rule to it. Thunks
 * nest strictly, so one saved index is enough. */
int sThunkFrame = -1;

/* Set from SIGINT so a runaway program can be stopped at the LOOP safepoint. */
/* 0 = nothing, 1 = Ctrl-C, 2 = a sampling tick from the JIT's timer.
 *
 * One flag with three states rather than two flags, so a tick rides the back
 * edge's existing test instead of adding one. Measured: a new branch in OP_LOOP
 * costs 11% even when it is never taken. */
volatile sig_atomic_t jaiInterrupted;

/* ------------------------------------------------------------------ */
/* GC roots                                                             */
/* ------------------------------------------------------------------ */

void jaiPushRoot(Value v)   { jaiGCPushRoot(v); }
void jaiPopRoot(void)       { jaiGCPopRoot(); }
void jaiPopRoots(int n)     { jaiGCPopRoots(n); }

/* ------------------------------------------------------------------ */
/* Safepoint                                                            */
/* ------------------------------------------------------------------ */

/* The LOOP safepoint (spec/BYTECODE.md §10): the one place a long-running
 * program can be interrupted and the one place a collection is guaranteed to
 * be able to run. */
#ifdef JAI_ALLOC_CENSUS
/* Which OSR head was entered, and where its compiled form handed control back.
 * A form that resumes at a NESTED loop head is compiling only the prefix of its
 * body; the rest of every outer iteration then runs interpreted. */
#include <stdlib.h>
typedef struct { const char *fn; uint32_t top; uint32_t resume; uint64_t n; int outcome; } OsrTallyRow;

static OsrTallyRow jaiOsrRows[64];
static unsigned jaiOsrRowCount;
static void jaiOsrTallyReport(void) {
    for (unsigned i = 0; i < jaiOsrRowCount; i++)
        fprintf(stderr, "[osr] %s@%u outcome=%d resume=%u n=%llu\n",
                jaiOsrRows[i].fn, jaiOsrRows[i].top, jaiOsrRows[i].outcome,
                jaiOsrRows[i].resume, (unsigned long long)jaiOsrRows[i].n);
}
static void jaiOsrTally(const char *fn, uint32_t top, int outcome, uint32_t resume) {
    static bool armed = false;
    if (!armed) { armed = true; atexit(jaiOsrTallyReport); }
    for (unsigned i = 0; i < jaiOsrRowCount; i++)
        if (jaiOsrRows[i].top == top && jaiOsrRows[i].fn == fn &&
            jaiOsrRows[i].resume == resume && jaiOsrRows[i].outcome == outcome) {
            jaiOsrRows[i].n++; return;
        }
    if (jaiOsrRowCount < 64) {
        jaiOsrRows[jaiOsrRowCount].fn = fn;
        jaiOsrRows[jaiOsrRowCount].top = top;
        jaiOsrRows[jaiOsrRowCount].resume = resume;
        jaiOsrRows[jaiOsrRowCount].outcome = outcome;
        jaiOsrRows[jaiOsrRowCount].n = 1;
        jaiOsrRowCount++;
    }
}
#endif

/* True when `receiver` is an enum value and some variant of its enum has a
 * payload field called `name`. getPropertyInto finds such a field before any
 * method, so a builtin-method way cached under the enum's key would be wrong
 * for a value of that variant. */
static bool enumPayloadNamed(Value receiver, ObjString *name) {
    if (!IS_ENUM_VAL(receiver)) return false;
    const ObjEnum *type = AS_ENUM_VAL(receiver)->type;
    if (type == NULL || type->variants == NULL) return true;
    for (uint16_t v = 0; v < type->variantCount; v++) {
        const EnumVariant *var = &type->variants[v];
        if (var->fieldNames == NULL) continue;
        for (uint8_t i = 0; i < var->arity; i++) {
            if (var->fieldNames[i] == name ||
                jaiStringEquals(var->fieldNames[i], name))
                return true;
        }
    }
    return false;
}

static bool safepoint(void) {
    /* 3: the warm-up count after the program starts (jaiJitMainStarted). The
     * back edge that exhausts it is a tick, taken right here. */
    if (JAI_UNLIKELY(jaiInterrupted == 3) && --jaiWarmEdges <= 0) {
        jaiWarmEdges = -1;   /* tells jaiJitSample this tick is the warm-up's */
        jaiInterrupted = 2;
    }
    if (JAI_UNLIKELY(jaiInterrupted == 2)) {
        jaiInterrupted = 0;
        if (vm.frameCount > 0) {
            CallFrame *top = &vm.frames[vm.frameCount - 1];
            if (!jaiJitSample(top->closure,
                              (uint32_t)(top->ip -
                                         top->closure->fn->chunk.code))) {
                return false;   /* the compiled loop raised */
            }
        }
    } else if (vm.frameCount > 0) {
        /* A loop that already has a compiled form enters it here, on the back
         * edge, rather than waiting for the next timer tick.
         *
         * Waiting was the whole reason the compiled form did not matter. A
         * tick arrives at 4kHz and only counts when it lands on a back edge,
         * so a loop that runs a hundred iterations and exits is almost never
         * entered: matrix_mul's innermost body runs 1.7 million times and the
         * compiled form was entered fewer than twenty thousand. Reaching it
         * from the back edge instead costs one load and a compare on a path
         * that has no compiled form, measured at about 1% of the suite. */
        CallFrame *top = &vm.frames[vm.frameCount - 1];
        ObjFunction *f = top->closure->fn;
        if (f->osrHot) {
            uint32_t at = (uint32_t)(top->ip - f->chunk.code);
            JaiOsrForm *form = NULL;
            for (unsigned i = 0; i < f->osrCount; i++) {
                if (f->osrForms[i].top == at) { form = &f->osrForms[i]; break; }
            }
            /* Given up on per HEAD: a guard that keeps failing on one loop
             * says nothing about the other loops in the same body. */
            /* No form here yet, but a tick spent on a loop nested in this
             * one asked for it: compile it now, on this back edge, which is
             * the one moment the interpreter's state matches the head. */
            if (form == NULL && jaiJitOsrWanted(f, at)) {
                jaiJitWantEnclosing(f, at);
                uint32_t resumeAt = 0;
                int outcome = jaiJitEnterOsr(top->closure, at, &resumeAt);
                if (outcome == 2) return false;
                if (outcome == 1) top->ip = f->chunk.code + resumeAt;
            } else if (form != NULL && form->declines < JAI_OSR_GIVE_UP) {
                uint32_t resumeAt = 0;
                int outcome = jaiJitEnterOsr(top->closure, at, &resumeAt);
#ifdef JAI_ALLOC_CENSUS
                jaiOsrTally(f->name != NULL ? f->name->chars : "?", at,
                            outcome, resumeAt);
#endif
                if (outcome == 2) return false;
                if (outcome == 1) {
                    top->ip = f->chunk.code + resumeAt;
                    form->declines = 0;
                } else if (++form->declines >= JAI_OSR_GIVE_UP) {
                    /* Stop paying the back-edge check only once every head has
                     * been given up on. */
                    bool any = false;
                    for (unsigned i = 0; i < f->osrCount; i++) {
                        if (f->osrForms[i].declines < JAI_OSR_GIVE_UP) { any = true; break; }
                    }
                    f->osrHot = any;
                }
            }
        }
    }
    /* Only 1 is Ctrl-C. A tick that arrived while compiled code was running
     * leaves 2 here, and treating any non-zero value as an interrupt turned
     * every long compiled loop into a spurious RuntimeError. */
    if (JAI_UNLIKELY(jaiInterrupted == 1)) {
        jaiInterrupted = 0;
        return jaiThrow(vm.cRuntimeError, "interrupted");
    }
    jaiGCMaybeCollect();
    return true;
}

#ifdef JAI_OPCODE_STATS
uint64_t jaiOpCounts[OP_COUNT];
/* Successor pairs: jaiOpPairs[a][b] is how often opcode b was dispatched
 * immediately after a. Dumped as `pair A B count share` beside the per-opcode
 * rows, where share is B's fraction of everything that followed A.
 *
 * The per-opcode counts say which instructions are hot; only this says which
 * DISPATCH is predictable, which is the question VM_NEXT_HINT below exists to
 * answer and the five hint sites in this file were picked by hand without.
 *
 * MEASURED AND FOUND NOT TO MATTER, 2026-08-31, which is the useful part.
 * Checking parser.jai the census names a chain the `match` lowering walks
 * 1.35M times each at ~100% -- OP_ENUM_TAG -> OP_SWAP_POP ->
 * OP_MATCH_CONST_POP -> OP_POP -- plus OP_MATCH_TYPE_POP -> OP_GET_LOCAL
 * (1,354,485, 100%), OP_LIST_APPEND -> OP_LOOP (379,584, 100%) and
 * OP_IS -> OP_JUMP_IF_FALSE (332,845, 94.4%). Hinting all seven, about 7.7M
 * of the run's 43M dispatches, measured FLAT: ten iterations per arm in one
 * binary behind a runtime gate, 5.25/5.16/5.14 s against 5.26/5.15/5.16 s.
 *
 * So the interpreter is not branch-bound here. `runLoop` is 26.7% of a
 * sampling profile, and that is the opcodes doing their work, not the shared
 * indirect branch mispredicting. Do not spend another session on dispatch
 * threading without a measurement that contradicts this. */
uint64_t jaiOpPairs[OP_COUNT][OP_COUNT];
uint8_t  jaiPrevOp;
#endif

#ifdef JAI_PROP_STATS
uint64_t jaiPropRecv[32];
#endif

/* Word for word what `UNPACK 2 255` raises for `item`, because that is the
 * sequence this replaces and an optimisation may not change a message. */
static bool pairSplitFail(Value item) {
    if (!IS_LIST(item) && !IS_TUPLE(item)) {
        return jaiThrow(vm.cTypeError, "cannot destructure a '%s' value",
                        jaiTypeNameStatic(item));
    }
    const int available = IS_LIST(item) ? AS_LIST(item)->count
                                        : (int)AS_TUPLE(item)->count;
    return jaiThrow(vm.cValueError, "cannot unpack %d value%s into 2 targets",
                    available, available == 1 ? "" : "s");
}

/* See vm.h. Cached, as every switch on a hot path is: getenv is O(environ),
 * and a switch read per loop entry would let the shell's environment size
 * into the measurement it exists to make. */
bool jaiLazyEnumerateOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_LAZY_ENUMERATE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* The program rebound the global `str`, so OP_FORMAT owes its holes a call to
 * whatever that name means now — and owes it only to the holes: the literal
 * runs between them are source text the old lowering never converted, which is
 * what `litmask` records. Converts the top `count` stack slots in place; they
 * are re-addressed through vm.stackTop on every iteration because a call can
 * grow the value stack and move it. */
static bool formatViaUserStr(ObjModule *module, ObjString *name, int count,
                             uint32_t litmask) {
    Value strFn;
    if (module == NULL || !jaiTableGetInterned(&module->globals, name, &strFn)) {
        return true;                     /* vanished again; the builtin applies */
    }
    jaiGCPushRoot(strFn);                /* the call may rebind the name */
    for (int i = 0; i < count; i++) {
        if (litmask & (1u << i)) continue;
        Value arg = vm.stackTop[i - count];
        Value converted;
        if (!jaiCallValue(strFn, 1, &arg, &converted)) {
            jaiGCPopRoot();
            return false;
        }
        vm.stackTop[i - count] = converted;
    }
    jaiGCPopRoot();
    return true;
}

/* ------------------------------------------------------------------ */
/* The interpreter loop                                                 */
/* ------------------------------------------------------------------ */

#include "vm/vm_dispatch.h"

static JaiRunResult runLoop(int baseFrameCount) {
#if JAI_COMPUTED_GOTO
#include "vm/vm_dispatch_table.inc"
    /* A designated initialiser leaves a hole as NULL rather than failing to
     * compile, so the count is what catches an opcode added without a case. */
    _Static_assert(sizeof(jaiDispatchTable) / sizeof(jaiDispatchTable[0]) ==
                       OP_COUNT,
                   "dispatch table is out of sync with enum OpCode");
#endif

    CallFrame *frame;
    uint8_t *ip;
    uint8_t *instStart;
    Value *stackTop;
    Value *slots;
    Value *constants;
    Value retval = NULL_VAL;
    /* vm.countInstructions is written once, by the CLI, before anything runs.
     * Read from the struct it is an adrp, a load, a compare and a branch on
     * every single dispatch -- four of the fourteen instructions OP_NOP costs.
     * In a local it is a load off the frame and a cbnz. */
    const bool countInsts = vm.countInstructions;

    LOAD_STATE();

    VM_DISPATCH() {

#include "vm/vm_ops_stack.inc"

#include "vm/vm_ops_arith.inc"

#include "vm/vm_ops_fused.inc"

#include "vm/vm_ops_control.inc"

#include "vm/vm_ops_call.inc"

#include "vm/vm_ops_collection.inc"

#include "vm/vm_ops_object.inc"

#include "vm/vm_ops_except.inc"

#include "vm/vm_ops_match.inc"

#include "vm/vm_ops_module.inc"

#if !JAI_COMPUTED_GOTO
    default:
        SAVE_STATE();
        (void)jaiThrow(vm.cRuntimeError, "unknown opcode 0x%02x",
                       (unsigned)instStart[0]);
        goto vmThrow;
#endif

    }   /* VM_DISPATCH */

vmThrow: {
        if (!vm.hasException) {
            /* A helper failed without raising; make the failure visible rather
             * than resuming with a corrupt stack. */
            (void)jaiThrow(vm.cRuntimeError,
                           "internal error: failed operation raised nothing");
        }
        CallFrame *faulting = &vm.frames[vm.frameCount - 1];
        Chunk *chunk = frameChunk(faulting);
        /* An OSR form that exited with a raise inside a `try` names the
         * call's own offset; everything else throws from the faulting
         * instruction. */
        int64_t throwIp = jaiJitTakeThrowIp();
        ptrdiff_t at = throwIp >= 0 ? (ptrdiff_t)throwIp
                                    : instStart - chunk->code;
        if (at < 0 || at > chunk->count) at = 0;

        if (!unwindToHandler(baseFrameCount, (uint32_t)at)) {
            return JAI_RUN_RUNTIME_ERROR;
        }
        LOAD_STATE();
        VM_NEXT();
    }
}

/* The lowest address a run() may start at on this thread, or 1 when the
 * bounds are unknown. The margin left below it is for everything that is not
 * a re-entry -- natives, imports, the collector, raising the error itself --
 * an eighth of the stack, 64 KB to 1 MB. Like the tier's stackLimit, it is
 * read off the thread's own bounds rather than the first caller's sp. */
static _Thread_local uintptr_t sRunStackFloor;

static uintptr_t runStackFloor(void) {
    if (sRunStackFloor != 0) return sRunStackFloor;
#if defined(__APPLE__)
    pthread_t self = pthread_self();
    uintptr_t top  = (uintptr_t)pthread_get_stackaddr_np(self);
    size_t    size = pthread_get_stacksize_np(self);
    if (top == 0 || size == 0 || size > top) {
        sRunStackFloor = 1;
        return 1;
    }
    size_t margin = size / 8;
    if (margin < 64u * 1024u) margin = 64u * 1024u;
    if (margin > 1024u * 1024u) margin = 1024u * 1024u;
    sRunStackFloor = (margin >= size) ? 1 : top - size + margin;
#else
    sRunStackFloor = 1;
#endif
    return sRunStackFloor;
}

/* Whether this re-entry would leave too little stack below it. Kept out of
 * run(): reading a thread-local costs a call on Darwin, and run() is entered
 * once per compiled-to-interpreted call. */
static JAI_NOINLINE bool runStackExhausted(void) {
    uintptr_t floor = runStackFloor();
    if (floor == 1) return sRunDepth >= JAI_MAX_NESTED_RUN;
    return (uintptr_t)__builtin_frame_address(0) < floor;
}

/* The depth at which this re-entry is refused: 0 once the stack is
 * exhausted, otherwise never. A bound rather than a bool so that run()'s test
 * stays the single `>=` the trained profile was recorded against -- clang
 * hashes a condition's operators, and an `&&` or a bare call there dropped
 * run()'s counts. */
static inline int runReentryBound(void) {
    if (sRunDepth < JAI_RUN_STACK_CHECK_DEPTH) return INT_MAX;
    return runStackExhausted() ? 0 : INT_MAX;
}

JaiRunResult run(int baseFrameCount) {
    if (sRunDepth >= runReentryBound()) {
        (void)jaiThrow(vm.cRecursionError,
                       "maximum native re-entry depth exceeded (%d nested)",
                       sRunDepth);
        while (vm.frameCount > baseFrameCount) popFrameForUnwind();
        return JAI_RUN_RUNTIME_ERROR;
    }
    sRunDepth++;
    JaiRunResult result = runLoop(baseFrameCount);
    sRunDepth--;
    return result;
}
