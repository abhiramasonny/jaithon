// Bytecode interpreter: the run loop, GC safepoints, native re-entry and exception unwinding.
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>

#include "vm/vm.h"
#include "common/thread_stack.h"
#include "vm/vm_internal.h"
#include "vm/jit/jit.h"
#include "vm/trace/trace.h"

#include "vm/gc.h"
#include "vm/object/object.h"
#include "vm/table.h"
#include "runtime/runtime.h"


#define JAI_MAX_NESTED_RUN 128
#define JAI_RUN_STACK_CHECK_DEPTH 8


volatile sig_atomic_t jaiInterrupted;
static _Atomic uint32_t jaiInterruptEpoch;
_Atomic int32_t jaiLiveIsolates = 1;
static _Atomic int32_t sInterruptAcks;
static _Thread_local uint32_t sInterruptSeen;

void jaiInterruptRaise(void) {
    atomic_fetch_add(&jaiInterruptEpoch, 1);
    atomic_store(&sInterruptAcks, 0);
    jaiInterrupted = 1;
}

void jaiInterruptSync(void) { sInterruptSeen = atomic_load(&jaiInterruptEpoch); }

bool jaiInterruptTake(void) {
    if (jaiInterrupted != 1) return false;
    uint32_t epoch = atomic_load(&jaiInterruptEpoch);
    if (sInterruptSeen == epoch) return false;
    sInterruptSeen = epoch;
    if (atomic_fetch_add(&sInterruptAcks, 1) + 1 >= atomic_load(&jaiLiveIsolates)) {
        atomic_store(&sInterruptAcks, 0);
        jaiInterrupted = 0;
    }
    return true;
}

void jaiPushRoot(Value v)   { jaiGCPushRoot(v); }
void jaiPopRoot(void)       { jaiGCPopRoot(); }
void jaiPopRoots(int n)     { jaiGCPopRoots(n); }

#ifdef JAI_ALLOC_CENSUS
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
    if (JAI_UNLIKELY(jaiNoAlloc)) {
        if (JAI_UNLIKELY(jaiInterrupted == 1) && jaiInterruptTake())
            return jaiThrow(vm.cRuntimeError, "interrupted");
        return jaiGCNoAllocRaise();
    }
    if (JAI_UNLIKELY(jaiJitTickEdges <= 0) && jaiJitTickDue()) {
        if (vm.frameCount > 0) {
            CallFrame *top = &vm.frames[vm.frameCount - 1];
            if (!jaiJitSample(top->closure,
                              (uint32_t)(top->ip -
                                         top->closure->fn->chunk.code))) {
                return false;
            }
        }
    } else if (vm.frameCount > 0) {
        CallFrame *top = &vm.frames[vm.frameCount - 1];
        ObjFunction *f = top->closure->fn;
        if (f->osrHot) {
            uint32_t at = (uint32_t)(top->ip - f->chunk.code);
            JaiOsrForm *form = NULL;
            for (unsigned i = 0; i < f->osrCount; i++) {
                if (f->osrForms[i].top == at) { form = &f->osrForms[i]; break; }
            }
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
                    bool any = false;
                    for (unsigned i = 0; i < f->osrCount; i++) {
                        if (f->osrForms[i].declines < JAI_OSR_GIVE_UP) { any = true; break; }
                    }
                    f->osrHot = any;
                }
            }
        }
    }
    if (JAI_UNLIKELY(jaiInterrupted == 1) && jaiInterruptTake()) {
        return jaiThrow(vm.cRuntimeError, "interrupted");
    }
    jaiGCMaybeCollect();
    return true;
}

#ifdef JAI_OPCODE_STATS
uint64_t jaiOpCounts[OP_COUNT];
uint64_t jaiOpPairs[OP_COUNT][OP_COUNT];
uint8_t  jaiPrevOp;
#endif

#ifdef JAI_PROP_STATS
uint64_t jaiPropRecv[32];
#endif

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

bool jaiLazyEnumerateOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_LAZY_ENUMERATE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool formatViaUserStr(ObjModule *module, ObjString *name, int count,
                             uint32_t litmask) {
    Value strFn;
    if (module == NULL || !jaiTableGetInterned(&module->globals, name, &strFn)) {
        return true;
    }
    jaiGCPushRoot(strFn);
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

#include "vm/vm_dispatch.h"

static JaiRunResult runLoop(int baseFrameCount) {
#if JAI_COMPUTED_GOTO
#include "vm/vm_dispatch_table.inc"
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

    }

vmThrow: {
        if (!vm.hasException) {
            (void)jaiThrow(vm.cRuntimeError,
                           "internal error: failed operation raised nothing");
        }
        CallFrame *faulting = &vm.frames[vm.frameCount - 1];
        Chunk *chunk = frameChunk(faulting);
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

static JaiIsolate sMainIsolate;

void jaiIsolateInitFields(JaiIsolate *iso) {
    iso->jitTickEdges = INT32_MAX;
    iso->thunkFrame = -1;
    iso->jitThrowIp = -1;
    iso->shapeIdNext = 1;
}

bool jaiIsMainIsolate(void) { return jaiIsolate() == &sMainIsolate; }

__attribute__((constructor(102))) static void bindMainIsolate(void) {
    jaiIsoBindThread(&sMainIsolate.core);
    jaiIsolateInitFields(&sMainIsolate);
}

static _Thread_local uintptr_t sRunStackFloor;

static uintptr_t runStackFloor(void) {
    if (sRunStackFloor != 0) return sRunStackFloor;
    uintptr_t top;
    size_t    size;
    jaiThreadStack(&top, &size);
    if (top == 0 || size == 0 || size > top) {
        sRunStackFloor = 1;
        return 1;
    }
    size_t margin = size / 8;
    if (margin < 64u * 1024u) margin = 64u * 1024u;
    if (margin > 1024u * 1024u) margin = 1024u * 1024u;
    sRunStackFloor = (margin >= size) ? 1 : top - size + margin;
    return sRunStackFloor;
}

static JAI_NOINLINE bool runStackExhausted(void) {
    uintptr_t floor = runStackFloor();
    if (floor == 1) return sRunDepth >= JAI_MAX_NESTED_RUN;
    return (uintptr_t)__builtin_frame_address(0) < floor;
}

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
