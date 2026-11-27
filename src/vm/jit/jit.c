// Dispatch for the JIT tier: decides when a function or loop gets compiled and runs the sampling timer that drives it.
#include "vm/jit/jit.h"

#include "vm/vm.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/mman.h>

#if defined(__APPLE__)
#  include <libkern/OSCacheControl.h>
#endif

bool jaiJitEnabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *off = getenv("JAITHON_NO_JIT");
        cached = (off != NULL && off[0] != '\0' && strcmp(off, "0") != 0) ? 0 : 1;
    }
    return cached != 0;
}

static JaiCodeArena sArena;
static bool sArenaReady;

static bool arenaReady(void) {
    if (!sArenaReady) {
        if (!jaiCodeArenaInit(&sArena, jaiCodeArenaDefaultCapacity())) return false;
        sArenaReady = true;
    }
    return true;
}

static bool compileReturnNull(ObjFunction *fn) {
    if (fn->chunk.count != 1 || fn->chunk.code[0] != OP_RETURN_NULL) return false;
    /* An initializer's OP_RETURN_NULL returns self through the frame, so an empty init must not compile to return null. */
    if ((fn->flags & FN_INIT) != 0 ||
        (fn->name != NULL && fn->name == vm.strInit)) {
        return false;
    }
    if (!arenaReady() || sArena.sealed) return false;

#if defined(__aarch64__) || defined(__arm64__)
    const uint32_t code[] = { 0x52800000u, 0xd65f03c0u };
#elif defined(__x86_64__)
    const uint8_t code[] = { 0x31, 0xc0, 0xc3 };
#else
    return false;
#endif

    uint8_t *entry = jaiCodeArenaWrite(&sArena, code, sizeof code);
    if (entry == NULL) return false;
    if (!jaiCodeArenaSeal(&sArena)) return false;
    fn->jitCode = entry;
    fn->jitKind = 0;
    return true;
}

static bool compileAccessor(ObjFunction *fn) {
    const Chunk *c = &fn->chunk;
    if (c->count != 4) return false;
    if (c->code[0] != OP_GET_LOCAL || c->code[3] != OP_RETURN) return false;

    unsigned slot = (unsigned)c->code[1] | ((unsigned)c->code[2] << 8);
    if (slot == 0 || slot > 31) return false;
    if (!arenaReady() || sArena.sealed) return false;

#if defined(__aarch64__) || defined(__arm64__)
    uint32_t imm7 = (uint32_t)(slot * 2);
    const uint32_t code[] = {
        0xa9400000u | (imm7 << 15) | (10u << 10) | (0u << 5) | 9u,
        0xa9000000u | (10u << 10) | (0u << 5) | 9u,
        0xd65f03c0u,
    };

    uint8_t *entry = jaiCodeArenaWrite(&sArena, code, sizeof code);
    if (entry == NULL) return false;
    if (!jaiCodeArenaSeal(&sArena)) return false;
    fn->jitCode = entry;
    fn->jitKind = 1;
    return true;
#else
    (void)slot;
    return false;
#endif
}

typedef int (*JaiCompiledFn)(void);
typedef void (*JaiCompiledAccessor)(Value *slotBase);

JaiJitOutcome jaiJitEnter(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;

    if (fn->jitFunc != NULL) return jaiJitEnterFunc(closure, slotBase);

    if (fn->jitCode == NULL) {
        if (jaiJitCompileFunc(closure, slotBase)) {
            fn->jitFuncModuleVersion = fn->module->version;
            return jaiJitEnterFunc(closure, slotBase);
        }
        if (!compileReturnNull(fn) && !compileAccessor(fn)) {
            if (gJitColdDecline && jaiJitColdRetryOn() &&
                fn->jitColdRetries < JAI_JIT_COLD_RETRIES) {
                fn->jitColdRetries++;
                fn->entryCount = 0;
                return JAI_JIT_DECLINED;
            }
            if (++fn->jitAttempts >= 5) fn->jitRefused = true;
            else fn->entryCount = 0;
            return JAI_JIT_DECLINED;
        }
    }

    if (fn->jitKind == 1) {
        ((JaiCompiledAccessor)(uintptr_t)fn->jitCode)(slotBase);
    } else {
        (void)((JaiCompiledFn)(uintptr_t)fn->jitCode)();
        slotBase[0] = NULL_VAL;
    }

    vm.stackTop = slotBase + 1;
    return JAI_JIT_DONE;
}

extern volatile sig_atomic_t jaiInterrupted;

static void onTick(int signum) {
    (void)signum;
    if (jaiInterrupted == 0 || jaiInterrupted == 3) jaiInterrupted = 2;
}

uint32_t jaiJitThresholdOverride;

static void jaiJitReadThresholdOverride(void) {
    const char *v = getenv("JAITHON_JIT_THRESHOLD");
    if (v == NULL || v[0] == '\0') return;
    long n = strtol(v, NULL, 10);
    if (n > 0 && n < 100000) jaiJitThresholdOverride = (uint32_t)n;
}

static bool sSamplerStarted;
static bool sSamplerHandled;
static void armSamplerTimer(void);

void jaiJitStartSampling(void) {
    jaiJitReadThresholdOverride();
    jitLeanEntryInit();
    if (sSamplerStarted || !jaiJitEnabled()) return;
    sSamplerStarted = true;

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = onTick;
    sa.sa_flags = SA_RESTART;
    if (sigaction(SIGPROF, &sa, NULL) != 0) return;
    sSamplerHandled = true;
    armSamplerTimer();
}

void jaiJitAfterFork(void) {
    if (sSamplerHandled) armSamplerTimer();
}

int jaiWarmEdges;

void jaiJitMainStarted(void) {
    static int edges = -1;
    if (edges < 0) {
        const char *v = getenv("JAITHON_JIT_MAIN_EDGES");
        edges = v != NULL ? atoi(v) : 4096;
        if (edges < 0 || edges > (1 << 24)) edges = 4096;
    }
    if (edges == 0 || !sSamplerHandled) return;
    if (jaiInterrupted != 0 && jaiInterrupted != 3) return;
    jaiWarmEdges = edges;
    jaiInterrupted = 3;
}

static void armSamplerTimer(void) {
    struct itimerval it;
    it.it_interval.tv_sec = 0;
    {
        const char *rate = getenv("JAITHON_JIT_TICK_US");
        if (rate != NULL) {
            int us = atoi(rate);
            if (us >= 50 && us <= 100000) {
                it.it_interval.tv_usec = us;
                it.it_value = it.it_interval;
                (void)setitimer(ITIMER_PROF, &it, NULL);
                return;
            }
        }
    }
    it.it_interval.tv_usec = 1000;
    it.it_value = it.it_interval;
    (void)setitimer(ITIMER_PROF, &it, NULL);
}

#define JAI_JIT_HOT_TICKS 1

static bool jaiJitArmOnFirstTick(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("JAITHON_JIT_TICK_ARM");
        on = (e != NULL && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool jitOsrPromote(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_OSR_PROMOTE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static const ObjFunction *gOsrWantFn;
static uint32_t gOsrWantTop;

#if defined(__aarch64__) || defined(__arm64__)
int instructionLength(const Chunk *c, int off);
#endif

static uint32_t enclosingLoopTop(const Chunk *c, uint32_t top) {
#if !(defined(__aarch64__) || defined(__arm64__))
    (void)c; (void)top;
    return UINT32_MAX;
#else
    uint32_t innerEnd = 0;
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return UINT32_MAX;
        if (c->code[off] == OP_LOOP) {
            int16_t jump = jaiReadI16(c->code + off + 1);
            if ((uint32_t)((int32_t)(off + 3) + jump) == top) {
                innerEnd = (uint32_t)off;
            }
        }
        off += len;
    }
    if (innerEnd == 0) return UINT32_MAX;
    uint32_t best = UINT32_MAX;
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return UINT32_MAX;
        if (c->code[off] == OP_LOOP && (uint32_t)off > innerEnd) {
            int16_t jump = jaiReadI16(c->code + off + 1);
            int32_t to = (int32_t)(off + 3) + jump;
            if (to >= 0 && (uint32_t)to < top &&
                (best == UINT32_MAX || (uint32_t)to > best)) {
                best = (uint32_t)to;
            }
        }
        off += len;
    }
    return best;
#endif
}

void jaiJitWantEnclosing(const ObjFunction *fn, uint32_t top) {
    if (!jitOsrPromote()) return;
    uint32_t outer = enclosingLoopTop(&fn->chunk, top);
    if (outer == UINT32_MAX) return;
    for (unsigned i = 0; i < fn->osrCount; i++) {
        if (fn->osrForms[i].top == outer) return;
    }
    gOsrWantFn  = fn;
    gOsrWantTop = outer;
}

bool jaiJitOsrWanted(const ObjFunction *fn, uint32_t top) {
    if (gOsrWantFn == NULL || fn != gOsrWantFn || top != gOsrWantTop) {
        return false;
    }
    gOsrWantFn = NULL;
    return true;
}

bool jaiJitSample(ObjClosure *closure, uint32_t offset) {
    ObjFunction *fn = closure->fn;
    bool warm = jaiWarmEdges < 0;
    if (warm) jaiWarmEdges = 0;
    if (fn->tickCount >= JAI_JIT_HOT_TICKS || warm) {
        jaiJitWantEnclosing(fn, offset);
    }
    if (fn->tickCount < JAI_JIT_HOT_TICKS) {
        fn->tickCount++;
        if (fn->tickCount == JAI_JIT_HOT_TICKS && getenv("JAI_JIT_TRACE")) {
            fprintf(stderr, "[jit] hot: %s at offset %u\n",
                    jitFnLabel(fn), offset);
        }
        if (fn->tickCount < JAI_JIT_HOT_TICKS) return true;
        if (!jaiJitArmOnFirstTick()) return true;
    }
    if (fn->tickCount >= JAI_JIT_HOT_TICKS) {
        if (jaiJitEnterLoop(closure, offset)) return true;
        uint32_t resumeAt = 0;
        int outcome = jaiJitEnterOsr(closure, offset, &resumeAt);
        if (outcome == 2) return false;
        if (outcome == 1) {
            CallFrame *frame = &vm.frames[vm.frameCount - 1];
            frame->ip = fn->chunk.code + resumeAt;
        }
        return true;
    }
    return true;
}
