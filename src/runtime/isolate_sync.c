// Cross-isolate blocking: address waits, and the shared Atomic, Mutex and Condition blocks built on them.

#include <errno.h>
#include <stdlib.h>
#include <time.h>
#if defined(__APPLE__)
#include <os/os_sync_wait_on_address.h>
#elif defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "runtime/isolate_sync.h"

#define WAIT_SLICE_NS 50000000ll

uint64_t jaiNowNs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t jaiDeadlineAfterMs(int64_t ms) {
    if (ms < 0) return 0;
    return jaiNowNs() + (uint64_t)ms * 1000000ull + 1;
}

static void jaiFutexWait(_Atomic uint32_t *addr, uint32_t expect, uint64_t timeoutNs) {
#if defined(__APPLE__)
    if (__builtin_available(macOS 14.4, *)) {
        if (timeoutNs == 0)
            (void)os_sync_wait_on_address((void *)addr, expect, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE);
        else
            (void)os_sync_wait_on_address_with_timeout((void *)addr, expect, 4,
                                                       OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                       OS_CLOCK_MACH_ABSOLUTE_TIME, timeoutNs);
        return;
    }
    if (atomic_load(addr) != expect) return;
    struct timespec nap = { 0, 50000 };
    nanosleep(&nap, NULL);
#elif defined(__linux__)
    struct timespec ts, *tp = NULL;
    if (timeoutNs != 0) {
        ts.tv_sec = (time_t)(timeoutNs / 1000000000ull);
        ts.tv_nsec = (long)(timeoutNs % 1000000000ull);
        tp = &ts;
    }
    (void)syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expect, tp, NULL, 0);
#else
    (void)timeoutNs;
    if (atomic_load(addr) != expect) return;
    struct timespec nap = { 0, 50000 };
    nanosleep(&nap, NULL);
#endif
}

void jaiFutexWake(_Atomic uint32_t *addr, bool all) {
#if defined(__APPLE__)
    if (__builtin_available(macOS 14.4, *)) {
        if (all) (void)os_sync_wake_by_address_all((void *)addr, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
        else     (void)os_sync_wake_by_address_any((void *)addr, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
#elif defined(__linux__)
    (void)syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, all ? INT32_MAX : 1, NULL, NULL, 0);
#else
    (void)addr;
    (void)all;
#endif
}

JaiWait jaiWaitSlice(_Atomic uint32_t *addr, uint32_t expect, uint64_t deadline) {
    if (jaiInterruptTake()) return JAI_WAIT_INTERRUPTED;
    uint64_t slice = WAIT_SLICE_NS;
    if (deadline != 0) {
        uint64_t now = jaiNowNs();
        if (now >= deadline) return JAI_WAIT_TIMEOUT;
        if (deadline - now < slice) slice = deadline - now;
    }
    jaiFutexWait(addr, expect, slice);
    return JAI_WAIT_OK;
}

static void freeBlock(JaiShared *s) { free(s); }

static void *newBlock(size_t size, uint32_t kind) {
    JaiShared *s = (JaiShared *)calloc(1, size);
    if (s == NULL) JAI_PANIC("out of memory creating a shared object");
    atomic_init(&s->refs, 1);
    s->kind = kind;
    s->destroy = freeBlock;
    return s;
}

JaiSharedAtomic *jaiSharedAtomicNew(Value initial) {
    JaiSharedAtomic *a = (JaiSharedAtomic *)newBlock(sizeof *a, JAI_SHARED_ATOMIC);
    a->isFloat = IS_FLOAT(initial);
    int64_t bits = 0;
    if (a->isFloat) memcpy(&bits, &initial.as.number, 8);
    else if (IS_INT(initial)) bits = AS_INT(initial);
    atomic_init(&a->bits, bits);
    return a;
}

JaiSharedMutex *jaiSharedMutexNew(void) {
    return (JaiSharedMutex *)newBlock(sizeof(JaiSharedMutex), JAI_SHARED_MUTEX);
}

JaiSharedCond *jaiSharedCondNew(void) {
    return (JaiSharedCond *)newBlock(sizeof(JaiSharedCond), JAI_SHARED_COND);
}

bool jaiSharedMutexTry(JaiSharedMutex *m) {
    uint32_t free0 = 0;
    return atomic_compare_exchange_strong(&m->state, &free0, 1);
}

JaiWait jaiSharedMutexLock(JaiSharedMutex *m, uint64_t deadline) {
    for (int spin = 0; spin < 200; spin++) {
        if (jaiSharedMutexTry(m)) return JAI_WAIT_OK;
        JAI_SPIN_PAUSE();
    }
    uint32_t c = atomic_exchange(&m->state, 2);
    while (c != 0) {
        JaiWait w = jaiWaitSlice(&m->state, 2, deadline);
        if (w != JAI_WAIT_OK) return w;
        c = atomic_exchange(&m->state, 2);
    }
    return JAI_WAIT_OK;
}

bool jaiSharedMutexUnlock(JaiSharedMutex *m) {
    uint32_t c = atomic_load(&m->state);
    if (c == 0) return false;
    if (atomic_exchange(&m->state, 0) == 2) jaiFutexWake(&m->state, false);
    return true;
}

JaiWait jaiSharedCondWait(JaiSharedCond *c, JaiSharedMutex *m, uint64_t deadline) {
    uint32_t seq = atomic_load(&c->seq);
    (void)jaiSharedMutexUnlock(m);
    JaiWait w = JAI_WAIT_OK;
    while (atomic_load(&c->seq) == seq) {
        w = jaiWaitSlice(&c->seq, seq, deadline);
        if (w != JAI_WAIT_OK) break;
    }
    JaiWait relock = jaiSharedMutexLock(m, 0);
    while (relock == JAI_WAIT_INTERRUPTED) relock = jaiSharedMutexLock(m, 0);
    return w;
}

void jaiSharedCondNotify(JaiSharedCond *c, bool all) {
    atomic_fetch_add(&c->seq, 1);
    jaiFutexWake(&c->seq, all);
}
