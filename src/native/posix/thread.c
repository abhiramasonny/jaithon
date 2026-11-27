// OS threads, mutexes, condition variables and atomics for std.thread on POSIX.
// Workers touch only raw buffers, never VM state, GC objects or raised errors.

#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include "native/native.h"

#include <errno.h>

#include <limits.h>
#include <pthread.h>
#include <unistd.h>

#if defined(__APPLE__)
#  include <sys/sysctl.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define JAI_ATOMIC_BUILTIN 1
#elif !defined(__STDC_NO_ATOMICS__)
#  include <stdatomic.h>
#  define JAI_ATOMIC_C11 1
#else
#  define JAI_ATOMIC_LOCKED 1
#endif

int jaiCpuCount(void) {
#if defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return n > (long)INT_MAX ? INT_MAX : (int)n;
#endif
#if defined(__APPLE__)
    int    count = 0;
    size_t size  = sizeof count;
    if (sysctlbyname("hw.logicalcpu", &count, &size, NULL, 0) == 0 && count > 0) {
        return count;
    }
#endif
    return 1;
}

struct JaiThread {
    pthread_t handle;
};

JaiThread *jaiThreadSpawn(void *(*fn)(void *), void *arg) {
    if (fn == NULL) return NULL;

    JaiThread *t = JAI_ALLOC(JaiThread, 1);
    if (pthread_create(&t->handle, NULL, fn, arg) != 0) {
        JAI_FREE(JaiThread, t);
        return NULL;
    }
    return t;
}

bool jaiThreadJoin(JaiThread *t, void **outResult) {
    if (outResult != NULL) *outResult = NULL;
    if (t == NULL) return false;

    void *result = NULL;
    int   err    = pthread_join(t->handle, &result);

    JAI_FREE(JaiThread, t);
    if (err != 0) return false;

    if (outResult != NULL) *outResult = result;
    return true;
}

void jaiThreadDetach(JaiThread *t) {
    if (t == NULL) return;
    pthread_detach(t->handle);
    JAI_FREE(JaiThread, t);
}

struct JaiMutex {
    pthread_mutex_t handle;
};

struct JaiCond {
    pthread_cond_t handle;
};

JaiMutex *jaiMutexNew(void) {
    JaiMutex *m = JAI_ALLOC(JaiMutex, 1);
    if (pthread_mutex_init(&m->handle, NULL) != 0) {
        JAI_FREE(JaiMutex, m);
        return NULL;
    }
    return m;
}

void jaiMutexFree(JaiMutex *m) {
    if (m == NULL) return;
    pthread_mutex_destroy(&m->handle);
    JAI_FREE(JaiMutex, m);
}

void jaiMutexLock(JaiMutex *m) {
    if (m == NULL) return;
    int err = pthread_mutex_lock(&m->handle);
    if (JAI_UNLIKELY(err != 0)) JAI_PANIC("mutex lock failed: %s", strerror(err));
}

bool jaiMutexTryLock(JaiMutex *m) {
    if (m == NULL) return false;
    int err = pthread_mutex_trylock(&m->handle);
    if (err == 0) return true;
    if (err == EBUSY) return false;
    JAI_PANIC("mutex trylock failed: %s", strerror(err));
}

void jaiMutexUnlock(JaiMutex *m) {
    if (m == NULL) return;
    int err = pthread_mutex_unlock(&m->handle);
    if (JAI_UNLIKELY(err != 0)) JAI_PANIC("mutex unlock failed: %s", strerror(err));
}

JaiCond *jaiCondNew(void) {
    JaiCond *c = JAI_ALLOC(JaiCond, 1);
    if (pthread_cond_init(&c->handle, NULL) != 0) {
        JAI_FREE(JaiCond, c);
        return NULL;
    }
    return c;
}

void jaiCondFree(JaiCond *c) {
    if (c == NULL) return;
    pthread_cond_destroy(&c->handle);
    JAI_FREE(JaiCond, c);
}

void jaiCondWait(JaiCond *c, JaiMutex *m) {
    if (c == NULL || m == NULL) return;
    int err = pthread_cond_wait(&c->handle, &m->handle);
    if (JAI_UNLIKELY(err != 0)) JAI_PANIC("condition wait failed: %s", strerror(err));
}

void jaiCondSignal(JaiCond *c) {
    if (c == NULL) return;
    pthread_cond_signal(&c->handle);
}

void jaiCondBroadcast(JaiCond *c) {
    if (c == NULL) return;
    pthread_cond_broadcast(&c->handle);
}

#if defined(JAI_ATOMIC_LOCKED)
static pthread_mutex_t gAtomicLock = PTHREAD_MUTEX_INITIALIZER;
#endif

int64_t jaiAtomicAddI64(volatile int64_t *p, int64_t delta) {
    if (p == NULL) return 0;

#if defined(JAI_ATOMIC_BUILTIN)
    return __atomic_fetch_add(p, delta, __ATOMIC_SEQ_CST);
#elif defined(JAI_ATOMIC_C11)
    return atomic_fetch_add((_Atomic int64_t *)(int64_t *)p, delta);
#else
    pthread_mutex_lock(&gAtomicLock);
    int64_t old = *p;
    *p = old + delta;
    pthread_mutex_unlock(&gAtomicLock);
    return old;
#endif
}

bool jaiAtomicCasI64(volatile int64_t *p, int64_t expect, int64_t desired) {
    if (p == NULL) return false;

#if defined(JAI_ATOMIC_BUILTIN)
    return __atomic_compare_exchange_n(p, &expect, desired, false, __ATOMIC_SEQ_CST,
                                       __ATOMIC_SEQ_CST);
#elif defined(JAI_ATOMIC_C11)
    return atomic_compare_exchange_strong((_Atomic int64_t *)(int64_t *)p, &expect,
                                          desired);
#else
    pthread_mutex_lock(&gAtomicLock);
    bool swapped = (*p == expect);
    if (swapped) *p = desired;
    pthread_mutex_unlock(&gAtomicLock);
    return swapped;
#endif
}
