// Address waits and the shared Atomic, Mutex and Condition blocks that isolates pass by reference.
#ifndef JAI_ISOLATE_SYNC_H
#define JAI_ISOLATE_SYNC_H

#include "runtime/runtime.h"

#if defined(__aarch64__) || defined(__arm64__)
#define JAI_SPIN_PAUSE() __asm__ __volatile__("yield")
#elif defined(__x86_64__)
#define JAI_SPIN_PAUSE() __asm__ __volatile__("pause")
#else
#define JAI_SPIN_PAUSE() ((void)0)
#endif

typedef enum { JAI_WAIT_OK, JAI_WAIT_TIMEOUT, JAI_WAIT_CLOSED, JAI_WAIT_INTERRUPTED } JaiWait;

typedef struct {
    JaiShared       base;
    _Atomic int64_t bits;
    bool            isFloat;
} JaiSharedAtomic;

typedef struct {
    JaiShared        base;
    _Atomic uint32_t state;
} JaiSharedMutex;

typedef struct {
    JaiShared        base;
    _Atomic uint32_t seq;
} JaiSharedCond;

uint64_t jaiNowNs(void);
uint64_t jaiDeadlineAfterMs(int64_t ms);
void     jaiFutexWake(_Atomic uint32_t *addr, bool all);
JaiWait  jaiWaitSlice(_Atomic uint32_t *addr, uint32_t expect, uint64_t deadline);

JaiSharedAtomic *jaiSharedAtomicNew(Value initial);
JaiSharedMutex  *jaiSharedMutexNew(void);
JaiSharedCond   *jaiSharedCondNew(void);
bool    jaiSharedMutexTry(JaiSharedMutex *m);
JaiWait jaiSharedMutexLock(JaiSharedMutex *m, uint64_t deadline);
bool    jaiSharedMutexUnlock(JaiSharedMutex *m);
JaiWait jaiSharedCondWait(JaiSharedCond *c, JaiSharedMutex *m, uint64_t deadline);
void    jaiSharedCondNotify(JaiSharedCond *c, bool all);

#endif
