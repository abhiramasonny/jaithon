// The calling thread's stack top and size, on macOS and Linux.
#ifndef JAI_THREAD_STACK_H
#define JAI_THREAD_STACK_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

static inline void jaiThreadStack(uintptr_t *top, size_t *size) {
#if defined(__APPLE__)
    pthread_t self = pthread_self();
    *top  = (uintptr_t)pthread_get_stackaddr_np(self);
    *size = pthread_get_stacksize_np(self);
#else
    pthread_attr_t attr;
    void *low = NULL;
    size_t sz = 0;
    *top = 0;
    *size = 0;
    if (pthread_getattr_np(pthread_self(), &attr) != 0) return;
    if (pthread_attr_getstack(&attr, &low, &sz) == 0 && low != NULL) {
        *top  = (uintptr_t)low + sz;
        *size = sz;
    }
    pthread_attr_destroy(&attr);
#endif
}

#endif
