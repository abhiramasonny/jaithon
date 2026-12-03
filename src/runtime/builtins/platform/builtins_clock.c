// Raw monotonic nanosecond clock and an absolute-deadline sleep that finishes with a short spin.

#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <time.h>

#if defined(__APPLE__)
#  include <mach/mach_time.h>
#endif

#include "runtime/runtime.h"
#include "vm/gc.h"

#define SPIN_WINDOW_NS 100000

#if defined(__APPLE__)
static mach_timebase_info_data_t gTimebase;

static void loadTimebase(void) {
    if (gTimebase.denom == 0) mach_timebase_info(&gTimebase);
}

static int64_t monotonicNs(void) {
    loadTimebase();
    return (int64_t)((unsigned __int128)mach_absolute_time() * gTimebase.numer / gTimebase.denom);
}

static void napUntil(int64_t wakeNs) {
    loadTimebase();
    mach_wait_until((uint64_t)((unsigned __int128)wakeNs * gTimebase.denom / gTimebase.numer));
}
#else
static int64_t monotonicNs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void napUntil(int64_t wakeNs) {
    int64_t left = wakeNs - monotonicNs();
    if (left <= 0) return;
    struct timespec request = {(time_t)(left / 1000000000), (long)(left % 1000000000)};
    (void)nanosleep(&request, NULL);
}
#endif

static bool nMonotonicNs(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = INT_VAL(monotonicNs());
    return true;
}

static bool nSleepUntilNs(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t target;
    if (!jaiArgInt(args[0], 1, "time_sleep_until_ns", &target)) return false;
    jaiGCIdle(target - SPIN_WINDOW_NS - monotonicNs());
    for (;;) {
        int64_t left = target - monotonicNs();
        if (left <= 0) break;
        if (left > SPIN_WINDOW_NS) napUntil(target - SPIN_WINDOW_NS);
    }
    *out = INT_VAL(monotonicNs() - target);
    return true;
}

void jaiRegisterClockPrimitives(void) {
    if (vm.builtins == NULL) return;

    jaiDefineNative("__prim__.time_monotonic_ns", nMonotonicNs, 0, 0);
    jaiDefineNative("__prim__.time_sleep_until_ns", nSleepUntilNs, 1, 1);
}
