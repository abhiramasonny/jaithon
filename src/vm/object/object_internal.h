// Helpers shared by the object_*.c files: pushObjRoot and sliceCount. Not for use outside this directory.
#ifndef JAI_OBJECT_INTERNAL_H
#define JAI_OBJECT_INTERNAL_H

#include "vm/object/object.h"
#include "vm/gc.h"

static inline void pushObjRoot(void *o) {
    jaiGCPushRoot(o != NULL ? OBJ_VAL(o) : NULL_VAL);
}

static inline int64_t sliceCount(int64_t n, int64_t *pStart,
                                 int64_t *pStop, int64_t *pStep) {
    int64_t start = *pStart;
    int64_t stop = *pStop;
    int64_t step = *pStep;

    if (n <= 0) {
        *pStart = 0;
        *pStop = 0;
        *pStep = step > 0 ? 1 : -1;
        return 0;
    }

    if (step == 1) {
        if (start < 0) start = start < -n ? 0 : start + n;
        else if (start > n) start = n;
        if (stop < 0) stop = stop < -n ? 0 : stop + n;
        else if (stop > n) stop = n;

        const int64_t count = stop > start ? stop - start : 0;
        *pStart = start;
        *pStop = stop;
        *pStep = 1;
        return count;
    }

    if (step == -1) {
        if (start < 0) start = start < -n ? -1 : start + n;
        else if (start >= n) start = n - 1;
        if (stop < 0) stop = stop < -n ? -1 : stop + n;
        else if (stop >= n) stop = n - 1;

        const int64_t count = start > stop ? start - stop : 0;
        *pStart = start;
        *pStop = stop;
        *pStep = -1;
        return count;
    }

    if (step > n) step = n;
    if (step < -n) step = -n;

    int64_t count;
    if (step > 0) {
        if (start < 0) start = start < -n ? 0 : start + n;
        else if (start > n) start = n;
        if (stop < 0) stop = stop < -n ? 0 : stop + n;
        else if (stop > n) stop = n;

        if (stop > start) {
            const uint64_t span = (uint64_t)(stop - start);
            const uint64_t stride = (uint64_t)step;
            count = (int64_t)(span / stride + (span % stride != 0));
        } else {
            count = 0;
        }
    } else {
        if (start < 0) start = start < -n ? -1 : start + n;
        else if (start >= n) start = n - 1;
        if (stop < 0) stop = stop < -n ? -1 : stop + n;
        else if (stop >= n) stop = n - 1;

        if (start > stop) {
            const uint64_t span = (uint64_t)(start - stop);
            const uint64_t stride = (uint64_t)(-step);
            count = (int64_t)(span / stride + (span % stride != 0));
        } else {
            count = 0;
        }
    }

    *pStart = start;
    *pStop = stop;
    *pStep = step;
    return count;
}

#endif
