/* jit_depth.c -- the verifier's stack-depth table for a chunk, computed once per
 * function and kept until the function is freed. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

typedef struct {
    const ObjFunction *fn;
    int               *depth;
} DepthMemo;

#define DEPTH_TOMB ((const ObjFunction *)(uintptr_t)1)
#define DEPTH_NONE ((int *)(uintptr_t)1)

static _Thread_local DepthMemo *sDepthMemo;
static _Thread_local size_t     sDepthCap;
static _Thread_local size_t     sDepthUsed;
static _Thread_local size_t     sDepthLive;

static bool depthMemoOn(void) {
    return true;
}

static size_t depthHash(const ObjFunction *fn, size_t mask) {
    uint64_t h = ((uint64_t)(uintptr_t)fn >> 4) * 0x9E3779B97F4A7C15ull;
    return (size_t)(h >> 24) & mask;
}

static bool depthMemoGrow(void) {
    size_t cap = sDepthCap == 0 ? 256 : sDepthCap * 2;
    if (sDepthCap != 0 && sDepthLive * 4 < sDepthCap) cap = sDepthCap;
    DepthMemo *t = calloc(cap, sizeof *t);
    if (t == NULL) return false;
    for (size_t i = 0; i < sDepthCap; i++) {
        const ObjFunction *k = sDepthMemo[i].fn;
        if (k == NULL || k == DEPTH_TOMB) continue;
        size_t j = depthHash(k, cap - 1);
        while (t[j].fn != NULL) j = (j + 1) & (cap - 1);
        t[j] = sDepthMemo[i];
    }
    free(sDepthMemo);
    sDepthMemo = t;
    sDepthCap  = cap;
    sDepthUsed = sDepthLive;
    return true;
}

static DepthMemo *depthMemoFind(const ObjFunction *fn) {
    if (sDepthCap == 0) return NULL;
    size_t mask = sDepthCap - 1;
    for (size_t j = depthHash(fn, mask);; j = (j + 1) & mask) {
        if (sDepthMemo[j].fn == fn) return &sDepthMemo[j];
        if (sDepthMemo[j].fn == NULL) return NULL;
    }
}

void jaiJitForgetFunction(const ObjFunction *fn) {
    if (sDepthLive == 0) return;
    DepthMemo *m = depthMemoFind(fn);
    if (m == NULL) return;
    if (m->depth != DEPTH_NONE) free(m->depth);
    m->fn = DEPTH_TOMB;
    m->depth = NULL;
    sDepthLive--;
}

void jitDepthRelease(void) {
    for (size_t i = 0; i < sDepthCap; i++) {
        const ObjFunction *k = sDepthMemo[i].fn;
        if (k != NULL && k != DEPTH_TOMB && sDepthMemo[i].depth != DEPTH_NONE)
            free(sDepthMemo[i].depth);
    }
    free(sDepthMemo);
    sDepthMemo = NULL;
    sDepthCap = sDepthUsed = sDepthLive = 0;
}

void jitFree(int *map, int64_t *depths, int *chunkDepth, int count) {
    JAI_FREE_ARRAY(int, map, count);
    JAI_FREE_ARRAY(int64_t, depths, count);
    if (!depthMemoOn()) JAI_FREE_ARRAY(int, chunkDepth, count);
}

int *chunkDepthTable(const ObjFunction *fn) {
    if (!depthMemoOn()) {
        int *d = JAI_ALLOC(int, fn->chunk.count + 1);
        if (d == NULL) return NULL;
        if (!jaiChunkStackDepths(fn, d)) {
            JAI_FREE_ARRAY(int, d, fn->chunk.count + 1);
            return NULL;
        }
        return d;
    }
    DepthMemo *m = depthMemoFind(fn);
    if (m != NULL) return m->depth == DEPTH_NONE ? NULL : m->depth;

    if ((sDepthUsed + 1) * 4 > sDepthCap * 3 && !depthMemoGrow()) return NULL;
    int *d = malloc(((size_t)fn->chunk.count + 1) * sizeof *d);
    if (d == NULL) return NULL;
    if (!jaiChunkStackDepths(fn, d)) { free(d); d = NULL; }

    size_t mask = sDepthCap - 1;
    size_t j = depthHash(fn, mask);
    while (sDepthMemo[j].fn != NULL && sDepthMemo[j].fn != DEPTH_TOMB) {
        j = (j + 1) & mask;
    }
    if (sDepthMemo[j].fn == NULL) sDepthUsed++;
    sDepthMemo[j].fn = fn;
    sDepthMemo[j].depth = d != NULL ? d : DEPTH_NONE;
    sDepthLive++;
    return d;
}

#else

void jaiJitForgetFunction(const ObjFunction *fn) { (void)fn; }

void jitDepthRelease(void) {}

#endif
