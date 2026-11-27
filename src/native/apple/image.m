// The Apple image's side of native_image.h: forwards the core allocation, clock and parallel helpers through the core API table.

#ifdef JAI_NATIVE_SPLIT

#include "common/common.h"
#include "native/native_image.h"
#include "runtime/parallel.h"

static JaiNativeCoreApi gCore;

__attribute__((visibility("default")))
bool jaiNativeImageInit(const JaiNativeCoreApi *api) {
    if (api == NULL || api->abi != JAI_NATIVE_IMAGE_ABI ||
        api->size != (uint32_t)sizeof(JaiNativeCoreApi))
        return false;
    if (api->realloc == NULL || api->calloc == NULL ||
        api->clockMonotonic == NULL || api->parallelChunks == NULL)
        return false;
    gCore = *api;
    return true;
}

__attribute__((visibility("hidden")))
void *jaiRealloc(void *ptr, size_t oldSize, size_t newSize) {
    return gCore.realloc(ptr, oldSize, newSize);
}

__attribute__((visibility("hidden")))
void *jaiCalloc(size_t elemSize, size_t count) {
    return gCore.calloc(elemSize, count);
}

__attribute__((visibility("hidden")))
double jaiClockMonotonic(void) {
    return gCore.clockMonotonic();
}

__attribute__((visibility("hidden")))
void jaiParallelChunks(size_t count, size_t leastPerChunk,
                       void (*body)(void *context, size_t start, size_t end),
                       void *context) {
    gCore.parallelChunks(count, leastPerChunk, body, context);
}

#endif
