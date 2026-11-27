// Contract between the core binary and the Apple native images (gpu, gui, camera), including the core API table handed to each image.
#ifndef JAI_NATIVE_IMAGE_H
#define JAI_NATIVE_IMAGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define JAI_NATIVE_IMAGE_ABI 1u

typedef struct {
    uint32_t abi;
    uint32_t size;
    void  *(*realloc)(void *ptr, size_t oldSize, size_t newSize);
    void  *(*calloc)(size_t elemSize, size_t count);
    double (*clockMonotonic)(void);
    void   (*parallelChunks)(size_t count, size_t leastPerChunk,
                             void (*body)(void *context, size_t start, size_t end),
                             void *context);
} JaiNativeCoreApi;

typedef bool (*JaiNativeImageInitFn)(const JaiNativeCoreApi *api);
#define JAI_NATIVE_IMAGE_INIT "jaiNativeImageInit"
bool jaiNativeImageInit(const JaiNativeCoreApi *api);

void *jaiNativeBind(uint32_t index);

#endif
