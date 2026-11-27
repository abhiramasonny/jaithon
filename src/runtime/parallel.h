/* Splits one flat loop across the idle cores, running it inline when the work is small. */
#ifndef JAI_PARALLEL_H
#define JAI_PARALLEL_H

#include <stddef.h>

void jaiParallelChunks(size_t count, size_t leastPerChunk,
                       void (*body)(void *context, size_t start, size_t end),
                       void *context);

#endif /* JAI_PARALLEL_H */
