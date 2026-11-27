// Checks that jaiChunkReserveCaches allocates exactly the requested capacity and initialises slots like jaiChunkAddCache.
#include <stdio.h>
#include <stdlib.h>

#include "vm/bytecode/chunk.h"

bool jaiChunkCachesNow(Chunk *chunk);

static int failures = 0;

static void expect(int cond, const char *what) {
    if (!cond) { printf("FAIL: %s\n", what); failures++; }
}

int main(void) {
    Chunk chunk;

    setenv("JAITHON_LAZY_CACHES", "0", 1);

    jaiChunkInit(&chunk, -1);
    expect(jaiChunkReserveCaches(&chunk, 9), "reserve 9 succeeds");
    expect(chunk.cacheCount == 9, "cacheCount is 9");
    expect(chunk.cacheCapacity == 9, "cacheCapacity is exactly 9, not rounded");
    jaiChunkFree(&chunk);

    {
        Chunk grown, reserved;
        jaiChunkInit(&grown, -1);
        jaiChunkInit(&reserved, -1);
        for (int i = 0; i < 5; i++) (void)jaiChunkAddCache(&grown);
        expect(jaiChunkReserveCaches(&reserved, 5), "reserve 5 succeeds");
        expect(grown.cacheCount == reserved.cacheCount,
               "reserved and grown agree on cacheCount");
        int same = 1;
        for (int i = 0; i < 5; i++) {
            if (grown.caches[i].state != reserved.caches[i].state) same = 0;
            for (int w = 0; w < JAI_IC_WAYS; w++) {
                if (!IS_NULL(reserved.caches[i].cached[w])) same = 0;
            }
        }
        expect(same, "a reserved slot is initialised like an added one");
        jaiChunkFree(&grown);
        jaiChunkFree(&reserved);
    }

    jaiChunkInit(&chunk, -1);
    expect(jaiChunkReserveCaches(&chunk, 0), "reserve 0 succeeds");
    expect(chunk.cacheCount == 0, "cacheCount is 0");
    expect(chunk.caches == NULL, "no allocation for zero caches");
    jaiChunkFree(&chunk);

    jaiChunkInit(&chunk, -1);
    expect(!jaiChunkReserveCaches(&chunk, -1), "negative count refused");
    expect(!jaiChunkReserveCaches(&chunk, UINT16_MAX + 2),
           "over-range count refused");
    expect(jaiChunkReserveCaches(&chunk, 4), "reserve 4 succeeds");
    expect(!jaiChunkReserveCaches(&chunk, 4), "second reserve refused");
    jaiChunkFree(&chunk);

    {
        Chunk pending, eager;
        jaiChunkInit(&pending, -1);
        jaiChunkInit(&eager, -1);
        pending.cacheCount = 7;
        expect(jaiChunkReserveCaches(&eager, 7), "reserve 7 succeeds");
        expect(jaiChunkCachesNow(&pending), "a pending reservation materialises");
        expect(pending.cacheCapacity == 7, "materialised capacity is exactly 7");
        int same = pending.caches != NULL;
        for (int i = 0; same && i < 7; i++) {
            if (pending.caches[i].state != eager.caches[i].state ||
                pending.caches[i].obsBudget != eager.caches[i].obsBudget)
                same = 0;
            for (int w = 0; w < JAI_IC_WAYS; w++) {
                if (!IS_NULL(pending.caches[i].cached[w])) same = 0;
            }
        }
        expect(same, "a materialised slot is initialised like a reserved one");
        jaiChunkFree(&pending);
        jaiChunkFree(&eager);

        Chunk none;
        jaiChunkInit(&none, -1);
        expect(!jaiChunkCachesNow(&none), "no caches, nothing to materialise");
        expect(none.caches == NULL, "and nothing allocated");
        jaiChunkFree(&none);
    }

    printf("chunk_caches: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
