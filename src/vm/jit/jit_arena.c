// Code arena for the JIT: mapping, sealing and unsealing executable pages, and the default size.
#include "vm/jit/jit.h"

#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#  include <libkern/OSCacheControl.h>
#endif

bool jaiCodeArenaInit(JaiCodeArena *arena, size_t capacity) {
    memset(arena, 0, sizeof *arena);
    void *p = mmap(NULL, capacity, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return false;
    arena->code = (uint8_t *)p;
    arena->capacity = capacity;
    return true;
}

uint8_t *jaiCodeArenaWrite(JaiCodeArena *arena, const void *bytes,
                           size_t length) {
    if (arena->sealed || arena->used + length > arena->capacity) return NULL;
    uint8_t *at = arena->code + arena->used;
    memcpy(at, bytes, length);
    arena->used += length;
    return at;
}

static bool arenaWindowOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ARENA_WINDOW");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

static size_t pageFloor(size_t n) {
    long page = sysconf(_SC_PAGESIZE);
    size_t p = (page > 0) ? (size_t)page : 4096u;
    return n & ~(p - 1u);
}

bool jaiCodeArenaSeal(JaiCodeArena *arena) {
    if (arena->sealed) return true;
    size_t from = arenaWindowOn() ? arena->windowFrom : 0;
    if (from > arena->capacity) from = 0;
    if (mprotect(arena->code + from, arena->capacity - from,
                 PROT_READ | PROT_EXEC) != 0) {
        return false;
    }
    size_t dirty = (arenaWindowOn() && arena->dirtyFrom <= arena->used)
                       ? arena->dirtyFrom : 0;
    size_t length = arena->used - dirty;
    if (length > 0) {
#if defined(__APPLE__)
        sys_icache_invalidate(arena->code + dirty, length);
#elif defined(__GNUC__)
        __builtin___clear_cache((char *)arena->code + dirty,
                                (char *)arena->code + arena->used);
#endif
    }
    arena->sealed = true;
    return true;
}

bool jaiCodeArenaUnseal(JaiCodeArena *arena) {
    if (!arena->sealed) return true;
    // From the page holding `used`, so the last body's tail is unexecutable until the next seal.
    size_t from = arenaWindowOn() ? pageFloor(arena->used) : 0;
    if (mprotect(arena->code + from, arena->capacity - from,
                 PROT_READ | PROT_WRITE) != 0) {
        return false;
    }
    arena->windowFrom = from;
    arena->dirtyFrom  = arena->used;
    arena->sealed = false;
    return true;
}

void jaiCodeArenaFree(JaiCodeArena *arena) {
    if (arena->code != NULL) munmap(arena->code, arena->capacity);
    memset(arena, 0, sizeof *arena);
}

size_t jaiCodeArenaDefaultCapacity(void) {
    static size_t cached;
    if (cached == 0) {
        unsigned mb = 4u;
        const char *v = getenv("JAITHON_JIT_ARENA_MB");
        if (v != NULL) {
            long n = strtol(v, NULL, 10);
            if (n >= 1 && n <= 64) mb = (unsigned)n;
        }
        cached = (size_t)mb << 20;
    }
    return cached;
}

JaiCodeArena *jaiJitArena(void) {
    static JaiCodeArena arena;
    static bool tried;
    if (!tried) {
        tried = true;
        if (!jaiCodeArenaInit(&arena, jaiCodeArenaDefaultCapacity())) return NULL;
    }
    return arena.code != NULL ? &arena : NULL;
}
