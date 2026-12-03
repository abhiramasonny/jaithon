// Serves seeded library modules in place of a cache entry.

#include <stdlib.h>

#include "runtime/runtime.h"
#include "boot/seed.h"
#include "runtime/modules/module_internal.h"
#include "vm/bytecode/serialize.h"

static bool seedServesLibrary(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_SEED_SERVES_LIBRARY");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached == 1;
}

static bool seedHeaderMatches(const uint8_t *head, size_t length, uint64_t hash) {
    uint64_t recorded = 0;
    if (!jaicRecordedHash(head, length, &recorded) || recorded != hash)
        return false;
    uint32_t flags = cacheFlagsFor(&moduleOptions()->codegen, true);
    return jaiCacheFlagsMatchBuffer(head, length, flags);
}

static bool isFrontEndKey(const char *key) {
    return strncmp(key, "jaithon/", 8) == 0;
}

static long seedIndexFor(const char *path) {
    size_t pathLen = strlen(path);
    for (size_t i = 0; i < jaiSeedCount(); i++) {
        const char *key = jaiSeedModuleAt(i);
        size_t keyLen = key != NULL ? strlen(key) : 0;
        if (keyLen == 0 || keyLen > pathLen) continue;
        const char *tail = path + (pathLen - keyLen);
        if (strcmp(tail, key) != 0) continue;
        if (tail != path && tail[-1] != '/') continue;
        return (long)i;
    }
    return -1;
}

static bool seedKeyDottedName(const char *key, char *out, size_t size) {
    size_t n = strlen(key);
    size_t ext = strlen(JAI_MODULE_EXT);
    size_t pkg = strlen("/" JAI_PACKAGE_FILE);
    if (n > pkg && strcmp(key + n - pkg, "/" JAI_PACKAGE_FILE) == 0) n -= pkg;
    else if (n > ext && strcmp(key + n - ext, JAI_MODULE_EXT) == 0) n -= ext;
    else return false;
    if (n + 1 > size) return false;
    for (size_t i = 0; i < n; i++) out[i] = key[i] == '/' ? '.' : key[i];
    out[n] = '\0';
    return true;
}

typedef struct {
    char *key;
    bool  ok;
} SeedVerdict;

static _Thread_local JAI_VEC(SeedVerdict) sSeedFileVerdicts;
static _Thread_local JAI_VEC(SeedVerdict) sSeedDirVerdicts;

static const SeedVerdict *verdictFind(const SeedVerdict *v, int count,
                                      const char *key) {
    for (int i = 0; i < count; i++)
        if (strcmp(v[i].key, key) == 0) return &v[i];
    return NULL;
}

static void verdictNote(int which, const char *key, bool ok) {
    SeedVerdict v = { jaiStrdup(key), ok };
    if (which == 0) JAI_VEC_PUSH(SeedVerdict, &sSeedFileVerdicts, v);
    else JAI_VEC_PUSH(SeedVerdict, &sSeedDirVerdicts, v);
}

static bool seedFileIntact(const char *path, size_t index) {
    if (seedIndexFor(path) != (long)index) return false;
    const SeedVerdict *known = verdictFind(sSeedFileVerdicts.data,
                                           sSeedFileVerdicts.count, path);
    if (known != NULL) return known->ok;
    bool ok = false;
    uint8_t head[32];
    if (jaiSeedPeekAt(index, head, sizeof head) == sizeof head) {
        size_t length = 0;
        char *text = jaiReadFile(path, &length);
        if (text != NULL) {
            ok = seedHeaderMatches(head, sizeof head, jaiSourceHash(text, length));
            JAI_FREE_ARRAY(char, text, length + 1);
        }
    }
    verdictNote(0, path, ok);
    return ok;
}

static bool seedLibraryIntact(const char *dir) {
    const SeedVerdict *known = verdictFind(sSeedDirVerdicts.data,
                                           sSeedDirVerdicts.count, dir);
    if (known != NULL) return known->ok;

    JAI_VEC(char *) pending;
    JAI_VEC_INIT(&pending);
    JAI_VEC(char *) seen;
    JAI_VEC_INIT(&seen);
    JAI_VEC_PUSH(char *, &pending, jaiStrdup(dir));
    JAI_VEC_PUSH(char *, &seen, jaiStrdup(dir));

    bool ok = jaiSeedCount() > 0;
    while (ok && pending.count > 0) {
        char *from = JAI_VEC_POP(&pending);
        for (size_t i = 0; ok && i < jaiSeedCount(); i++) {
            const char *key = jaiSeedModuleAt(i);
            if (key == NULL || isFrontEndKey(key)) continue;
            char name[JAI_MAX_PATH];
            char path[JAI_MAX_PATH];
            if (!seedKeyDottedName(key, name, sizeof name) ||
                !jaiResolveModulePathQuiet(name, from, path, sizeof path) ||
                !seedFileIntact(path, i)) {
                ok = false;
                break;
            }
            char next[JAI_MAX_PATH];
            jaiPathDirname(next, sizeof next, path);
            bool visited = false;
            for (int j = 0; j < seen.count && !visited; j++)
                visited = strcmp(seen.data[j], next) == 0;
            if (!visited) {
                JAI_VEC_PUSH(char *, &pending, jaiStrdup(next));
                JAI_VEC_PUSH(char *, &seen, jaiStrdup(next));
            }
        }
        JAI_FREE_ARRAY(char, from, strlen(from) + 1);
    }

    if (ok) {
        for (int j = 0; j < seen.count; j++)
            if (verdictFind(sSeedDirVerdicts.data, sSeedDirVerdicts.count,
                            seen.data[j]) == NULL)
                verdictNote(1, seen.data[j], true);
    } else {
        verdictNote(1, dir, false);
    }
    while (pending.count > 0) {
        char *left = JAI_VEC_POP(&pending);
        JAI_FREE_ARRAY(char, left, strlen(left) + 1);
    }
    for (int j = 0; j < seen.count; j++)
        JAI_FREE_ARRAY(char, seen.data[j], strlen(seen.data[j]) + 1);
    JAI_VEC_FREE(char *, &pending);
    JAI_VEC_FREE(char *, &seen);
    return ok;
}

const JaiSeedEntry *seedStandsInFor(const char *path, uint64_t hash) {
    const JaiRunOptions *opts = moduleOptions();
    if (!opts->useCache || !seedServesLibrary() || seedDisabled()) return NULL;
    const JaiSeedEntry *seeded = jaiSeedFind(path);
    if (seeded == NULL || isFrontEndKey(seeded->module)) return NULL;
    if (!seedHeaderMatches(seeded->image, seeded->length, hash)) return NULL;
    if (verdictFind(sSeedFileVerdicts.data, sSeedFileVerdicts.count, path) == NULL)
        verdictNote(0, path, true);
    char dir[JAI_MAX_PATH];
    jaiPathDirname(dir, sizeof dir, path);
    if (!seedLibraryIntact(dir)) return NULL;
    return seeded;
}

bool seedStandsInForFile(const char *path) {
    if (!seedServesLibrary()) return false;
    size_t length = 0;
    char *text = jaiReadFile(path, &length);
    if (text == NULL) return false;
    uint64_t hash = jaiSourceHash(text, length);
    JAI_FREE_ARRAY(char, text, length + 1);
    return seedStandsInFor(path, hash) != NULL;
}
