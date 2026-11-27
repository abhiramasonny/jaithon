/* module_seed.c — serving seeded library modules in place of a cache entry. */

#include <stdlib.h>

#include "runtime/runtime.h"
#include "boot/seed.h"
#include "runtime/modules/module_internal.h"
#include "vm/bytecode/serialize.h"

/* A library module the seed carries -- std.math, std.str, std.json and the
 * rest of the compiler's own imports -- is served from the seed when its cache
 * misses, as long as the seed's image is exactly what a cache entry would
 * have to be: compiled from this source (the hash its header records) with
 * these flags. It is then a cache hit from a different store, and the
 * compiler does not have to be built to produce it.
 *
 * Those modules never had cache files: the warm below loaded them from the
 * seed inside the bootstrap window, so the ordinary door that compiles and
 * caches a module was never reached for them. Every run of a program that
 * imported std.math therefore built the whole front end -- 98 modules, 109.6M
 * instructions for `import std.math; print(math.PI)` against 18.6M for a hello
 * world -- to hand it std.math from the seed at the end. So did every run of
 * every program on jaicv, jaitensor, jainum or jaiframe.
 *
 * Front-end modules (lib/jaithon) are excluded: they must arrive as one set
 * with the compiler, see maybeWarmFor. When the seed does not match, the warm
 * happens exactly as before. `--no-cache` is left alone, and so is the entry
 * file, which is __main__ and not the module the seed compiled.
 * JAITHON_SEED_SERVES_LIBRARY=0 restores the warm.
 *
 * Serving one must not start a warm part-way through it -- the cycle
 * warmFrontEnd's comment describes, since the compiler imports these very
 * modules. Every import of a seeded module is seeded (`make
 * seed-closure-check`) and no lib/std module imports lib/jaithon, but an
 * import goes where the search path sends it, not to the seed: with std.math
 * edited and not yet reseeded, or std.str overridden on JAITHON_PATH, std.json
 * still matched, was served, and its own import of the other one needed the
 * compiler while std.json was half loaded. So the library is served as a
 * unit or not at all: see seedLibraryIntact. */
static bool seedServesLibrary(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_SEED_SERVES_LIBRARY");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached == 1;
}

/* Whether a seed image whose header is `head` (at least 32 bytes) is what
 * compiling a source hashing to `hash` with this run's flags would produce. */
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

/* The seed entry jaiSeedFind would answer `path` with, by index and without
 * inflating it: the first key that is a trailing component run of the path.
 * -1 when there is none. */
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

/* The dotted name a seed key is imported by: "std/math.jai" is std.math and
 * "std/x/mod.jai" is std.x. */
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

/* Paths and directories already judged, for the life of the process. */
typedef struct {
    char *key;
    bool  ok;
} SeedVerdict;

static JAI_VEC(SeedVerdict) sSeedFileVerdicts;
static JAI_VEC(SeedVerdict) sSeedDirVerdicts;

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

/* Whether the file at `path` is, byte for byte, the source of seed entry
 * `index`, and the entry the seed would serve it from. Reads the image's
 * header only: a program that imports std.math alone should not inflate
 * std.json to learn that it is current. */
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

/* Whether every seeded library module -- each seed entry outside
 * lib/jaithon -- is, imported by its dotted name from `dir`, a file the seed
 * carries unchanged, and the same holds from each directory those files are
 * in. Then a module served from the seed imports only modules that are served
 * from the seed too (or from a cache made of the same source), and nothing it
 * pulls in can need the compiler. One stale or shadowed member turns the
 * shortcut off for all of them, and the warm happens before the first one is
 * published, as it always did.
 *
 * Checked once per directory, and only once some program reaches a seeded
 * module that its cache does not have: three reads and three resolutions,
 * which the imports that follow find already memoised. */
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

    /* Every directory reached answers for a subset of what `dir` answers
     * for, so a success is theirs too; a failure is only `dir`'s. */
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

/* The seed's image for `path` when it may stand in for a cache entry of a
 * source hashing to `hash`, else NULL. */
const JaiSeedEntry *seedStandsInFor(const char *path, uint64_t hash) {
    const JaiRunOptions *opts = moduleOptions();
    if (!opts->useCache || !seedServesLibrary() || seedDisabled()) return NULL;
    const JaiSeedEntry *seeded = jaiSeedFind(path);
    if (seeded == NULL || isFrontEndKey(seeded->module)) return NULL;
    if (!seedHeaderMatches(seeded->image, seeded->length, hash)) return NULL;
    /* Judged already: the closure below need not read this file again. */
    if (verdictFind(sSeedFileVerdicts.data, sSeedFileVerdicts.count, path) == NULL)
        verdictNote(0, path, true);
    char dir[JAI_MAX_PATH];
    jaiPathDirname(dir, sizeof dir, path);
    if (!seedLibraryIntact(dir)) return NULL;
    return seeded;
}

/* seedStandsInFor, for a caller that has not read the source yet. */
bool seedStandsInForFile(const char *path) {
    if (!seedServesLibrary()) return false;
    size_t length = 0;
    char *text = jaiReadFile(path, &length);
    if (text == NULL) return false;
    uint64_t hash = jaiSourceHash(text, length);
    JAI_FREE_ARRAY(char, text, length + 1);
    return seedStandsInFor(path, hash) != NULL;
}
