/* module.c — module loading and the self-hosting bootstrap window.
 *
 * What turns a file into a running module lives here: the guarantee that a
 * module body runs exactly once, the .jaic cache handshake, and the bootstrap
 * window (sLoadingFrontEnd) that lets the self-hosted front end compile itself.
 *
 * Pieces this file used to hold moved out to siblings, because none of them
 * own the state described below:
 *
 *   - module_path.c: the search path (JAITHON_PATH, jaiModulePathAdd) and
 *     turning a dotted module name into a file on disk
 *     (jaiResolveModulePath, spec §8). Pure directory lookups and dotted-name
 *     syntax; it never reads sOptions, sLoadingFrontEnd, or the import stack.
 *   - module_cache.c: computing and probing .jaic header flags
 *     (cacheFlagsFor/cacheFlagsMatch), the JAITHON_TRACE_LOAD/JAITHON_NO_SEED
 *     env gates, and decoding a rejected .jaic header into a reason
 *     (jaicRejectionReason). Pure functions of their arguments, or of an env
 *     var read fresh each call.
 *   - module_methods.c: the native methods on module objects themselves
 *     (mod.get/.has/.members/.name/.path) — behaviour of an already-loaded
 *     module, not part of loading one, and sharing none of this file's
 *     private state.
 *   - module_seed.c: whether a seeded library module may stand in for a
 *     cache entry (seedStandsInFor, seedLibraryIntact).
 *   - module_selfhost.c: handing a file to lib/jaithon/compile and loading the
 *     image it returns. It enters the bootstrap window only through
 *     importCompilerInWindow.
 *   - module_run.c: the prelude and the entry-point protocol of §8.4
 *     (jaiRunFile, callMain).
 *   - module_check.c: `check` (jaiCheckFile) and jaiModuleNameFor.
 *
 * A handful of small helpers (importFailure, ensurePathReady, isRegularFile,
 * storeResolved, displayName, the module_cache.c functions above, and the
 * loader steps those siblings call) cross
 * those file boundaries in one direction or the other; module_internal.h is
 * where each is declared, private to this directory.
 *
 * What stayed is one cohesive state machine and is not split further. Two
 * facts shape it.
 *
 *   - A module is registered in vm.modules *before* its body runs, in the
 *     MOD_LOADING state. That is what makes a cycle detectable (E0801) instead
 *     of infinite, and it is why an importer caught in a cycle can observe a
 *     half-initialised module rather than a fresh empty one.
 *   - An import happens either before the machine is running (the prelude, the
 *     entry module) or from inside a live frame (OP_IMPORT). The first wants a
 *     diagnostic, the second a catchable ImportError. Every failure path here
 *     goes through one reporting helper that picks between them, so the E-code
 *     is the same either way.
 *
 * The bootstrap window adds a third fact, and it is why warmFrontEnd,
 * maybeWarmFor, loadModuleBody, jaiImportModule and importCompilerInWindow
 * stay together rather than being teased apart further:
 * sLoadingFrontEnd and sFrontEndWarmed are read and set across all of them,
 * and getting the order wrong is a two-sided deadlock hazard — see
 * warmFrontEnd's and maybeWarmFor's own comments for two ways that has
 * actually gone wrong (a cycle reported against std.math; two generations of
 * the compiler loaded into one process). Splitting this dispatch apart would
 * not make it easier to follow; it would just move the shared state into a
 * header where the ordering constraints are no longer visible in one place.
 */

#include <stdlib.h>

#include "runtime/runtime.h"
#include "boot/seed.h"
#include "runtime/modules/frontend.h"
#include "vm/jit/jit.h"
#include "vm/gc.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"
#include "vm/bytecode/serialize.h"

CodegenOptions jaiCodegenDefaults(void) {
    CodegenOptions opts;
    opts.optLevel = 2;
    opts.debugInfo = true;
    opts.stripAsserts = false;
    opts.emitTailCalls = true;
    return opts;
}

/* Enough to hold a legitimate package chain; a longer one is a runaway import
 * that would otherwise recurse the C stack (each level nests a VM run). */
#define JAI_MAX_IMPORT_DEPTH 64

/* ------------------------------------------------------------------ */
/* Run options                                                          */
/* ------------------------------------------------------------------ */

/* jaiImportModule takes no options, so the ones the driver was given are kept
 * here and inherited by every module the entry module pulls in. */
static JaiRunOptions sOptions;
static bool          sOptionsSet;

/* True while the self-hosted front end is itself being imported.
 *
 * The front end is a set of Jaithon modules, so compiling them with the
 * self-hosted front end would need the self-hosted front end: importing
 * `jaithon.compile` under --front=jai recurses without this. Inside the window
 * the C front end compiles whatever the compiler's own closure needs -- which
 * is precisely the job the seed takes over once C is gone. */
void jaiSnapshotAudit(const char *when);

/* Front-end load timing, JAI_FRONTEND_TIME only. */
static double gFeDeser;
static int    gFeModules;
static bool   gFeTiming;

static bool          sLoadingFrontEnd;
/* Set once the front end has been pulled in; see loadModuleBody. */
static bool          sFrontEndWarmed;

JaiRunOptions jaiRunDefaults(void) {
    JaiRunOptions o;
    memset(&o, 0, sizeof o);
    o.entryPath  = NULL;
    o.codegen    = jaiCodegenDefaults();
    o.useCache   = true;
    o.writeCache = true;
    /* The self-hosted front end is the default. `--front=c` stays while the C
     * front end exists, so a regression is bisectable rather than only
     * observable. */
    o.selfHosted = true;
    o.checkOnly  = false;
    o.verbose    = false;
    return o;
}

const JaiRunOptions *moduleOptions(void) {
    if (!sOptionsSet) {
        sOptions = jaiRunDefaults();
        sOptionsSet = true;
    }
    return &sOptions;
}

void setOptions(const JaiRunOptions *opts) {
    sOptions = opts != NULL ? *opts : jaiRunDefaults();
    sOptionsSet = true;
}

/* ------------------------------------------------------------------ */
/* Failure reporting                                                    */
/* ------------------------------------------------------------------ */

/* Messages stay short on purpose: jaiThrow renders into 512 bytes, and the one
 * long payload an import failure has (the searched directory list) is elided
 * explicitly by the caller rather than truncated here. */
bool importFailure(JaiDiagCode code, ObjClass *klass, const char *fmt, ...) {
    char message[512];
    va_list ap;
    va_start(ap, fmt);
    int written = vsnprintf(message, sizeof message, fmt, ap);
    va_end(ap);
    if (written < 0) message[0] = '\0';

    if (vm.frameCount > 0) {
        return jaiThrow(klass != NULL ? klass : vm.cImportError, "%s: %s",
                        jaiDiagCodeString(code), message);
    }
    (void)jaiDiagError(code, JAI_SPAN_NONE, "%s", message);
    return false;
}

/* ------------------------------------------------------------------ */
/* Front end                                                            */
/* ------------------------------------------------------------------ */

/* Register a source buffer with the diagnostic engine, which takes ownership
 * of it. The copy is exact — an embedded NUL must not shorten it, or the
 * registry believes it owns more bytes than it does. That is what jaiMemdup is
 * for, and this predates it. */
static int registerSource(const char *path, const char *source, size_t length) {
    return jaiSourceAdd(path, jaiMemdup(source, length), length);
}

/* Compile a source string into a module body.
 *
 * `__prim__.eval`, `exec` and `compile` reach this, and so does the CLI. It ran
 * the C front end until that front end was deleted; it now asks the self-hosted
 * one, which is the compiler every other path already used.
 *
 * A *fragment* is text compiled into a module that already exists -- one that
 * finished loading, or the very module whose body is on the frame stack right
 * now. A name that module's body defined at run time lives in no symbol table
 * this compilation can see, so a fragment defers it rather than reporting
 * E0200. A fresh module handed over by the CLI is neither, and keeps the strict
 * rule. */
ObjFunction *jaiCompileSource(const char *source, size_t length,
                              const char *path, ObjModule *module,
                              const CodegenOptions *opts) {
    if (source == NULL) return NULL;

    CodegenOptions defaults = jaiCodegenDefaults();
    if (opts == NULL) opts = &defaults;

    const char *label = path != NULL ? path : "<source>";
    int fileId = registerSource(label, source, length);
    if (module != NULL) module->sourceFileId = fileId;

    bool fragment = module != NULL &&
                    (module->state == MOD_LOADED || vm.frameCount > 0);

    JaiReplCompileOptions o;
    o.path = label;
    o.fileId = fileId;
    o.optLevel = opts->optLevel;
    o.echo = NULL;
    o.wholeFile = true;
    o.record = false;
    o.sourceDir = NULL;
    o.strict = false;
    o.lateGlobals = fragment;

    ObjFunction *body = jaiFrontEndReplCompile(source, length, &o, module, NULL);
    (void)jaiDiagFlush(&gDiags, stderr);
    return body;
}

/* ------------------------------------------------------------------ */
/* Cache handshake                                                      */
/* ------------------------------------------------------------------ */

/* `selfHosted` is who actually compiled this image, NOT whether --front=jai was
 * passed. Only the entry file goes through the self-hosted front end today;
 * every import is compiled by C (loadModuleBody). Deriving the flag from the
 * option instead of the producer stamped those C-compiled imports as
 * self-hosted, which is exactly the cross-contamination the flag exists to
 * prevent. */
/* Whether THIS compilation goes through the self-hosted front end. */
static bool selfHosting(void) {
    return sOptions.selfHosted && !sLoadingFrontEnd;
}

/* Read `path`, then either deserialise its cache or compile it. The source is
 * registered before the cache is consulted because a cache-loaded chunk carries
 * byte offsets into it: without the registration a traceback through a cached
 * module would have no text to quote. */
/* Pull the whole front end in, once, before any compile begins.
 *
 * This used to run at the top of every module load, so `jaithon run` on a
 * fully cached program still deserialised 35 compiler modules out of the seed
 * in order to compile nothing: 12ms of the 18ms an empty program cost.
 *
 * Warming it at the first compile instead is wrong in a way that only shows up
 * when the entry file is cached and something it imports is not. The compiler
 * imports std.math, std.str and std.json, so warming while one of those is
 * itself mid-load finds it MOD_LOADING and reports a cycle -- the front end
 * then fails, the failure is swallowed, and the import that triggered it dies
 * with "module 'std.math' failed to load". A cold run passes, because there
 * the entry misses first and the warm happens with nothing on the import
 * stack.
 *
 * So the warm happens at the first module that is going to need compiling,
 * BEFORE that module is published as MOD_LOADING -- see maybeWarmFor. Then
 * the compiler's own imports find std.math untouched and load it normally. */
/* Loading the front end builds ~10MB of objects that live for the rest of
 * the process, and it used to trigger one collection partway through: a full
 * mark of everything built so far that freed ~53KB, ~5% of an edit-then-run.
 * So collection is paused while the front end loads, and the bytes built under
 * the pause are then credited to the collector as permanent (jaiGCCredit):
 * they never count toward the next collection, and the budget is at least what
 * a collection at the end would have given them. Measured together with the
 * intern sizing below, as an env A/B in one binary (cycles.py -n 7): -3.9%
 * cycles on a one-line `check` (floor 2.1%), -1.2% on edit-then-run (floor
 * 0.4%). --gc-stress keeps collecting, since finding what a collection breaks
 * is its whole job.
 *
 * The credit is the bytes allocated DURING the pause, never the heap as it
 * stands. Every eval, REPL line, test case and `check` file comes through here
 * again with the front end already loaded; when the credit was "4x the whole
 * heap", garbage included, each of those calls pushed the next collection
 * further out and the collector stopped (check lib: 0 collections, 3.3GB). A
 * call that finds the front end loaded now allocates ~nothing under the pause
 * and credits ~nothing, and a load that fails credits nothing at all, since
 * what it built is garbage.
 *
 * The intern table is sized for the front end's ~5,000 strings up front too:
 * it otherwise doubles its way from 8 slots to 16K, rehashing every string
 * interned so far at each step.
 *
 * JAITHON_FRONTEND_LOAD_TUNE=0 does neither. */
#define JAI_FRONTEND_INTERNED 6000

static bool frontEndTuneOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *s = getenv("JAITHON_FRONTEND_LOAD_TUNE");
        cached = (s != NULL && strcmp(s, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

typedef struct {
    bool paused;
    size_t heapBefore;
} FrontEndPause;

static FrontEndPause frontEndLoadBegin(void) {
    FrontEndPause p = {false, 0};
    if (!frontEndTuneOn()) return p;
    jaiTableReserve(jaiInternTable(), JAI_FRONTEND_INTERNED);
    if (vm.gcStress || vm.gc == NULL || !vm.gc->enabled) return p;
    jaiGCEnable(false);
    p.paused = true;
    p.heapBefore = jaiHeapBytes;
    return p;
}

/* The identity of the front end this process runs, for a cache that holds
 * what it produced: the signature cache in lib/jaithon/compile/check/modsig.jai.
 * JAI_BUILD_ID does not move when only the compiler's Jaithon sources do, so it
 * cannot say which parser wrote an entry. This is a hash over every seed
 * image's header, each of which records the hash of the source it was built
 * from, so any reseed moves it. "none" once a front-end module came from
 * anywhere but this binary's seed -- a cache built from edited compiler
 * sources, say -- since nothing then names the parser that is running.
 * Exported as JAITHON_FRONT_END_ID after every front-end load; the reader
 * looks it up when it first needs it, which is after that. */
static bool sFrontEndOffSeed;

static uint64_t fnvMix(uint64_t h, const unsigned char *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void exportFrontEndIdentity(void) {
    static int exported = -1;   /* -1 not yet, 0 "none", 1 the seed's hash */
    int want = (sFrontEndOffSeed || seedDisabled() || jaiSeedCount() == 0) ? 0 : 1;
    if (want == exported) return;
    exported = want;
    char text[32] = "none";
    if (want) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < jaiSeedCount(); i++) {
            const char *key = jaiSeedModuleAt(i);
            unsigned char head[32];
            size_t n = jaiSeedPeekAt(i, head, sizeof head);
            h = fnvMix(h, (const unsigned char *)key, strlen(key) + 1);
            h = fnvMix(h, head, n);
        }
        snprintf(text, sizeof text, "%016llx", (unsigned long long)h);
    }
    (void)setenv("JAITHON_FRONT_END_ID", text, 1);
}

/* Whether `seeded`, the seed entry for a module the front-end window just
 * loaded from a cache whose source hashes to `hash`, was built from that same
 * source -- so the cache and the seed hold the same compiler. */
static bool seedBuiltFrom(const JaiSeedEntry *seeded, uint64_t hash) {
    uint64_t recorded = 0;
    return seeded != NULL &&
           jaicRecordedHash(seeded->image, seeded->length, &recorded) &&
           recorded == hash;
}

static void frontEndLoadEnd(FrontEndPause p, bool loaded) {
    exportFrontEndIdentity();
    if (!p.paused) return;
    jaiGCEnable(true);
    size_t now = jaiHeapBytes;
    if (loaded && now > p.heapBefore) jaiGCCredit(now - p.heapBefore);
}

static void warmFrontEnd(void) {
    if (!sOptions.selfHosted || sLoadingFrontEnd || sFrontEndWarmed) return;
    sFrontEndWarmed = true;
    sLoadingFrontEnd = true;
    FrontEndPause pause = frontEndLoadBegin();
    ObjModule *loaded = jaiImportModule(JAI_SELF_HOSTED_MODULE, NULL);
    frontEndLoadEnd(pause, loaded != NULL);
    sLoadingFrontEnd = false;
    jaiClearException();
    /* The candidate snapshot point: the front end is built and no user code has
     * run. Reports only, and only under JAITHON_SNAPSHOT_AUDIT. See
     * src/vm/snapshot.c and docs/research/PLAN-startup-snapshot.md. */
    jaiSnapshotAudit("warmFrontEnd");
}


/* maybeWarmFor has to know whether a module's cache is loadable before the
 * module exists, and loadModuleBody then reads the same file in full. On this
 * machine an open() is ~150K instructions -- more than reading a 14KB image --
 * so the probe reads the whole image once, keeps it here, and the next load
 * of the same path takes it instead of opening the file again. It is one
 * slot, consumed or dropped by the very next load; a warm in between cannot
 * leave it behind for a later one, because every load clears it. 250 cached
 * modules into a package import, that is 250 opens fewer.
 * JAITHON_CACHE_PREFETCH=0 goes back to the 8-byte probe. */
static struct {
    char    *path;
    uint8_t *data;
    size_t   length;
} sPrefetch;

static bool cachePrefetchOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_CACHE_PREFETCH");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached == 1;
}

static void prefetchDrop(void) {
    if (sPrefetch.data != NULL) jaiCacheReadFree(sPrefetch.data, sPrefetch.length);
    if (sPrefetch.path != NULL)
        JAI_FREE_ARRAY(char, sPrefetch.path, strlen(sPrefetch.path) + 1);
    sPrefetch.path = NULL;
    sPrefetch.data = NULL;
    sPrefetch.length = 0;
}

/* Whether `path`'s cache carries `flags`, reading it whole for the load that
 * follows. */
static bool prefetchedFlagsMatch(const char *path, uint32_t flags) {
    if (!cachePrefetchOn()) return cacheFlagsMatch(path, flags);
    prefetchDrop();
    size_t length = 0;
    uint8_t *data = jaiCacheRead(path, &length);
    if (data == NULL) return false;
    sPrefetch.path = jaiStrdup(path);
    sPrefetch.data = data;
    sPrefetch.length = length;
    return jaiCacheFlagsMatchBuffer(data, length, flags);
}

/* `path`'s cache image: the prefetched one when it is for this path, else
 * read now. Either way the slot is empty afterwards. */
uint8_t *cacheReadForLoad(const char *path, size_t *length) {
    if (sPrefetch.data != NULL && strcmp(sPrefetch.path, path) == 0) {
        uint8_t *data = sPrefetch.data;
        *length = sPrefetch.length;
        sPrefetch.data = NULL;
        prefetchDrop();
        return data;
    }
    prefetchDrop();
    return jaiCacheRead(path, length);
}

/* Warm the front end if loading `path` is about to need it.
 *
 * Two reasons to warm, and both are necessary.
 *
 * A cache miss means this module has to be compiled, so the compiler has to be
 * here. The probe reads the cache entry's 8-byte header, not the module: a hit
 * only means the flags are loadable, and the source hash can still reject it
 * further in. That asymmetry is the safe direction -- a stale cache warms the
 * compiler slightly early, where a missed warm is the cycle above.
 *
 * A module under lib/jaithon is one of the front end's own, and those must
 * never be loaded through the ordinary door first. `jaithon fmt` imports
 * jaithon.ast directly, so without this it got ast.jai from the cache and then
 * the warm got compile/mod.jai from the seed -- two generations of the
 * compiler in one process, which failed importing std.json. Warming here makes
 * the whole front end arrive as one set, from one source, and the caller's
 * re-check then finds the module already loaded.
 *
 * The test is the directory, not seed membership: the seed also carries
 * std.math, std.str and std.json, which the compiler imports but user code
 * owns just as much. Warming for those put the 12ms straight back, because
 * std.core is among them and every program loads it.
 *
 * `entry` is the file `run` was given. It becomes __main__, which the seed
 * never compiled, so the seed cannot stand in for it: it is loaded by
 * selfHostedModuleBody, which compiles. */
bool maybeWarmFor(const char *path, bool entry) {
    if (!sOptions.selfHosted || sLoadingFrontEnd || sFrontEndWarmed) return false;

    /* The seed keys on the library-relative path ("jaithon/ast.jai"), which is
     * the only reliable way to ask this question. Matching "/jaithon/" against
     * the absolute path instead matched every file in the tree, because the
     * repository directory is itself called jaithon -- so everything warmed
     * and the 12ms came straight back. */
    const JaiSeedEntry *seeded = seedDisabled() ? NULL : jaiSeedFind(path);
    bool ownedByFrontEnd = seeded != NULL &&
                           strncmp(seeded->module, "jaithon/", 8) == 0;
    if (!ownedByFrontEnd) {
        const JaiRunOptions *opts = moduleOptions();
        uint32_t flags = cacheFlagsFor(&opts->codegen, true);
        if (opts->useCache && prefetchedFlagsMatch(path, flags)) return false;
        if (!entry && seeded != NULL && seedStandsInForFile(path)) return false;
    }
    warmFrontEnd();
    return true;
}

/* Whether a seeded module's source is read only when something needs it.
 *
 * In the bootstrap window a module comes from the seed, and the seed does not
 * look at the source beside it at all (serialize_read.c: "The seed is allowed
 * to be out of date with the source beside it"). The text was nonetheless read
 * and FNV-hashed up front for every one of the 98 modules -- 1.1MB, ~3-4ms of
 * every `check` and edit-then-run -- because the hash is what a __jaicache__
 * entry is validated against, and the cache is probed first. In practice the
 * front end's modules have no cache entries, so the hash went unused.
 *
 * Now the source is registered lazily (jaiSourceAddLazy) and hashed only if a
 * cache entry turns up; a diagnostic or traceback that points into the file
 * reads it then. Readability is still checked up front, so a file that cannot
 * be read fails the import exactly as before. JAITHON_DEFER_SEED_SOURCE=0
 * restores the eager read. */
static bool deferSeedSourceOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *s = getenv("JAITHON_DEFER_SEED_SOURCE");
        cached = (s != NULL && strcmp(s, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

ObjFunction *loadModuleBody(ObjModule *module, const char *path) {
    const JaiSeedEntry *seeded =
        (sLoadingFrontEnd && !seedDisabled()) ? jaiSeedFind(path) : NULL;

    uint64_t hash = 0;
    bool haveHash = false;
    int fileId;
    if (seeded != NULL && deferSeedSourceOn()) {
        if (!jaiPathReadable(path)) {
            (void)importFailure(E0800_MODULE_NOT_FOUND, vm.cIOError,
                                "cannot read module file '%s'", path);
            return NULL;
        }
        fileId = jaiSourceAddLazy(path, 0);
    } else {
        size_t length = 0;
        char *text = jaiReadFile(path, &length);
        if (text == NULL) {
            (void)importFailure(E0800_MODULE_NOT_FOUND, vm.cIOError,
                                "cannot read module file '%s'", path);
            return NULL;
        }
        hash = jaiSourceHash(text, length);
        haveHash = true;
        fileId = jaiSourceAdd(path, text, length);   /* takes ownership of text */
    }
    module->sourceFileId = fileId;

    if (fileId < 0) {
        (void)importFailure(E0902_INTERNAL_ERROR, vm.cImportError,
                            "cannot register source for '%s'", path);
        return NULL;
    }

    const JaiRunOptions *opts = moduleOptions();
    uint32_t flags = cacheFlagsFor(&opts->codegen, selfHosting());

    /* One read, not two: the flags header and the image come from the same
     * buffer. The separate 8-byte probe cost 18.49 us per module, more than
     * reading the whole 116 KB image. */
    if (opts->useCache) {
        size_t cacheLen = 0;
        uint8_t *cacheData = cacheReadForLoad(path, &cacheLen);
        if (cacheData != NULL) {
            ObjFunction *cached = NULL;
            if (jaiCacheFlagsMatchBuffer(cacheData, cacheLen, flags)) {
                if (!haveHash) {
                    const JaiSourceFile *src = jaiSourceGet(fileId);
                    hash = jaiSourceHash(src->source, src->length);
                    haveHash = true;
                }
                cached = jaiDeserializeCached(cacheData, cacheLen, module, hash,
                                              path);
            }
            jaiCacheReadFree(cacheData, cacheLen);
            if (cached != NULL) {
                if (traceLoads()) fprintf(stderr, "load cache   %s\n", path);
                if (sLoadingFrontEnd && !seedBuiltFrom(seeded, hash))
                    sFrontEndOffSeed = true;
                return cached;
            }
            /* Stale, corrupt, or from another compiler: recompile silently. */
        }
    }

    /* A seeded library module, outside the window: see seedServesLibrary. */
    if (!sLoadingFrontEnd && sOptions.selfHosted) {
        const JaiSeedEntry *seeded = seedStandsInFor(path, hash);
        if (seeded != NULL) {
            ObjFunction *fromSeed = jaiDeserializeSeed(seeded->image,
                                                       seeded->length,
                                                       module, hash);
            if (fromSeed != NULL) {
                if (traceLoads()) fprintf(stderr, "load seed    %s\n", path);
                return fromSeed;
            }
        }
    }

    /* Inside the bootstrap window the compiler's own closure has no compiler to
     * call, so it comes from the seed. A miss falls through to the front end:
     * a tree whose sources have moved past the seed recompiles rather than
     * running stale bytecode, because jaiDeserializeModule checks the source
     * hash. */
    if (sLoadingFrontEnd && !seedDisabled()) {
        if (seeded != NULL) {
            double dt0 = gFeTiming ? jaiClockMonotonic() : 0.0;
            ObjFunction *fromSeed = jaiDeserializeSeed(seeded->image,
                                                       seeded->length,
                                                       module, hash);
            if (gFeTiming) { gFeDeser += jaiClockMonotonic() - dt0; gFeModules++; }
            if (fromSeed != NULL) {
                if (traceLoads()) fprintf(stderr, "load seed    %s\n", path);
                return fromSeed;
            }
        }
    }

    /* Compiled here, inside the window: not the seed's compiler. */
    if (sLoadingFrontEnd) sFrontEndOffSeed = true;

    ObjFunction *body = NULL;
    if (selfHosting()) {
        const JaiSourceFile *file = jaiSourceGet(fileId);
        if (!haveHash) {
            hash = jaiSourceHash(file->source, file->length);
            haveHash = true;
        }
        body = jaiSelfHostedCompileInto(file->source, file->length, path,
                                        module, hash, opts->codegen.optLevel);
        if (body == NULL) return NULL;
        /* The self-hosted front end is handed a path, not a module name, so it
         * names the module body from the file's stem: `b` where the C front end
         * uses the registered name `sub.b`. Only the importer knows the
         * qualified name, so it is applied here.
         *
         * This is not cosmetic. The name is serialised into the cache entry,
         * and a cached module whose name has lost its package cannot resolve
         * its own imports when loaded back -- a warm run failed where a cold
         * one passed. The differential oracle could not see it either: it
         * compared arity, flags, frame size, code and constants, but never the
         * function's name. */
        if (module->name != NULL) {
            body->name = module->name;
            body->qualifiedName = module->name;
        }
    } else {
        /* One front end remains and the branch above is the one that runs it.
         * Reaching here would mean `selfHosting()` said no outside the
         * bootstrap window, which nothing does. */
        JAI_PANIC("no front end for `%s`", path);
    }

    if (opts->writeCache) {
        jaiPushRoot(OBJ_VAL(body));
        (void)jaiCacheStore(path, module, body, hash, flags);   /* best effort */
        jaiPopRoot();
    }
    return body;
}

ObjModule *importCompilerInWindow(void) {
    /* The compiler's own closure is compiled by C (later, served by the seed):
     * compiling it with itself is the recursion this guard exists to stop. */
    bool wasLoading = sLoadingFrontEnd;
    sLoadingFrontEnd = true;
    FrontEndPause pause = {false, 0};
    if (!wasLoading) pause = frontEndLoadBegin();
    ObjModule *compiler = jaiImportModule(JAI_SELF_HOSTED_MODULE, NULL);
    frontEndLoadEnd(pause, compiler != NULL);
    sLoadingFrontEnd = wasLoading;
    return compiler;
}

/* ------------------------------------------------------------------ */
/* Import                                                               */
/* ------------------------------------------------------------------ */

typedef struct {
    char *name;
    char *path;
} ImportFrame;

static JAI_VEC(ImportFrame) sImportStack;

void importStackPush(const char *name, const char *path) {
    ImportFrame frame;
    frame.name = jaiStrdup(name);
    frame.path = jaiStrdup(path);
    JAI_VEC_PUSH(ImportFrame, &sImportStack, frame);
}

void importStackPop(void) {
    if (sImportStack.count <= 0) return;
    ImportFrame frame = JAI_VEC_POP(&sImportStack);
    if (frame.name != NULL) (void)jaiRealloc(frame.name, strlen(frame.name) + 1, 0);
    if (frame.path != NULL) (void)jaiRealloc(frame.path, strlen(frame.path) + 1, 0);
}

/* "std.a -> std.b -> std.a": the chain from the first appearance of the module
 * that is being imported again, so the cycle itself is what the user reads. */
static bool reportCycle(const char *name, const char *path) {
    JaiBuf chain;
    jaiBufInit(&chain);

    int start = 0;
    for (int i = 0; i < sImportStack.count; i++) {
        if (sImportStack.data[i].path != NULL &&
            strcmp(sImportStack.data[i].path, path) == 0) {
            start = i;
            break;
        }
    }
    for (int i = start; i < sImportStack.count; i++) {
        const char *step = sImportStack.data[i].name;
        jaiBufAppendStr(&chain, step != NULL ? step : "?");
        jaiBufAppendStr(&chain, " -> ");
    }
    jaiBufAppendStr(&chain, name);
    jaiBufPush(&chain, '\0');

    const char *text = chain.data != NULL ? (const char *)chain.data : name;
    (void)importFailure(E0801_CIRCULAR_IMPORT, vm.cImportError,
                        "circular import: %s", text);
    jaiBufFree(&chain);
    return false;
}

/* Create the module object and publish it before its body runs, so that a
 * cycle finds a MOD_LOADING module instead of recursing forever. */
ObjModule *createModule(const char *name, ObjString *pathKey) {
    jaiPushRoot(OBJ_VAL(pathKey));
    ObjString *nameStr = jaiStringInternC(name);
    jaiPushRoot(OBJ_VAL(nameStr));

    ObjModule *module = jaiModuleNew(nameStr, pathKey);
    jaiPushRoot(OBJ_VAL(module));
    module->state = MOD_LOADING;
    (void)jaiTableSetInterned(&vm.modules, pathKey, OBJ_VAL(module));
    jaiPopRoots(3);
    return module;
}

void forgetModule(ObjString *pathKey) {
    (void)jaiTableDelete(&vm.modules, OBJ_VAL(pathKey));
}

/* Run a module body.
 *
 * jaiVMRunModule resets the interpreter stack, which is right for the entry
 * module and fatal for an import: OP_IMPORT runs inside a live frame whose
 * slots would be discarded. While the machine is running the body is therefore
 * invoked as an ordinary call, which is reentrant. Either way the closure
 * carries the module, so the body's frame gets the right global scope. */
bool runModuleBody(ObjModule *module, ObjFunction *body) {
    if (vm.frameCount == 0) {
        return jaiVMRunModule(module, body) == JAI_RUN_OK;
    }

    body->module = module;
    ObjClosure *closure = jaiClosureNew(body);
    module->body = closure;

    Value ignored = NULL_VAL;
    /* NOT timed here: a module top-level imports other modules, so runModuleBody
     * nests and any accumulated total double-counts (it read 45-77ms against a
     * 17.7ms wall). Deserialisation below does not recurse, so that number is
     * clean and the remainder is reported by subtraction. */
    bool ranOk = jaiCallValue(OBJ_VAL(closure), 0, NULL, &ignored);
    if (!ranOk) {
        module->state = MOD_FAILED;
        return false;
    }
    module->state = MOD_LOADED;
    return true;
}

ObjModule *jaiImportModule(const char *dottedName, const char *fromDir) {
    jaiJitStartSampling();
    if (vm.builtins == NULL) JAI_PANIC("jaiImportModule before jaiVMInit");
    ensurePathReady();

    char path[JAI_MAX_PATH];
    if (!jaiResolveModulePath(dottedName, fromDir, path, sizeof path)) return NULL;

    const char *name = displayName(dottedName);
    ObjString *pathKey = jaiStringIntern(path, strlen(path));

    ObjModule *module = NULL;
    Value existing;
    if (jaiTableGetInterned(&vm.modules, pathKey, &existing) &&
        IS_MODULE(existing)) {
        ObjModule *known = AS_MODULE(existing);
        switch (known->state) {
        case MOD_LOADED:
            return known;
        case MOD_LOADING:
            (void)reportCycle(name, path);
            return NULL;
        case MOD_FAILED:
            (void)importFailure(E0800_MODULE_NOT_FOUND, vm.cImportError,
                                "module '%s' failed to load earlier", name);
            return NULL;
        case MOD_UNLOADED:
            /* Registered but never started. Reuse the object: something may
             * already be holding a reference to it. */
            module = known;
            module->state = MOD_LOADING;
            break;
        }
    }

    if (sImportStack.count >= JAI_MAX_IMPORT_DEPTH) {
        (void)importFailure(E0801_CIRCULAR_IMPORT, vm.cImportError,
                            "import of '%s' nests more than %d deep", name,
                            JAI_MAX_IMPORT_DEPTH);
        return NULL;
    }

    /* Before createModule: publishing this module as MOD_LOADING first would
     * make the compiler's own import of it look like a cycle.
     *
     * Rooted, because warming loads the whole compiler and every allocation in
     * it can collect. `pathKey` is interned but nothing else refers to it yet,
     * so without this it is freed underneath createModule -- a segfault that
     * appears only when the entry file is cached and an import is not. */
    jaiPushRoot(OBJ_VAL(pathKey));
    bool warmed = maybeWarmFor(path, false);
    jaiPopRoot();

    /* The warm can load this very module: `jaithon fmt` imports the compiler
     * as ordinary user code, so the import that triggered the warm is often
     * one the warm itself satisfies. The lookup above ran before it, so
     * without re-checking here a second ObjModule is built for a path that
     * already has one -- two copies of ast.jai, two NodeKind enums, and a dict
     * built under one that cannot be read with the other. That surfaced as
     * `KeyError: key <NodeKind> not found` from the formatter. */
    if (warmed &&
        jaiTableGetInterned(&vm.modules, pathKey, &existing) &&
        IS_MODULE(existing) && AS_MODULE(existing)->state == MOD_LOADED) {
        prefetchDrop();
        return AS_MODULE(existing);
    }

    if (module == NULL) module = createModule(name, pathKey);
    importStackPush(name, path);

    ObjFunction *body = loadModuleBody(module, path);
    bool ok = false;
    if (body != NULL) {
        jaiPushRoot(OBJ_VAL(body));
        ok = runModuleBody(module, body);
        jaiPopRoot();
    }

    importStackPop();

    if (!ok) {
        module->state = MOD_FAILED;
        /* Drop the registration so a later attempt reports the real error
         * again instead of "failed earlier". */
        forgetModule(pathKey);
        resolveMemoForgetAll();
        if (!vm.hasException && vm.frameCount > 0) {
            (void)jaiThrow(vm.cImportError, "%s: module '%s' failed to load",
                           jaiDiagCodeString(E0800_MODULE_NOT_FOUND), name);
        }
        return NULL;
    }

    module->state = MOD_LOADED;
    return module;
}

ObjModule *jaiImportFrontEndModule(const char *dottedName) {
    bool wasLoading = sLoadingFrontEnd;
    double t0 = 0.0;
    if (!wasLoading && getenv("JAI_FRONTEND_TIME")) {
        gFeTiming = true; gFeDeser = 0.0; gFeModules = 0;
        t0 = jaiClockMonotonic();
    }
    sLoadingFrontEnd = true;
    FrontEndPause pause = {false, 0};
    if (!wasLoading) pause = frontEndLoadBegin();
    ObjModule *module = jaiImportModule(dottedName, NULL);
    frontEndLoadEnd(pause, module != NULL);
    sLoadingFrontEnd = wasLoading;
    if (t0 != 0.0)
    {
        gFeTiming = false;
        fprintf(stderr, "[fe] import %s: %.3f ms total = %.3f deserialise "
                        "(%d modules) + %.3f running their top levels\n",
                dottedName, (jaiClockMonotonic() - t0) * 1000.0,
                gFeDeser * 1000.0, gFeModules,
                ((jaiClockMonotonic() - t0) - gFeDeser) * 1000.0);
    }
    /* The other candidate snapshot point, and the one that matters most.
     * `check`, `fmt`, `ast`, `doc` and `test` never reach warmFrontEnd: this
     * function sets sLoadingFrontEnd itself, which is precisely the guard
     * maybeWarmFor bails on, so they build the front end HERE instead. Audited
     * once per process and only under JAITHON_SNAPSHOT_AUDIT. */
    if (!wasLoading && module != NULL) {
        static bool audited = false;
        if (!audited) {
            audited = true;
            jaiSnapshotAudit("jaiImportFrontEndModule");
        }
    }
    return module;
}
