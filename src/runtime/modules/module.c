/* Module loading: runs each module body once, the .jaic cache handshake, and the bootstrap window for the self-hosted front end. */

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

#define JAI_MAX_IMPORT_DEPTH 64

static _Thread_local JaiRunOptions sOptions;
static _Thread_local bool          sOptionsSet;

void jaiSnapshotAudit(const char *when);

static _Thread_local double gFeDeser;
static _Thread_local int    gFeModules;
static _Thread_local bool   gFeTiming;

/* Set while the self-hosted front end is itself being imported, so the C front end compiles it. */
static _Thread_local bool          sLoadingFrontEnd;
static _Thread_local bool          sFrontEndWarmed;

JaiRunOptions jaiRunDefaults(void) {
    JaiRunOptions o;
    memset(&o, 0, sizeof o);
    o.entryPath  = NULL;
    o.codegen    = jaiCodegenDefaults();
    o.useCache   = true;
    o.writeCache = true;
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

const JaiRunOptions *jaiRunOptionsCurrent(void) { return moduleOptions(); }

void jaiRunOptionsAdopt(const JaiRunOptions *opts) { setOptions(opts); }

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

static int registerSource(const char *path, const char *source, size_t length) {
    return jaiSourceAdd(path, jaiMemdup(source, length), length);
}

ObjFunction *jaiCompileSource(const char *source, size_t length,
                              const char *path, ObjModule *module,
                              const CodegenOptions *opts) {
    return jaiCompileSourceIn(source, length, path, module, opts, NULL);
}

ObjFunction *jaiCompileSourceIn(const char *source, size_t length,
                                const char *path, ObjModule *module,
                                const CodegenOptions *opts,
                                const char *sourceDir) {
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
    o.sourceDir = sourceDir;
    o.strict = false;
    o.lateGlobals = fragment;

    ObjFunction *body = jaiFrontEndReplCompile(source, length, &o, module, NULL);
    (void)jaiDiagFlush(&gDiags, stderr);
    return body;
}

static bool selfHosting(void) {
    return sOptions.selfHosted && !sLoadingFrontEnd;
}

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

static _Thread_local bool sFrontEndOffSeed;

static uint64_t fnvMix(uint64_t h, const unsigned char *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void exportFrontEndIdentity(void) {
    static int exported = -1;
    if (!jaiIsMainIsolate()) return;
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

void jaiFrontEndIdentityExport(void) { exportFrontEndIdentity(); }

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
    jaiSnapshotAudit("warmFrontEnd");
}


static _Thread_local struct {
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

bool maybeWarmFor(const char *path, bool entry) {
    if (!sOptions.selfHosted || sLoadingFrontEnd || sFrontEndWarmed) return false;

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
        if (!sLoadingFrontEnd) (void)jaiTierRewrite(module, path, &text, &length);
        hash = jaiSourceHash(text, length);
        haveHash = true;
        fileId = jaiSourceAdd(path, text, length);
    }
    module->sourceFileId = fileId;

    if (fileId < 0) {
        (void)importFailure(E0902_INTERNAL_ERROR, vm.cImportError,
                            "cannot register source for '%s'", path);
        return NULL;
    }

    const JaiRunOptions *opts = moduleOptions();
    uint32_t flags = cacheFlagsFor(&opts->codegen, selfHosting());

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
        }
    }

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
        if (module->name != NULL) {
            body->name = module->name;
            body->qualifiedName = module->name;
        }
    } else {
        JAI_PANIC("no front end for `%s`", path);
    }

    if (opts->writeCache) {
        jaiPushRoot(OBJ_VAL(body));
        (void)jaiCacheStore(path, module, body, hash, flags);
        jaiPopRoot();
    }
    return body;
}

ObjModule *importCompilerInWindow(void) {
    bool wasLoading = sLoadingFrontEnd;
    sLoadingFrontEnd = true;
    FrontEndPause pause = {false, 0};
    if (!wasLoading) pause = frontEndLoadBegin();
    ObjModule *compiler = jaiImportModule(JAI_SELF_HOSTED_MODULE, NULL);
    frontEndLoadEnd(pause, compiler != NULL);
    sLoadingFrontEnd = wasLoading;
    return compiler;
}

typedef struct {
    char *name;
    char *path;
} ImportFrame;

static _Thread_local JAI_VEC(ImportFrame) sImportStack;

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

static bool callModuleBody(ObjModule *module, ObjFunction *body) {
    body->module = module;
    ObjClosure *closure = jaiClosureNew(body);
    module->body = closure;

    Value ignored = NULL_VAL;
    bool ranOk = jaiCallValue(OBJ_VAL(closure), 0, NULL, &ignored);
    if (!ranOk) {
        module->state = MOD_FAILED;
        return false;
    }
    module->state = MOD_LOADED;
    jaiTierInstallPending(module);
    return true;
}

bool runModuleBody(ObjModule *module, ObjFunction *body) {
    if (vm.frameCount == 0) {
        bool ran = jaiVMRunModule(module, body) == JAI_RUN_OK;
        if (ran) jaiTierInstallPending(module);
        return ran;
    }
    return callModuleBody(module, body);
}

static ObjModule *importResolved(const char *name, const char *path,
                                 bool keepError);

ObjModule *jaiImportModule(const char *dottedName, const char *fromDir) {
    jaiJitStartSampling();
    if (vm.builtins == NULL) JAI_PANIC("jaiImportModule before jaiVMInit");
    ensurePathReady();

    char path[JAI_MAX_PATH];
    if (!jaiResolveModulePath(dottedName, fromDir, path, sizeof path)) return NULL;
    return importResolved(displayName(dottedName), path, false);
}

ObjModule *jaiImportPath(const char *path) {
    jaiJitStartSampling();
    ensurePathReady();
    char name[JAI_MAX_PATH];
    jaiModuleNameFor(path, name, sizeof name);
    return importResolved(name, path, true);
}

ObjModule *jaiModuleByPath(const char *path) {
    ObjString *key = jaiStringIntern(path, strlen(path));
    Value existing;
    if (jaiTableGetInterned(&vm.modules, key, &existing) && IS_MODULE(existing))
        return AS_MODULE(existing);
    return NULL;
}

static ObjModule *importResolved(const char *name, const char *path,
                                 bool keepError) {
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

    /* Rooted: warming can collect, and pathKey is referenced nowhere else yet. */
    jaiPushRoot(OBJ_VAL(pathKey));
    bool warmed = maybeWarmFor(path, false);
    jaiPopRoot();

    /* The warm may have loaded this module already, so look it up again. */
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
        ok = keepError ? callModuleBody(module, body)
                       : runModuleBody(module, body);
        jaiPopRoot();
    }

    importStackPop();

    if (!ok) {
        module->state = MOD_FAILED;
        forgetModule(pathKey);
        resolveMemoForgetAll();
        if (!vm.hasException && (vm.frameCount > 0 || keepError)) {
            (void)jaiThrow(vm.cImportError, "%s: module '%s' failed to load",
                           jaiDiagCodeString(E0800_MODULE_NOT_FOUND), name);
        }
        return NULL;
    }

    module->state = MOD_LOADED;
    return module;
}

void jaiModulesReleaseIsolate(void) {
    while (sImportStack.count > 0) importStackPop();
    JAI_VEC_FREE(ImportFrame, &sImportStack);
    prefetchDrop();
    jaiModulePathRelease();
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
    if (!wasLoading && module != NULL) {
        static bool audited = false;
        if (!audited) {
            audited = true;
            jaiSnapshotAudit("jaiImportFrontEndModule");
        }
    }
    return module;
}
