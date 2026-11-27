/* module_selfhost.c — compiling a file with the self-hosted front end. */

#include <stdlib.h>

#include "runtime/runtime.h"
#include "runtime/modules/frontend.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"
#include "vm/bytecode/serialize.h"

/* ------------------------------------------------------------------ */
/* The self-hosted front end (--front=jai)                              */
/* ------------------------------------------------------------------ */

/* lib/jaithon/compile is itself a Jaithon program, so reaching it means running the
 * VM: the C front end compiles `jaithon.compile`, and `jaithon.compile` then compiles
 * the user's file. Stage 0 is always C; there is nothing else to bootstrap
 * from. Only the entry module is handed over — whatever it imports is loaded by
 * the ordinary importer, which is the C front end. That is a real limit of
 * `--front=jai` and it is documented here rather than hidden, but it is not a
 * lie: the file the user named really was compiled by the self-hosted compiler.
 *
 * Every failure below names what failed. Nothing here falls back to the C front
 * end: a compiler that quietly substitutes a different compiler is worse than
 * one that refuses, because the output looks like a passing test. */

#define JAI_SELF_HOSTED_ENTRY  "compile_source"

static bool instanceField(Value v, const char *name, Value *out) {
    if (!IS_INSTANCE(v)) return false;
    ObjInstance *inst = AS_INSTANCE(v);
    int slot = jaiClassFieldSlot(inst->klass, jaiStringInternC(name));
    if (slot < 0 || slot >= (int)inst->fieldCount) return false;
    *out = inst->fields[slot];
    return true;
}

/* `Compiled.image` is a list of byte-sized ints (spec/BYTECODE.md §7 as seen
 * from Jaithon, which has no writable bytes type). */
bool jaiSkipBodyOptimise = false;

static ObjBytes *bytesFromByteList(ObjList *list, const char *path) {
    size_t count = list->count > 0 ? (size_t)list->count : 0;
    uint8_t *raw = JAI_ALLOC(uint8_t, count > 0 ? count : 1);

    for (size_t i = 0; i < count; i++) {
        Value item = jaiListGet(list, i);
        if (!IS_INT(item)) {
            JAI_FREE_ARRAY(uint8_t, raw, count > 0 ? count : 1);
            (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                               "%s: the self-hosted front end put %s at byte %zu "
                               "of its .jaic image", path,
                               jaiTypeNameStatic(item), i);
            return NULL;
        }
        raw[i] = (uint8_t)(AS_INT(item) & 0xFF);
    }

    ObjBytes *bytes = jaiBytesNew(raw, count);
    JAI_FREE_ARRAY(uint8_t, raw, count > 0 ? count : 1);
    return bytes;
}

/* `wantImage` false asks the front end for diagnostics alone -- `check`, which
 * has no use for the bytecode. A clean compile then comes back with no image,
 * and `*clean` says so: NULL with `*clean` true is success, not a failure. */
static ObjBytes *selfHostedImage(const char *source, size_t length,
                                 const char *path, int optLevel, int fileId,
                                 bool wantImage, bool *clean) {
    if (clean != NULL) *clean = false;
    ObjModule *compiler = importCompilerInWindow();
    if (compiler == NULL) {
        jaiClearException();
        JaiDiag *d = jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                                  "--front=jai needs the self-hosted front end "
                                  "in `%s`, which could not be imported",
                                  JAI_SELF_HOSTED_MODULE);
        jaiDiagAddHelp(d, "install the standard library, or point JAITHON_PATH "
                          "at the directory that contains `std`");
        return NULL;
    }
    jaiPushRoot(OBJ_VAL(compiler));

    Value entry;
    if (!jaiModuleGet(compiler, jaiStringInternC(JAI_SELF_HOSTED_ENTRY), &entry)) {
        (void)jaiDiagError(E0802_NOT_EXPORTED, JAI_SPAN_NONE,
                           "`%s` does not export `%s(source, path)`",
                           JAI_SELF_HOSTED_MODULE, JAI_SELF_HOSTED_ENTRY);
        jaiPopRoot();
        return NULL;
    }

    /* Two live objects before the call, so both are rooted: the second
     * jaiStringInternC can collect the first.
     *
     * The trailing three are `compile_source`'s defaulted parameters
     * (release, fileId, optLevel). Only the last carries information, and it
     * has to: a bridge that always took the default compiled at -O2 whatever
     * the caller asked for, so `-O0` was accepted and ignored.
     *
     * `fileId` carries information too. It was a hardcoded zero on the
     * reasoning that nothing read it; something does. Every span the
     * self-hosted front end emits records it, the line table is made of spans,
     * and a disassembler resolves a span back to a line through the source
     * registered under that id. With zero, a `--front=jai` build disassembled
     * with no line numbers and its tracebacks could not name a line. Every
     * caller therefore has to have registered its source and set
     * `module->sourceFileId` first. */
    Value args[7];
    args[0] = OBJ_VAL(jaiStringNew(source, length));
    jaiPushRoot(args[0]);
    args[1] = OBJ_VAL(jaiStringInternC(path));
    jaiPushRoot(args[1]);
    args[2] = BOOL_VAL(false);         /* release  */
    args[3] = INT_VAL(fileId);         /* fileId   */
    args[4] = INT_VAL(optLevel);
    /* `optimise_body`. See jaiSkipBodyOptimise. */
    args[5] = BOOL_VAL(!jaiSkipBodyOptimise);
    /* `want_image`. Passed only when it is false, so that every other caller
     * keeps the six-argument call a seed without the parameter accepts. */
    args[6] = BOOL_VAL(wantImage);

    Value produced = NULL_VAL;
    bool called = jaiCallValue(entry, wantImage ? 6 : 7, args, &produced);
    jaiPopRoots(2);

    if (!called) {
        jaiReportUncaught(vm.pendingException);
        jaiClearException();
        (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                           "%s: the self-hosted front end raised while "
                           "compiling this file (traceback above)", path);
        jaiPopRoot();
        return NULL;
    }

    jaiPushRoot(produced);
    ObjBytes *image = NULL;

    /* A plain `bytes` is the shape the driver would rather have and the shape
     * `compile_source` is expected to settle on; the `Compiled` record is what
     * lib/jaithon/compile returns today. Both are understood so that the module can
     * change without the driver going silently back to the C front end. */
    Value field;
    if (IS_BYTES(produced)) {
        image = AS_BYTES(produced);
    } else if (instanceField(produced, "image", &field) && IS_LIST(field)) {
        Value bag, errors, body;
        if (AS_LIST(field)->count == 0 && !wantImage &&
            instanceField(produced, "body", &body) && !IS_NULL(body) &&
            instanceField(produced, "diagnostics", &bag) &&
            instanceField(bag, "error_count", &errors) && IS_INT(errors) &&
            AS_INT(errors) == 0) {
            /* Asked for no image and no error was found: a clean check. Its
             * warnings stay unreported, exactly as they were when the image
             * was built and loaded instead. A null `body` means the pipeline
             * stopped before emitting, and with no error to say why that is
             * the front-end bug the branch below reports, not a clean file. */
            if (clean != NULL) *clean = true;
        } else if (AS_LIST(field)->count == 0) {
            /* The front end's own diagnostics say why, in the bag the driver
             * flushes, rendered the same way the C's are. E0902 is only for
             * the case where it produced neither an image nor a reason, which
             * is a bug in the front end rather than in the file. */
            if (!jaiFrontEndTransferDiagnostics(produced)) {
                (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                                   "%s: the self-hosted front end emitted "
                                   "neither an image nor a diagnostic", path);
            }
        } else {
            image = bytesFromByteList(AS_LIST(field), path);
        }
    } else {
        (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                           "%s: `%s.%s` returned %s; expected `bytes` or a "
                           "record with an `image` field", path,
                           JAI_SELF_HOSTED_MODULE, JAI_SELF_HOSTED_ENTRY,
                           jaiTypeNameStatic(produced));
    }

    jaiPopRoots(2);   /* produced, compiler */
    return image;
}

ObjFunction *jaiSelfHostedCompileInto(const char *source, size_t length,
                                      const char *path, ObjModule *module,
                                      uint64_t hash, int optLevel) {
    ObjBytes *image = selfHostedImage(source, length, path, optLevel,
                                      module != NULL ? module->sourceFileId : 0,
                                      true, NULL);
    if (image == NULL) return NULL;

    /* The image stays rooted across the diagnostic: rendering one allocates,
     * and the reason is read back out of these very bytes. */
    jaiPushRoot(OBJ_VAL(image));
    ObjFunction *body = jaiDeserializeModule(image->data, image->length, module,
                                             hash);

    if (body == NULL) {
        char why[256];
        const char *reason = jaicRejectionReason(image->data, image->length,
                                                 hash, why, sizeof why);
        JaiDiag *d = jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                                  "%s: the self-hosted front end produced a "
                                  ".jaic image this build cannot load", path);
        jaiDiagAddNote(d, "%s", reason);
        jaiDiagAddHelp(d, "`make bootstrap` compares the two front ends field "
                          "by field and reports the first divergence");
    }
    jaiPopRoot();
    return body;
}

/* `check`'s compile: every diagnostic, and no bytecode. The driver used to take
 * the image `compile_source` serialised, load it into a function and drop the
 * function -- 3% of a `check` spent building something nothing reads.
 * JAITHON_CHECK_IMAGE=1 builds and loads it, as before. */
static bool checkWantsImage(void) {
    static int state = -1;
    if (state < 0) {
        const char *v = getenv("JAITHON_CHECK_IMAGE");
        state = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    return state == 1;
}

bool selfHostedCheck(const char *source, size_t length, const char *path,
                            ObjModule *module, uint64_t hash, int optLevel) {
    if (checkWantsImage()) {
        return jaiSelfHostedCompileInto(source, length, path, module, hash,
                                        optLevel) != NULL;
    }
    bool clean = false;
    ObjBytes *image = selfHostedImage(source, length, path, optLevel,
                                      module != NULL ? module->sourceFileId : 0,
                                      false, &clean);
    /* The front end built an image anyway: load it, so that one this build
     * cannot read is still reported. */
    if (image != NULL) {
        jaiPushRoot(OBJ_VAL(image));
        ObjFunction *body = jaiDeserializeModule(image->data, image->length,
                                                 module, hash);
        jaiPopRoot();
        if (body == NULL) {
            (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                               "%s: the self-hosted front end produced a "
                               ".jaic image this build cannot load", path);
        }
        return body != NULL;
    }
    return clean;
}

/* The --front=jai counterpart of loadModuleBody: same source registration, same
 * contract (a body, or NULL with the reason in gDiags), but the bytecode
 * arrives as a .jaic image from lib/jaithon/compile.
 *
 * The cache is consulted and written, exactly as loadModuleBody does. It used
 * not to be, because a __jaicache__ entry recorded no front end and one
 * compiler reading the other's would be the mix-up this flag exists to expose.
 * JAIC_FLAG_SELFHOSTED now records the producer, so an entry written by the
 * other front end is an ordinary cache miss rather than a hazard.
 *
 * This is what makes the warm path measurable at all: a warm run deserialises a
 * .jaic and never reaches a front end, so it costs the same whichever compiler
 * filled the cache -- but only if the self-hosted path is allowed to fill it. */
ObjFunction *selfHostedModuleBody(ObjModule *module, const char *path) {
    size_t length = 0;
    char *text = jaiReadFile(path, &length);
    if (text == NULL) {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                           "cannot read module file '%s'", path);
        return NULL;
    }

    uint64_t hash = jaiSourceHash(text, length);
    int fileId = jaiSourceAdd(path, text, length);   /* takes ownership of text */
    module->sourceFileId = fileId;

    const JaiSourceFile *file = jaiSourceGet(fileId);
    if (file == NULL) {
        (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                           "cannot register source for '%s'", path);
        return NULL;
    }

    const JaiRunOptions *opts = moduleOptions();
    uint32_t flags = cacheFlagsFor(&opts->codegen, true);

    /* One read, not two -- see the note at the other cache site. */
    if (opts->useCache) {
        size_t cacheLen = 0;
        uint8_t *cacheData = cacheReadForLoad(path, &cacheLen);
        if (cacheData != NULL) {
            ObjFunction *cached = NULL;
            if (jaiCacheFlagsMatchBuffer(cacheData, cacheLen, flags)) {
                cached = jaiDeserializeCached(cacheData, cacheLen, module, hash,
                                              path);
            }
            jaiCacheReadFree(cacheData, cacheLen);
            if (cached != NULL) {
                if (traceLoads()) fprintf(stderr, "load cache   %s\n", path);
                return cached;
            }
            /* Stale, corrupt, or from the other front end: compile it. */
        }
    }

    ObjFunction *body = jaiSelfHostedCompileInto(file->source, length, path,
                                                 module, hash,
                                                 opts->codegen.optLevel);
    if (body == NULL) return NULL;

    if (opts->writeCache) {
        jaiPushRoot(OBJ_VAL(body));
        (void)jaiCacheStore(path, module, body, hash, flags);   /* best effort */
        jaiPopRoot();
    }
    return body;
}
