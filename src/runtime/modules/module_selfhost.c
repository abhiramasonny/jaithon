// Compiles a file with the self-hosted front end (--front=jai).

#include <stdlib.h>

#include "runtime/runtime.h"
#include "runtime/modules/frontend.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"
#include "vm/bytecode/serialize.h"

#define JAI_SELF_HOSTED_ENTRY  "compile_source"

static bool instanceField(Value v, const char *name, Value *out) {
    if (!IS_INSTANCE(v)) return false;
    ObjInstance *inst = AS_INSTANCE(v);
    int slot = jaiClassFieldSlot(inst->klass, jaiStringInternC(name));
    if (slot < 0 || slot >= (int)inst->fieldCount) return false;
    *out = inst->fields[slot];
    return true;
}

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

    Value args[7];
    args[0] = OBJ_VAL(jaiStringNew(source, length));
    jaiPushRoot(args[0]);
    args[1] = OBJ_VAL(jaiStringInternC(path));
    jaiPushRoot(args[1]);
    args[2] = BOOL_VAL(false);
    args[3] = INT_VAL(fileId);
    args[4] = INT_VAL(optLevel);
    args[5] = BOOL_VAL(!jaiSkipBodyOptimise);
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
            if (clean != NULL) *clean = true;
        } else if (AS_LIST(field)->count == 0) {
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

    jaiPopRoots(2);
    return image;
}

ObjFunction *jaiSelfHostedCompileInto(const char *source, size_t length,
                                      const char *path, ObjModule *module,
                                      uint64_t hash, int optLevel) {
    ObjBytes *image = selfHostedImage(source, length, path, optLevel,
                                      module != NULL ? module->sourceFileId : 0,
                                      true, NULL);
    if (image == NULL) return NULL;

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

ObjFunction *selfHostedModuleBody(ObjModule *module, const char *path) {
    size_t length = 0;
    char *text = jaiReadFile(path, &length);
    if (text == NULL) {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                           "cannot read module file '%s'", path);
        return NULL;
    }

    (void)jaiTierRewrite(module, path, &text, &length);
    uint64_t hash = jaiSourceHash(text, length);
    int fileId = jaiSourceAdd(path, text, length);
    module->sourceFileId = fileId;

    const JaiSourceFile *file = jaiSourceGet(fileId);
    if (file == NULL) {
        (void)jaiDiagError(E0902_INTERNAL_ERROR, JAI_SPAN_NONE,
                           "cannot register source for '%s'", path);
        return NULL;
    }

    const JaiRunOptions *opts = moduleOptions();
    uint32_t flags = cacheFlagsFor(&opts->codegen, true);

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
        }
    }

    ObjFunction *body = jaiSelfHostedCompileInto(file->source, length, path,
                                                 module, hash,
                                                 opts->codegen.optLevel);
    if (body == NULL) return NULL;

    if (opts->writeCache) {
        jaiPushRoot(OBJ_VAL(body));
        (void)jaiCacheStore(path, module, body, hash, flags);
        jaiPopRoot();
    }
    return body;
}
