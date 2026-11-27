// `check`: compile an entry file without running it.

#include <stdlib.h>

#include "runtime/runtime.h"
#include "runtime/modules/frontend.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"
#include "vm/bytecode/serialize.h"

static void fileStem(char *out, size_t outSize, const char *path) {
    jaiPathBasename(out, outSize, path);
    size_t len = strlen(out);
    size_t ext = strlen(JAI_MODULE_EXT);
    if (len > ext && memcmp(out + len - ext, JAI_MODULE_EXT, ext) == 0) {
        out[len - ext] = '\0';
    }
}

void jaiModuleNameFor(const char *path, char *out, size_t outSize) {
    fileStem(out, outSize, path);
    if (out[0] == '\0') snprintf(out, outSize, "__main__");
}

static void checkImportCycles(const char *path, int fileId) {
    Value args[3];
    args[0] = OBJ_VAL(jaiStringInternC(path));
    args[1] = NULL_VAL;
    args[2] = INT_VAL(fileId);
    jaiPushRoot(args[0]);
    Value produced = NULL_VAL;
    bool asked = jaiFrontEndInvoke(JAI_SELF_HOSTED_MODULE, "import_cycles", 3,
                                   args, &produced);
    jaiPopRoot();
    if (!asked) return;

    jaiPushRoot(produced);
    (void)jaiFrontEndTransferDiagnostics(produced);
    jaiPopRoot();
}

void jaiImportGraphFree(void) {
}

int jaiCheckFile(const char *path, const JaiRunOptions *opts) {
    if (vm.builtins == NULL) JAI_PANIC("jaiCheckFile before jaiVMInit");

    setOptions(opts);
    ensurePathReady();

    const char *entry = (path != NULL && path[0] != '\0') ? path
                                                          : moduleOptions()->entryPath;
    if (entry == NULL || entry[0] == '\0') {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE, "no input file");
        (void)jaiDiagFlush(&gDiags, stderr);
        return 1;
    }

    char absolute[JAI_MAX_PATH];
    if (!jaiPathAbsolute(absolute, sizeof absolute, entry)) {
        (void)storeResolved(absolute, sizeof absolute, entry);
    }

    size_t length = 0;
    char *text = jaiReadFile(absolute, &length);
    if (text == NULL) {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                           "cannot read `%s`", entry);
        (void)jaiDiagFlush(&gDiags, stderr);
        return 1;
    }
    int fileId = jaiSourceAdd(absolute, text, length);

    checkImportCycles(absolute, fileId);

    // Kept out of vm.modules: a later import would take this shell for a loaded module.
    char stem[JAI_MAX_PATH];
    fileStem(stem, sizeof stem, absolute);

    ObjString *nameStr = jaiStringInternC(stem[0] != '\0' ? stem : "<check>");
    jaiPushRoot(OBJ_VAL(nameStr));
    ObjString *pathStr = jaiStringIntern(absolute, strlen(absolute));
    jaiPushRoot(OBJ_VAL(pathStr));
    ObjModule *module = jaiModuleNew(nameStr, pathStr);
    module->sourceFileId = fileId;
    jaiPushRoot(OBJ_VAL(module));

    bool ok;
    const JaiSourceFile *entryFile = jaiSourceGet(fileId);
    bool checked = entryFile != NULL &&
                   selfHostedCheck(entryFile->source, entryFile->length,
                                   absolute, module,
                                   jaiSourceHash(entryFile->source,
                                                 entryFile->length),
                                   moduleOptions()->codegen.optLevel);
    ok = checked && !jaiDiagHasErrors(&gDiags);
    (void)jaiDiagFlush(&gDiags, stderr);
    jaiPopRoots(3);

    if (moduleOptions()->verbose && ok) {
        fprintf(stderr, "jaithon: %s is clean\n", entry);
    }
    return ok ? 0 : 1;
}
