/* module_check.c — `check`: compiling an entry file without running it. */

#include <stdlib.h>

#include "runtime/runtime.h"
#include "runtime/modules/frontend.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"
#include "vm/bytecode/serialize.h"

/* ------------------------------------------------------------------ */
/* Static import graph                                                  */
static void fileStem(char *out, size_t outSize, const char *path) {
    jaiPathBasename(out, outSize, path);
    size_t len = strlen(out);
    size_t ext = strlen(JAI_MODULE_EXT);
    if (len > ext && memcmp(out + len - ext, JAI_MODULE_EXT, ext) == 0) {
        out[len - ext] = '\0';
    }
}

/* The module name a *path* carries: `fileStem` plus the fallback an import
 * chain does not want -- a path with nothing left after the extension is
 * stripped names the main module, not the empty module.
 *
 * Shared rather than static because the CLI and the self-hosted bridge need the
 * same answer. A second copy lives in `module_name_for`
 * (lib/jaithon/compile/mod.jai) and must agree with this one: the name is a
 * constant in the record's pool, and a cached module whose name has lost its
 * package cannot resolve its own imports. */
void jaiModuleNameFor(const char *path, char *out, size_t outSize) {
    fileStem(out, outSize, path);
    if (out[0] == '\0') snprintf(out, outSize, "__main__");
}

/* ------------------------------------------------------------------ */
/* Import cycles                                                        */
/* ------------------------------------------------------------------ */

/* A module in a cycle compiles perfectly well on its own; it is the graph the
 * files form together that is wrong, so this is a whole-program question and
 * separate from compiling any one file. `check` asks it before the front end,
 * because every name a module in the cycle should have exported is missing and
 * the E0200 storm that follows is a consequence rather than a second problem.
 *
 * The C walked the graph itself, over trees the C parser built. The front end
 * answers the same question -- `import_cycles` in lib/jaithon/compile/mod.jai --
 * so the walk went with the parser that fed it. */
/*
 * `fileId` is the id the compile that follows will be handed. Passing it lets
 * the front end parse the entry file once under that id and keep the tree for
 * `compile_source`, instead of parsing the file here and again there -- a
 * fifth of `check`. The bag argument stays null, as it was. */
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

/* Nothing to release: the graph the C built is gone and the front end owns
 * whatever it allocates. Kept because the CLI calls it. */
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
    int fileId = jaiSourceAdd(absolute, text, length);   /* takes ownership */

    /* Before the front end, so that a cycle is the first thing reported: every
     * name a module in the cycle should have exported is missing, and the
     * E0200 storm that follows is a consequence, not a second problem. */
    checkImportCycles(absolute, fileId);

    /* Checking needs a module for the resolver to hang globals off, but it must
     * not join vm.modules: nothing here runs, so the module would be a shell
     * that a later import mistook for a loaded one. */
    char stem[JAI_MAX_PATH];
    fileStem(stem, sizeof stem, absolute);

    ObjString *nameStr = jaiStringInternC(stem[0] != '\0' ? stem : "<check>");
    jaiPushRoot(OBJ_VAL(nameStr));
    ObjString *pathStr = jaiStringIntern(absolute, strlen(absolute));
    jaiPushRoot(OBJ_VAL(pathStr));
    ObjModule *module = jaiModuleNew(nameStr, pathStr);
    /* The self-hosted front end is handed this id and stamps it into every span
     * it reports, so a diagnostic can be pointed back at the text. Without it
     * the spans name file 0 and every diagnostic renders with no source line
     * and no caret. */
    module->sourceFileId = fileId;
    jaiPushRoot(OBJ_VAL(module));

    bool ok;
    /* `check` promises "compile and type-check" (spec 8.5), so it emits too
     * and drops the body. One front end, one branch.
     *
     * The reason is NOT that codegen runs the bytecode verifier -- it does
     * not. `jaiVerifyChunk` has exactly one caller in the tree,
     * cli_cmd_build.c, so `check` never verifies anything. This comment said
     * otherwise for long enough that it was quoted back as authority.
     *
     * The real reason is that EMIT REPORTS DIAGNOSTICS THE CHECKER DOES NOT.
     * There are nine `_unsupported()` sites in lib/jaithon/compile/emit/emitter.jai
     * for shapes the checker deliberately accepts and the instruction set
     * cannot express -- `yield` and `await` (no generators), a generator
     * expression (needs a coroutine), `from m import *` (the loader needs an
     * explicit name list), and several pattern cases. Each is a clean E0902
     * with the checker reporting nothing at all. Drop the emit and `check`
     * starts passing files that cannot compile.
     *
     * Worth knowing before trying: NONE of those nine fires anywhere in
     * lib/std, lib/jaithon, packages or tests, so a corpus diff over the tree
     * comes back with zero differences and makes removing emit look safe.
     * See tests/errors/import_star.jai, added to give that path one live
     * example. */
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
