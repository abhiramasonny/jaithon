/* module_run.c — the prelude and running an entry file (spec §8.4). */

#include <stdlib.h>

#include "runtime/runtime.h"
#include "vm/jit/jit.h"
#include "runtime/modules/module_internal.h"

#include "common/diag.h"

/* ------------------------------------------------------------------ */
/* Prelude                                                              */
/* ------------------------------------------------------------------ */

static bool sPreludeLoaded;
static bool sPreludeTried;

static bool preludeDisabled(void) {
    const char *flag = getenv("JAITHON_NO_PRELUDE");
    return flag != NULL && flag[0] != '\0' && strcmp(flag, "0") != 0;
}

bool jaiLoadPrelude(void) {
    if (sPreludeLoaded) return true;
    if (sPreludeTried) return false;   /* one warning per process, not per import */
    sPreludeTried = true;

    if (vm.builtins == NULL) JAI_PANIC("jaiLoadPrelude before jaiVMInit");
    ensurePathReady();

    ObjModule *prelude = jaiImportModule("std.prelude", NULL);
    if (prelude == NULL) {
        /* A tree without lib/std is still usable: the prelude only re-exports
         * names a program may never mention. Whatever went wrong is printed
         * here — including the list of directories searched — and then dropped,
         * because leaving an error in the bag or an exception pending would
         * abort the next compile for a reason it had nothing to do with. */
        jaiClearException();
        (void)jaiDiagFlush(&gDiags, stderr);
        fprintf(stderr, "jaithon: warning: could not load std.prelude; the "
                        "names of spec §9's std.core are unavailable\n");
        return false;
    }

    /* The prelude is a list of re-exports (spec §9), so its export table is the
     * exact set of names that belong in the implicit global scope. Going
     * through jaiDefineGlobal also registers each with the resolver, which is
     * what stops the front end reporting E0200 for them. */
    int slot = 0;
    Value key, unused;
    while (jaiTableNext(&prelude->exports, &slot, &key, &unused)) {
        if (!IS_STRING(key)) continue;
        ObjString *exported = AS_STRING(key);
        /* Length-bounded: a string can be a view into a shared buffer. */
        if (memchr(exported->chars, '.', exported->length) != NULL) continue;

        Value value;
        if (!jaiModuleGet(prelude, exported, &value)) continue;   /* already builtin */
        jaiDefineGlobal(exported->chars, value);
    }

    sPreludeLoaded = true;
    return true;
}

/* ------------------------------------------------------------------ */
/* Entry point                                                          */
/* ------------------------------------------------------------------ */

/* The program's argument vector, first entry the script itself — the list spec
 * §8.4 hands to main(). libc cannot hand argv back portably, so the builtin
 * global `__argv__` is where `__prim__.os_argv` reads it from. */
static ObjList *installArgv(const char *scriptPath, int argc, char **argv) {
    int extra = argc > 0 ? argc : 0;
    ObjList *list = jaiListNew(extra + 1);
    jaiPushRoot(OBJ_VAL(list));

    ObjString *script = jaiStringNew(scriptPath, strlen(scriptPath));
    jaiPushRoot(OBJ_VAL(script));
    jaiListPush(list, OBJ_VAL(script));
    jaiPopRoot();

    for (int i = 0; i < extra; i++) {
        const char *arg = (argv != NULL) ? argv[i] : NULL;
        if (arg == NULL) continue;
        ObjString *s = jaiStringNew(arg, strlen(arg));
        jaiPushRoot(OBJ_VAL(s));
        jaiListPush(list, OBJ_VAL(s));
        jaiPopRoot();
    }

    jaiDefineGlobal("__argv__", OBJ_VAL(list));
    jaiPopRoot();
    return list;
}

static bool isCallableValue(Value v) {
    if (!IS_OBJ(v)) return false;
    switch (OBJ_TYPE(v)) {
    case OBJ_CLOSURE:
    case OBJ_FUNCTION:
    case OBJ_NATIVE:
    case OBJ_BOUND:
        return true;
    default:
        return false;
    }
}

/* How many arguments `main` wants: spec §8.4 allows main() and main(args). */
static int calleeArity(Value v) {
    if (IS_CLOSURE(v)) return (int)AS_CLOSURE(v)->fn->arity;
    if (IS_FUNCTION(v)) return (int)AS_FUNCTION(v)->arity;
    if (IS_NATIVE(v)) return (int)AS_NATIVE(v)->minArity;
    if (IS_BOUND(v)) return calleeArity(AS_BOUND(v)->method);
    return 0;
}

static int exitCodeOf(Value result) {
    if (!IS_INT(result)) return 0;
    /* A process status is eight bits; wrap the way exit() does rather than
     * turning 256 into a silent success. */
    return (int)(AS_INT(result) & 0xFF);
}

static int callMain(ObjModule *module, ObjList *args) {
    ObjString *name = vm.strMain != NULL ? vm.strMain : jaiStringInternC("main");
    Value entry;
    if (!jaiModuleGet(module, name, &entry)) return 0;
    if (!isCallableValue(entry)) return 0;   /* a variable named main is not one */

    Value argument = OBJ_VAL(args);
    Value result = NULL_VAL;
    int argc = calleeArity(entry) >= 1 ? 1 : 0;

    /* Again here, not only before the module body: a top-level `env_or`
     * scanning its argument took the early tick, and main's loops then
     * waited out a whole interval. */
    jaiJitMainStarted();
    if (!jaiCallValue(entry, argc, &argument, &result)) {
        if (vm.hasException) {
            jaiReportUncaught(vm.pendingException);
            jaiClearException();
        }
        return 1;
    }
    return exitCodeOf(result);
}

static void reportTiming(double load, double run, double total) {
    fprintf(stderr, "jaithon: load %.3f ms | run %.3f ms | total %.3f ms\n",
            load * 1e3, run * 1e3, total * 1e3);
}


int jaiRunFile(const char *path, const JaiRunOptions *opts, int argc,
               char **argv) {
    if (vm.builtins == NULL) JAI_PANIC("jaiRunFile before jaiVMInit");

    setOptions(opts);
    ensurePathReady();

    const char *entry = (path != NULL && path[0] != '\0') ? path
                                                          : moduleOptions()->entryPath;
    if (entry == NULL || entry[0] == '\0') {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                           "no input file");
        (void)jaiDiagFlush(&gDiags, stderr);
        return 1;
    }
    if (moduleOptions()->checkOnly) return jaiCheckFile(entry, opts);

    char absolute[JAI_MAX_PATH];
    if (!jaiPathAbsolute(absolute, sizeof absolute, entry) ||
        !isRegularFile(absolute)) {
        (void)jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                           "cannot open `%s`", entry);
        (void)jaiDiagFlush(&gDiags, stderr);
        return 1;
    }

    double started = jaiClockMonotonic();

    ObjList *args = installArgv(absolute, argc, argv);
    if (!preludeDisabled()) (void)jaiLoadPrelude();

    maybeWarmFor(absolute, true);

    ObjString *pathKey = jaiStringIntern(absolute, strlen(absolute));
    ObjModule *module = createModule("__main__", pathKey);
    vm.mainModule = module;

    importStackPush("__main__", absolute);
    ObjFunction *body = moduleOptions()->selfHosted
                            ? selfHostedModuleBody(module, absolute)
                            : loadModuleBody(module, absolute);
    if (body == NULL) (void)jaiDiagFlush(&gDiags, stderr);
    double compiled = jaiClockMonotonic();

    bool ok = false;
    if (body != NULL) {
        jaiPushRoot(OBJ_VAL(body));
        jaiJitMainStarted();
        ok = runModuleBody(module, body);
        jaiPopRoot();
    }
    importStackPop();

    if (!ok) {
        module->state = MOD_FAILED;
        forgetModule(pathKey);
        if (vm.hasException) {
            jaiReportUncaught(vm.pendingException);
            jaiClearException();
        }
        if (moduleOptions()->verbose) {
            double now = jaiClockMonotonic();
            reportTiming(compiled - started, now - compiled, now - started);
        }
        return 1;
    }

    module->state = MOD_LOADED;
    int code = callMain(module, args);
    double finished = jaiClockMonotonic();

    if (moduleOptions()->verbose) {
        reportTiming(compiled - started, finished - compiled, finished - started);
    }
    return code;
}
