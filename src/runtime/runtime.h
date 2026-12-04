/* Builtins, the import machinery, and the top-level driver declarations. */
#ifndef JAI_RUNTIME_H
#define JAI_RUNTIME_H

#include "vm/vm.h"

typedef struct {
    int  optLevel;
    bool debugInfo;
    bool stripAsserts;
    bool emitTailCalls;
} CodegenOptions;

CodegenOptions jaiCodegenDefaults(void);

/* maxArity of -1 means variadic */
void jaiDefineNative(const char *name, JaiNativeFn fn, int minArity, int maxArity);
void jaiDefineGlobal(const char *name, Value value);

bool jaiArgInt(Value v, int index, const char *fnName, int64_t *out);
bool jaiArgFloat(Value v, int index, const char *fnName, double *out);
bool jaiArgNumber(Value v, int index, const char *fnName, double *out);
bool jaiArgBool(Value v, int index, const char *fnName, bool *out);
bool jaiArgString(Value v, int index, const char *fnName, ObjString **out);
bool jaiArgList(Value v, int index, const char *fnName, ObjList **out);
bool jaiArgDict(Value v, int index, const char *fnName, ObjDict **out);
bool jaiArgCallable(Value v, int index, const char *fnName);

void jaiRegisterCoreBuiltins(void);
void jaiRegisterMathPrimitives(void);
void jaiRegisterStringPrimitives(void);
void jaiRegisterJsonPrimitives(void);
void jaiRegisterListPrimitives(void);
void jaiRegisterDictPrimitives(void);
void jaiRegisterIOPrimitives(void);
void jaiRegisterOSPrimitives(void);
void jaiRegisterProcessPrimitives(void);
void jaiRegisterTtyPrimitives(void);
void jaiRegisterCanvasPrimitives(void);
void jaiRegisterCompressPrimitives(void);
void jaiRegisterTimePrimitives(void);
void jaiRegisterClockPrimitives(void);
void jaiRegisterNetPrimitives(void);
void jaiRegisterShmPrimitives(void);
void jaiRegisterRandomPrimitives(void);
void jaiRegisterThreadPrimitives(void);
void jaiRegisterGCPrimitives(void);
void jaiRegisterReflectPrimitives(void);
void jaiRegisterGuiPrimitives(void);
void jaiRegisterCameraPrimitives(void);
void jaiRegisterGpuPrimitives(void);
void jaiRegisterHostPrimitives(void);
void jaiRegisterGraphPrimitives(void);
void jaiRegisterGpuReplayPrimitives(void);
void jaiRegisterGpuLaunchPrimitives(void);
void jaiRegisterRenderPrimitives(void);
void jaiRegisterVideoPrimitives(void);
void jaiRegisterCoreMLPrimitives(void);
void jaiRegisterTierPrimitives(void);
struct JaiGpuBuffer;
bool jaiGpuBufferOf(Value v, int index, const char *fnName,
                    struct JaiGpuBuffer **buffer, int64_t *origin);
bool jaiThrowGpuFailure(const char *fnName);
void jaiRegisterAllBuiltins(void);

bool jaiBuiltinMethod(Value receiver, ObjString *name, Value *out);

void jaiRegisterErrorClasses(void);
Value jaiMakeException(ObjClass *klass, const char *message);

typedef struct {
    const char    *entryPath;
    CodegenOptions codegen;
    bool           useCache;
    bool           writeCache;
    bool           selfHosted;
    bool           checkOnly;
    bool           verbose;
} JaiRunOptions;

JaiRunOptions jaiRunDefaults(void);

void       jaiModulePathInit(const char *execDir);
void       jaiModulePathAdd(const char *dir);
/* Completes the lazily built search path. Call before reading vm.modulePath. */
void       jaiModulePathComplete(void);
bool       jaiResolveModulePath(const char *dottedName, const char *fromDir,
                                char *out, size_t outSize);
bool       jaiResolveModulePathQuiet(const char *dottedName, const char *fromDir,
                                     char *out, size_t outSize);
ObjModule *jaiImportModule(const char *dottedName, const char *fromDir);

ObjModule *jaiImportFrontEndModule(const char *dottedName);

ObjFunction *jaiCompileSource(const char *source, size_t length,
                              const char *path, ObjModule *module,
                              const CodegenOptions *opts);
ObjFunction *jaiCompileSourceIn(const char *source, size_t length,
                                const char *path, ObjModule *module,
                                const CodegenOptions *opts,
                                const char *sourceDir);

void jaiModuleNameFor(const char *path, char *out, size_t outSize);

/* Set by check: skips the bytecode optimiser for a body that is thrown away. */
extern bool jaiSkipBodyOptimise;

ObjFunction *jaiSelfHostedCompileInto(const char *source, size_t length,
                                      const char *path, ObjModule *module,
                                      uint64_t hash, int optLevel);

int jaiRunFile(const char *path, const JaiRunOptions *opts, int argc,
               char **argv);
int jaiCheckFile(const char *path, const JaiRunOptions *opts);
void jaiImportGraphFree(void);

bool jaiLoadPrelude(void);

const JaiRunOptions *jaiRunOptionsCurrent(void);
void       jaiRunOptionsAdopt(const JaiRunOptions *opts);
char     **jaiModulePathUserDirs(int *count);
void       jaiModulePathRelease(void);
ObjModule *jaiImportPath(const char *path);
ObjModule *jaiModuleByPath(const char *path);
ObjModule *jaiIsolateEnterModule(const char *path);
void       jaiModulesReleaseIsolate(void);
void       jaiFrontEndIdentityExport(void);
void       jaiRuntimeReleaseIsolate(void);
void       jaiNativeCacheRelease(void);
void       jaiRegisterIsolatePrimitives(void);
JaiNativeFn jaiMainIsolateOnly(const char *name, JaiNativeFn fn);
void       jaiStrMethodsWarm(void);
void       jaiBytesMethodsWarm(void);
void       jaiCrcWarm(void);

#endif /* JAI_RUNTIME_H */
