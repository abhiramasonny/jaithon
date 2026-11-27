/* module_internal.h — glue shared by the module-loading translation units. */
#ifndef JAI_MODULE_INTERNAL_H
#define JAI_MODULE_INTERNAL_H

#include "runtime/runtime.h"
#include "boot/seed.h"

#define JAI_MODULE_EXT ".jai"
#define JAI_PACKAGE_FILE "mod.jai"

#define JAI_SELF_HOSTED_MODULE "jaithon.compile"

/* -- module.c, used by module_path.c --------------------------------- */

bool importFailure(JaiDiagCode code, ObjClass *klass, const char *fmt, ...)
    JAI_PRINTF(3, 4);

/* -- module.c, used by module_seed.c, module_selfhost.c, module_run.c and
 *    module_check.c ---------------------------------------------------- */

const JaiRunOptions *moduleOptions(void);
void setOptions(const JaiRunOptions *opts);

uint8_t *cacheReadForLoad(const char *path, size_t *length);
bool maybeWarmFor(const char *path, bool entry);
ObjFunction *loadModuleBody(ObjModule *module, const char *path);
ObjModule *importCompilerInWindow(void);

void importStackPush(const char *name, const char *path);
void importStackPop(void);
ObjModule *createModule(const char *name, ObjString *pathKey);
void forgetModule(ObjString *pathKey);
bool runModuleBody(ObjModule *module, ObjFunction *body);

/* -- module_seed.c, used by module.c --------------------------------- */

const JaiSeedEntry *seedStandsInFor(const char *path, uint64_t hash);
bool seedStandsInForFile(const char *path);

/* -- module_selfhost.c, used by module_run.c and module_check.c ------- */

bool selfHostedCheck(const char *source, size_t length, const char *path,
                     ObjModule *module, uint64_t hash, int optLevel);
ObjFunction *selfHostedModuleBody(ObjModule *module, const char *path);

/* -- module_path.c, used by module.c ----------------------------------- */

void ensurePathReady(void);

bool isRegularFile(const char *path);

bool storeResolved(char *out, size_t outSize, const char *candidate);

void resolveMemoForgetAll(void);

const char *displayName(const char *dotted);

/* -- module_cache.c, used by module.c ---------------------------------- */

bool traceLoads(void);

bool seedDisabled(void);

uint32_t cacheFlagsFor(const CodegenOptions *opts, bool selfHosted);

bool cacheFlagsMatch(const char *sourcePath, uint32_t flags);
bool jaiCacheFlagsMatchBuffer(const uint8_t *head, size_t length,
                              uint32_t flags);

/* The source hash an image's header records; false when it has no header. */
bool jaicRecordedHash(const uint8_t *data, size_t size, uint64_t *out);

const char *jaicRejectionReason(const uint8_t *data, size_t size,
                                uint64_t expectedHash, char *buf,
                                size_t bufSize);

#endif /* JAI_MODULE_INTERNAL_H */
