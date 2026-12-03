// Starting an isolate on its own thread and collecting what its entry function returned or raised.
#ifndef JAI_ISOLATE_SPAWN_H
#define JAI_ISOLATE_SPAWN_H

#include "runtime/isolate.h"
#include "runtime/isolate_sync.h"

enum {
    JAI_PRIORITY_NORMAL = 0,
    JAI_PRIORITY_HIGH = 1,
    JAI_PRIORITY_REALTIME = 2,
    JAI_PRIORITY_BACKGROUND = 3,
};

enum { JAI_CORES_ANY = 0, JAI_CORES_PERFORMANCE = 1, JAI_CORES_EFFICIENCY = 2 };

typedef struct JaiIsolateTask JaiIsolateTask;

JaiIsolateTask *jaiIsolateSpawn(const char *entryPath, const char *fnName, JaiMsg *args,
                                const char *name, int priority, int cores, size_t stackBytes);
JaiWait     jaiIsolateWait(JaiIsolateTask *t, uint64_t deadline);
bool        jaiIsolateTaskDone(JaiIsolateTask *t);
bool        jaiIsolateOutcome(JaiIsolateTask *t, Value *out, const char **type,
                              const char **message, const char **traceback);
int64_t     jaiIsolateTaskId(const JaiIsolateTask *t);
const char *jaiIsolateTaskName(const JaiIsolateTask *t);
int64_t     jaiIsolateCurrentId(void);
bool        jaiIsolateEntryStarted(void);
int         jaiPerformanceCoreCount(void);

#endif
