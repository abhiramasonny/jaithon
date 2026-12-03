// Isolates: one VM per OS thread, started from a top-level function and joined for its encoded result.

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread/qos.h>
#else
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "runtime/isolate.h"
#include "runtime/isolate_spawn.h"
#include "runtime/isolate_sync.h"
#include "common/diag.h"
#include "boot/seed.h"

static _Atomic int64_t sNextIsolateId = 1;
static _Thread_local int64_t sIsolateId;
static _Thread_local bool sEntryStarted;
static pthread_once_t sWarmOnce = PTHREAD_ONCE_INIT;

struct JaiIsolateTask {
    JaiShared        base;
    _Atomic uint32_t done;
    int64_t          id;
    char            *name;
    char            *entryPath;
    char            *fnName;
    JaiRunOptions    run;
    bool             gcStress;
    unsigned         gcStressEvery;
    bool             debugGC;
    bool             releaseMode;
    int              optLevel;
    char           **userDirs;
    int              userDirCount;
    JaiMsg          *args;
    int              priority;
    size_t           stackBytes;
    bool             ok;
    JaiMsg          *result;
    char            *errType;
    char            *errMessage;
    char            *errTraceback;
};

static void destroyTask(JaiShared *s) {
    JaiIsolateTask *t = (JaiIsolateTask *)s;
    free(t->name);
    free(t->entryPath);
    free(t->fnName);
    for (int i = 0; i < t->userDirCount; i++) free(t->userDirs[i]);
    free(t->userDirs);
    jaiMsgFree(t->args);
    jaiMsgFree(t->result);
    free(t->errType);
    free(t->errMessage);
    free(t->errTraceback);
    free(t);
}

int64_t jaiIsolateCurrentId(void) { return sIsolateId; }

bool jaiIsolateEntryStarted(void) { return jaiIsMainIsolate() || sEntryStarted; }

int64_t jaiIsolateTaskId(const JaiIsolateTask *t) { return t->id; }

const char *jaiIsolateTaskName(const JaiIsolateTask *t) { return t->name; }

bool jaiIsolateTaskDone(JaiIsolateTask *t) {
    return atomic_load_explicit(&t->done, memory_order_acquire) != 0;
}

static void applyPriority(int priority) {
#if defined(__APPLE__)
    switch (priority) {
    case JAI_PRIORITY_HIGH:
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        break;
    case JAI_PRIORITY_REALTIME: {
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        double perMs = 1e6 * (double)tb.denom / (double)tb.numer;
        thread_time_constraint_policy_data_t p;
        p.period = (uint32_t)(1.0 * perMs);
        p.computation = (uint32_t)(0.5 * perMs);
        p.constraint = (uint32_t)(1.0 * perMs);
        p.preemptible = 1;
        (void)thread_policy_set(pthread_mach_thread_np(pthread_self()),
                                THREAD_TIME_CONSTRAINT_POLICY,
                                (thread_policy_t)&p,
                                THREAD_TIME_CONSTRAINT_POLICY_COUNT);
        break;
    }
    case JAI_PRIORITY_BACKGROUND:
        (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        break;
    default:
        break;
    }
#else
    pid_t tid = (pid_t)syscall(SYS_gettid);
    switch (priority) {
    case JAI_PRIORITY_REALTIME: {
        struct sched_param sp = { .sched_priority = 50 };
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0)
            (void)setpriority(PRIO_PROCESS, (id_t)tid, -10);
        break;
    }
    case JAI_PRIORITY_HIGH:
        (void)setpriority(PRIO_PROCESS, (id_t)tid, -5);
        break;
    case JAI_PRIORITY_BACKGROUND:
        (void)setpriority(PRIO_PROCESS, (id_t)tid, 10);
        break;
    default:
        break;
    }
#endif
}

static void nameThread(const char *name) {
    char shortName[16];
    snprintf(shortName, sizeof shortName, "%s", name);
#if defined(__APPLE__)
    (void)pthread_setname_np(shortName);
#else
    (void)pthread_setname_np(pthread_self(), shortName);
#endif
}

static void recordFailure(JaiIsolateTask *t) {
    Value exc = vm.pendingException;
    jaiDescribeUncaught(exc, &t->errType, &t->errMessage, &t->errTraceback);
    jaiClearException();
}

static void runEntry(JaiIsolateTask *t) {
    ObjModule *module = jaiIsolateEnterModule(t->entryPath);
    if (module == NULL) {
        if (!vm.hasException)
            (void)jaiThrow(vm.cImportError, "cannot load '%s' in the new isolate", t->entryPath);
        recordFailure(t);
        return;
    }
    Value fn;
    ObjString *name = jaiStringIntern(t->fnName, strlen(t->fnName));
    if (!jaiModuleGet(module, name, &fn) || !IS_CLOSURE(fn)) {
        (void)jaiThrow(vm.cNameError, "'%s' is not a top-level function of '%s' in the new isolate",
                       t->fnName, t->entryPath);
        recordFailure(t);
        return;
    }
    jaiPushRoot(fn);
    Value args;
    if (!jaiMsgDecode(t->args, &args)) {
        jaiPopRoot();
        recordFailure(t);
        return;
    }
    jaiMsgFree(t->args);
    t->args = NULL;
    jaiPushRoot(args);
    ObjList *list = AS_LIST(args);
    Value *argv = jaiListBox(list);
    sEntryStarted = true;
    Value out = NULL_VAL;
    bool ok = jaiCallValue(fn, list->count, argv, &out);
    jaiPopRoots(2);
    if (!ok) {
        recordFailure(t);
        return;
    }
    jaiPushRoot(out);
    t->result = jaiMsgEncode(out, "the result");
    jaiPopRoot();
    if (t->result == NULL) {
        recordFailure(t);
        return;
    }
    t->ok = true;
}

static void *isolateMain(void *arg) {
    JaiIsolateTask *t = (JaiIsolateTask *)arg;
    applyPriority(t->priority);
    nameThread(t->name);

    JaiIsolate *iso = (JaiIsolate *)mmap(NULL, sizeof(JaiIsolate), PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANON, -1, 0);
    if (iso == MAP_FAILED) JAI_PANIC("cannot map a new isolate");
    jaiIsolateInitFields(iso);
    jaiIsoBindThread(&iso->core);
    sIsolateId = t->id;

    jaiDiagInit(&gDiags);
    vm.gcStress = t->gcStress;
    vm.gcStressEvery = t->gcStressEvery;
    vm.debugGC = t->debugGC;
    vm.releaseMode = t->releaseMode;
    vm.optLevel = t->optLevel;
    jaiVMInit();
    jaiModulePathInit(NULL);
    for (int i = 0; i < t->userDirCount; i++) {
        jaiModulePathAdd(t->userDirs[i]);
        free(t->userDirs[i]);
    }
    free(t->userDirs);
    t->userDirs = NULL;
    t->userDirCount = 0;
    jaiRunOptionsAdopt(&t->run);

    runEntry(t);

    jaiIsolateReleaseAll();
    jaiIsoBindThread(NULL);
    munmap(iso, sizeof(JaiIsolate));
    atomic_fetch_sub(&jaiLiveIsolates, 1);

    atomic_store_explicit(&t->done, 1, memory_order_release);
    jaiFutexWake(&t->done, true);
    jaiSharedRelease(&t->base);
    return NULL;
}

static void warmProcess(void) {
    for (size_t i = 0; i < jaiSeedCount(); i++) (void)jaiSeedFind(jaiSeedModuleAt(i));
    jaiFrontEndIdentityExport();
    jaiIsolateWarmProcess();
}

JaiIsolateTask *jaiIsolateSpawn(const char *entryPath, const char *fnName, JaiMsg *args,
                                const char *name, int priority, size_t stackBytes) {
    (void)pthread_once(&sWarmOnce, warmProcess);

    JaiIsolateTask *t = (JaiIsolateTask *)calloc(1, sizeof *t);
    if (t == NULL) JAI_PANIC("out of memory spawning an isolate");
    atomic_init(&t->base.refs, 2);
    t->base.kind = JAI_SHARED_ISOLATE;
    t->base.destroy = destroyTask;
    t->id = atomic_fetch_add(&sNextIsolateId, 1);
    if (name != NULL && name[0] != '\0') {
        t->name = strdup(name);
    } else {
        char fallback[64];
        snprintf(fallback, sizeof fallback, "isolate-%lld", (long long)t->id);
        t->name = strdup(fallback);
    }
    t->entryPath = strdup(entryPath);
    t->fnName = strdup(fnName);
    t->run = *jaiRunOptionsCurrent();
    t->run.entryPath = NULL;
    t->gcStress = vm.gcStress;
    t->gcStressEvery = vm.gcStressEvery;
    t->debugGC = vm.debugGC;
    t->releaseMode = vm.releaseMode;
    t->optLevel = vm.optLevel;
    t->userDirs = jaiModulePathUserDirs(&t->userDirCount);
    t->args = args;
    t->priority = priority;
    t->stackBytes = stackBytes;

    atomic_fetch_add(&jaiLiveIsolates, 1);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&attr, stackBytes);
    pthread_t thread;
    int rc = pthread_create(&thread, &attr, isolateMain, t);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        atomic_fetch_sub(&jaiLiveIsolates, 1);
        t->args = NULL;
        atomic_store(&t->base.refs, 1);
        jaiSharedRelease(&t->base);
        return NULL;
    }
    return t;
}

JaiWait jaiIsolateWait(JaiIsolateTask *t, uint64_t deadline) {
    while (!jaiIsolateTaskDone(t)) {
        JaiWait w = jaiWaitSlice(&t->done, 0, deadline);
        if (w != JAI_WAIT_OK) return w;
    }
    return JAI_WAIT_OK;
}

bool jaiIsolateOutcome(JaiIsolateTask *t, Value *out, const char **type,
                       const char **message, const char **traceback) {
    if (t->ok) {
        *type = NULL;
        return jaiMsgDecode(t->result, out);
    }
    *type = t->errType != NULL ? t->errType : "Error";
    *message = t->errMessage != NULL ? t->errMessage : "";
    *traceback = t->errTraceback != NULL ? t->errTraceback : "";
    *out = NULL_VAL;
    return true;
}

void jaiRuntimeReleaseIsolate(void) {
    jaiNativeCacheRelease();
    jaiModulesReleaseIsolate();
    jaiMsgReleaseScratch();
    jaiSourceFreeAll();
    jaiDiagFree(&gDiags);
}
