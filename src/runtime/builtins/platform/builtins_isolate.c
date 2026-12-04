// Isolate, channel and shared Atomic, Mutex and Condition primitives behind std.isolate.

#include <stdlib.h>
#include <string.h>

#include "runtime/runtime.h"
#include "runtime/builtins/collections/builtins_seq.h"
#include "runtime/isolate.h"
#include "runtime/isolate_chan.h"
#include "runtime/isolate_spawn.h"
#include "runtime/isolate_sync.h"

static bool throwClosed(const char *what) {
    ObjClass *k = vm.cChannelClosed != NULL ? vm.cChannelClosed : vm.cRuntimeError;
    return jaiThrow(k, "%s on a closed channel", what);
}

static bool throwInterrupted(void) { return jaiThrow(vm.cRuntimeError, "interrupted"); }

static bool gpuMainOnly(int argc, Value *args, Value *out) {
    (void)argc; (void)args; (void)out;
    return jaiThrow(vm.cRuntimeError,
                    "GPU calls are main-isolate only until per-isolate device contexts land");
}

static bool guiMainOnly(int argc, Value *args, Value *out) {
    (void)argc; (void)args; (void)out;
    return jaiThrow(vm.cRuntimeError, "GUI and camera calls are main-isolate only");
}

JaiNativeFn jaiMainIsolateOnly(const char *name, JaiNativeFn fn) {
    static const char *const gpu[] = { "__prim__.gpu_", "__prim__.graph_", "__prim__.coreml_" };
    static const char *const gui[] = { "__prim__.gui_", "__prim__.camera_" };
    static const char *const hostOnly[] = {
        "__prim__.gpu_host_svd", "__prim__.gpu_host_qr", "__prim__.gpu_host_eigh",
        "__prim__.gpu_host_eig", "__prim__.gpu_host_lu_factor", "__prim__.gpu_host_lu_solve",
        "__prim__.gpu_host_cholesky",
    };
    for (size_t i = 0; i < sizeof hostOnly / sizeof hostOnly[0]; i++)
        if (strcmp(name, hostOnly[i]) == 0) return fn;
    for (size_t i = 0; i < sizeof gpu / sizeof gpu[0]; i++)
        if (strncmp(name, gpu[i], strlen(gpu[i])) == 0) return gpuMainOnly;
    for (size_t i = 0; i < sizeof gui / sizeof gui[0]; i++)
        if (strncmp(name, gui[i], strlen(gui[i])) == 0) return guiMainOnly;
    return fn;
}

void jaiIsolateWarmProcess(void) {
    jaiStrMethodsWarm();
    jaiBytesMethodsWarm();
    jaiCrcWarm();
}

static bool jaiArgShared(Value v, int index, const char *fnName, uint32_t kind, JaiShared **out) {
    if (!IS_SHARED(v) || AS_SHARED(v)->ref->kind != kind)
        return jaiThrow(vm.cTypeError, "%s() argument %d: expected a %s, got %s",
                        fnName, index, jaiSharedKindName(kind),
                        IS_SHARED(v) ? jaiSharedKindName(AS_SHARED(v)->ref->kind)
                                     : jaiTypeNameStatic(v));
    *out = AS_SHARED(v)->ref;
    return true;
}

static bool wrap(JaiShared *ref, Value *out) {
    *out = OBJ_VAL(jaiSharedNew(ref));
    return true;
}

static bool pair(bool flag, Value v, Value *out) {
    Value items[2] = { BOOL_VAL(flag), v };
    jaiPushRoot(v);
    *out = OBJ_VAL(jaiTupleNew(items, 2));
    jaiPopRoot();
    return true;
}

static bool timeoutArg(Value v, int index, const char *fnName, uint64_t *deadline) {
    if (IS_NULL(v)) {
        *deadline = 0;
        return true;
    }
    int64_t ms;
    if (!jaiArgInt(v, index, fnName, &ms)) return false;
    *deadline = jaiDeadlineAfterMs(ms < 0 ? 0 : ms);
    return true;
}

static bool topLevelTarget(Value fn, const char *what, char *path, size_t size, ObjString **name) {
    static const char kNeedTop[] =
        "%s needs a top-level function; closures that capture variables "
        "cannot move between isolates";
    if (!IS_CLOSURE(fn)) return jaiThrow(vm.cTypeError, kNeedTop, what);
    ObjClosure *c = AS_CLOSURE(fn);
    if (c->upvalueCount != 0 || c->fn->module == NULL || c->fn->name == NULL)
        return jaiThrow(vm.cTypeError, kNeedTop, what);
    Value bound;
    if (!jaiTableGet(&c->fn->module->globals, OBJ_VAL(c->fn->name), &bound) ||
        !IS_CLOSURE(bound) || AS_CLOSURE(bound)->fn != c->fn)
        return jaiThrow(vm.cTypeError, kNeedTop, what);
    if (!jaiSourcePathOf(c->fn->module, path, size))
        return jaiThrow(vm.cTypeError,
                        "%s: '%s' is defined in a module with no source file, "
                        "so a new isolate cannot load it", what, c->fn->name->chars);
    *name = c->fn->name;
    return true;
}

static bool nIsolateSpawn(int argc, Value *args, Value *out) {
    if (!jaiIsolateEntryStarted())
        return jaiThrow(vm.cRuntimeError,
                        "spawn() ran at the top level of a module that a new isolate "
                        "is loading; guard it with `if is_main() { ... }`");
    char path[JAI_MAX_PATH];
    ObjString *fnName;
    if (!topLevelTarget(args[0], "spawn()", path, sizeof path, &fnName)) return false;
    if (!IS_LIST(args[1]))
        return jaiThrow(vm.cTypeError, "isolate_spawn() argument 2: expected list, got %s",
                        jaiTypeNameStatic(args[1]));
    const char *name = NULL;
    if (!IS_NULL(args[2])) {
        ObjString *s;
        if (!jaiArgString(args[2], 3, "isolate_spawn", &s)) return false;
        name = s->chars;
    }
    int64_t priority = 0, stackMb = 8, cores = JAI_CORES_ANY;
    if (!IS_NULL(args[3]) && !jaiArgInt(args[3], 4, "isolate_spawn", &priority)) return false;
    if (!IS_NULL(args[4]) && !jaiArgInt(args[4], 5, "isolate_spawn", &stackMb)) return false;
    if (argc > 5 && !IS_NULL(args[5]) && !jaiArgInt(args[5], 6, "isolate_spawn", &cores)) return false;
    if (cores < JAI_CORES_ANY || cores > JAI_CORES_EFFICIENCY)
        return jaiThrow(vm.cValueError, "spawn(): unknown cores value %lld", (long long)cores);
    if (stackMb < 1 || stackMb > 4096)
        return jaiThrow(vm.cValueError, "spawn(): stack_mb must be between 1 and 4096, got %lld",
                        (long long)stackMb);

    JaiMsg *msg = jaiMsgEncode(args[1], "argument");
    if (msg == NULL) return false;
    JaiIsolateTask *t = jaiIsolateSpawn(path, fnName->chars, msg, name, (int)priority, (int)cores,
                                        (size_t)stackMb << 20);
    if (t == NULL) {
        jaiMsgFree(msg);
        return jaiThrow(vm.cOSError, "spawn(): the operating system refused to start a thread");
    }
    return wrap((JaiShared *)t, out);
}

static bool raiseRemote(const char *type, const char *message, const char *traceback) {
    char text[1024];
    snprintf(text, sizeof text, "%s: %s", type, message);
    if (vm.cIsolateError == NULL) return jaiThrow(vm.cRuntimeError, "%s", text);
    Value exc = jaiMakeException(vm.cIsolateError, text);
    jaiPushRoot(exc);
    ObjInstance *inst = AS_INSTANCE(exc);
    struct { const char *field; const char *text; } extra[] = {
        { "remote_type", type }, { "remote_traceback", traceback },
    };
    for (size_t i = 0; i < 2; i++) {
        int slot = jaiClassFieldSlot(inst->klass, jaiStringInternC(extra[i].field));
        if (slot < 0) continue;
        ObjString *s = jaiStringNew(extra[i].text, strlen(extra[i].text));
        inst->fields[slot] = OBJ_VAL(s);
    }
    jaiPopRoot();
    return jaiThrowValue(exc);
}

static bool finishJoin(JaiIsolateTask *t, Value *out) {
    const char *type, *message = NULL, *traceback = NULL;
    if (!jaiIsolateOutcome(t, out, &type, &message, &traceback)) return false;
    if (type != NULL) return raiseRemote(type, message, traceback);
    return true;
}

static bool nIsolateJoin(int argc, Value *args, Value *out) {
    (void)argc;
    JaiShared *ref;
    if (!jaiArgShared(args[0], 1, "isolate_join", JAI_SHARED_ISOLATE, &ref)) return false;
    JaiIsolateTask *t = (JaiIsolateTask *)ref;
    if (jaiIsolateWait(t, 0) == JAI_WAIT_INTERRUPTED) return throwInterrupted();
    return finishJoin(t, out);
}

static bool nIsolateJoinTimeout(int argc, Value *args, Value *out) {
    (void)argc;
    JaiShared *ref;
    uint64_t deadline;
    if (!jaiArgShared(args[0], 1, "isolate_join_timeout", JAI_SHARED_ISOLATE, &ref)) return false;
    if (!timeoutArg(args[1], 2, "isolate_join_timeout", &deadline)) return false;
    JaiIsolateTask *t = (JaiIsolateTask *)ref;
    JaiWait w = jaiIsolateWait(t, deadline);
    if (w == JAI_WAIT_INTERRUPTED) return throwInterrupted();
    if (w == JAI_WAIT_TIMEOUT) return pair(false, NULL_VAL, out);
    Value v;
    if (!finishJoin(t, &v)) return false;
    return pair(true, v, out);
}

static bool nIsolateAlive(int argc, Value *args, Value *out) {
    (void)argc;
    JaiShared *ref;
    if (!jaiArgShared(args[0], 1, "isolate_alive", JAI_SHARED_ISOLATE, &ref)) return false;
    *out = BOOL_VAL(!jaiIsolateTaskDone((JaiIsolateTask *)ref));
    return true;
}

static bool nIsolateHandleId(int argc, Value *args, Value *out) {
    (void)argc;
    JaiShared *ref;
    if (!jaiArgShared(args[0], 1, "isolate_handle_id", JAI_SHARED_ISOLATE, &ref)) return false;
    *out = INT_VAL(jaiIsolateTaskId((JaiIsolateTask *)ref));
    return true;
}

static bool nIsolateHandleName(int argc, Value *args, Value *out) {
    (void)argc;
    JaiShared *ref;
    if (!jaiArgShared(args[0], 1, "isolate_handle_name", JAI_SHARED_ISOLATE, &ref)) return false;
    const char *name = jaiIsolateTaskName((JaiIsolateTask *)ref);
    *out = OBJ_VAL(jaiStringNew(name, strlen(name)));
    return true;
}

static bool nIsolateId(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    *out = INT_VAL(jaiIsolateCurrentId());
    return true;
}

static bool nIsolateIsMain(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    *out = BOOL_VAL(jaiIsMainIsolate());
    return true;
}

static bool nIsolateBindErrors(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_CLASS(args[0]) || !IS_CLASS(args[1]))
        return jaiThrow(vm.cTypeError, "isolate_bind_errors() expects two classes");
    vm.cIsolateError = AS_CLASS(args[0]);
    vm.cChannelClosed = AS_CLASS(args[1]);
    *out = NULL_VAL;
    return true;
}

static bool chanArg(Value v, const char *fnName, JaiChannel **out) {
    JaiShared *ref;
    if (!jaiArgShared(v, 1, fnName, JAI_SHARED_CHANNEL, &ref)) return false;
    *out = (JaiChannel *)ref;
    return true;
}

static bool nChanNew(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t capacity, policy = JAI_CHAN_BLOCK;
    if (!jaiArgInt(args[0], 1, "chan_new", &capacity)) return false;
    if (argc >= 2 && !IS_NULL(args[1]) && !jaiArgInt(args[1], 2, "chan_new", &policy))
        return false;
    if (capacity < 1 || capacity > (1 << 24))
        return jaiThrow(vm.cValueError, "channel capacity must be between 1 and %d, got %lld",
                        1 << 24, (long long)capacity);
    if (policy < JAI_CHAN_BLOCK || policy > JAI_CHAN_DROP_NEWEST)
        return jaiThrow(vm.cValueError, "unknown channel policy %lld", (long long)policy);
    return wrap((JaiShared *)jaiChannelNew((uint32_t)capacity, (uint8_t)policy), out);
}

typedef union {
    JaiMsg  msg;
    uint8_t bytes[sizeof(JaiMsg) + JAI_MSG_SMALL];
} MsgBox;

static bool sendOn(Value chan, Value v, bool block, const char *fnName, Value *out) {
    JaiChannel *c;
    if (!chanArg(chan, fnName, &c)) return false;
    MsgBox box;
    JaiMsg *msg = jaiChannelHasInline(c) ? jaiMsgEncodeSmall(v, "message", &box.msg)
                                         : jaiMsgEncode(v, "message");
    if (msg == NULL) return false;
    JaiMsg *dropped = NULL;
    JaiChanResult r = jaiChannelSend(c, msg, block, 0, &dropped);
    jaiMsgFree(dropped);
    switch (r) {
    case JAI_CHAN_OK:
        *out = BOOL_VAL(true);
        return true;
    case JAI_CHAN_DROPPED:
        *out = BOOL_VAL(false);
        return true;
    case JAI_CHAN_FULL:
        jaiMsgFree(msg);
        *out = BOOL_VAL(false);
        return true;
    case JAI_CHAN_CLOSED:
        jaiMsgFree(msg);
        return throwClosed("send");
    default:
        jaiMsgFree(msg);
        return throwInterrupted();
    }
}

static bool nChanSend(int argc, Value *args, Value *out) {
    (void)argc;
    if (!sendOn(args[0], args[1], true, "chan_send", out)) return false;
    *out = NULL_VAL;
    return true;
}

static bool nChanTrySend(int argc, Value *args, Value *out) {
    (void)argc;
    return sendOn(args[0], args[1], false, "chan_try_send", out);
}

static bool decodeOwned(JaiMsg *msg, Value *out) {
    bool ok = jaiMsgDecode(msg, out);
    jaiMsgFree(msg);
    return ok;
}

static bool nChanRecv(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    if (!chanArg(args[0], "chan_recv", &c)) return false;
    JaiMsg *msg;
    MsgBox box;
    switch (jaiChannelRecv(c, &msg, &box.msg, true, 0)) {
    case JAI_CHAN_OK:     return decodeOwned(msg, out);
    case JAI_CHAN_CLOSED: return throwClosed("recv");
    default:              return throwInterrupted();
    }
}

static bool nChanNext(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    if (!chanArg(args[0], "chan_next", &c)) return false;
    JaiMsg *msg;
    MsgBox box;
    switch (jaiChannelRecv(c, &msg, &box.msg, true, 0)) {
    case JAI_CHAN_OK:     return decodeOwned(msg, out);
    case JAI_CHAN_CLOSED: *out = NULL_VAL; return true;
    default:              return throwInterrupted();
    }
}

static bool recvPair(JaiChannel *c, bool block, uint64_t deadline, const char *what, Value *out) {
    JaiMsg *msg;
    MsgBox box;
    Value v;
    switch (jaiChannelRecv(c, &msg, &box.msg, block, deadline)) {
    case JAI_CHAN_OK:
        if (!decodeOwned(msg, &v)) return false;
        return pair(true, v, out);
    case JAI_CHAN_EMPTY:
    case JAI_CHAN_TIMEOUT:
        return pair(false, NULL_VAL, out);
    case JAI_CHAN_CLOSED:
        return throwClosed(what);
    default:
        return throwInterrupted();
    }
}

static bool nChanTryRecv(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    if (!chanArg(args[0], "chan_try_recv", &c)) return false;
    return recvPair(c, false, 0, "try_recv", out);
}

static bool nChanRecvTimeout(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    uint64_t deadline;
    if (!chanArg(args[0], "chan_recv_timeout", &c)) return false;
    if (!timeoutArg(args[1], 2, "chan_recv_timeout", &deadline)) return false;
    return recvPair(c, true, deadline, "recv_timeout", out);
}

static bool nChanClose(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    if (!chanArg(args[0], "chan_close", &c)) return false;
    jaiChannelClose(c);
    *out = NULL_VAL;
    return true;
}

static bool nChanLen(int argc, Value *args, Value *out) {
    (void)argc;
    JaiChannel *c;
    if (!chanArg(args[0], "chan_len", &c)) return false;
    *out = INT_VAL(jaiChannelLen(c));
    return true;
}

static bool nChanSelect(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *list;
    uint64_t deadline;
    if (!jaiArgList(args[0], 1, "chan_select", &list)) return false;
    if (!timeoutArg(args[1], 2, "chan_select", &deadline)) return false;
    if (list->count == 0) return jaiThrow(vm.cValueError, "select() needs at least one channel");
    JaiChannel *stackChans[16];
    JaiChannel **chans = list->count <= 16 ? stackChans
                                           : (JaiChannel **)malloc(sizeof(JaiChannel *) * (size_t)list->count);
    if (chans == NULL) JAI_PANIC("out of memory in select");
    int n = list->count;
    for (int i = 0; i < n; i++) {
        Value item = jaiListGet(list, i);
        if (!IS_SHARED(item) || AS_SHARED(item)->ref->kind != JAI_SHARED_CHANNEL) {
            if (chans != stackChans) free(chans);
            return jaiThrow(vm.cTypeError, "select() item %d is a %s, not a channel", i,
                            jaiTypeNameStatic(item));
        }
        chans[i] = (JaiChannel *)AS_SHARED(item)->ref;
    }
    JaiChanResult status;
    int index = jaiChannelSelect(chans, n, deadline, &status);
    if (chans != stackChans) free(chans);
    if (status == JAI_CHAN_INTERRUPTED) return throwInterrupted();
    *out = INT_VAL(index);
    return true;
}

static bool atomicArg(Value v, const char *fnName, JaiSharedAtomic **out) {
    JaiShared *ref;
    if (!jaiArgShared(v, 1, fnName, JAI_SHARED_ATOMIC, &ref)) return false;
    *out = (JaiSharedAtomic *)ref;
    return true;
}

static Value atomicValue(const JaiSharedAtomic *a, int64_t bits) {
    if (!a->isFloat) return INT_VAL(bits);
    double d;
    memcpy(&d, &bits, 8);
    return FLOAT_VAL(d);
}

static bool atomicBits(const JaiSharedAtomic *a, Value v, int index, const char *fnName,
                       int64_t *bits) {
    if (!a->isFloat) return jaiArgInt(v, index, fnName, bits);
    double d;
    if (!jaiArgNumber(v, index, fnName, &d)) return false;
    memcpy(bits, &d, 8);
    return true;
}

static bool nAtomicNew(int argc, Value *args, Value *out) {
    Value initial = argc >= 1 ? args[0] : INT_VAL(0);
    if (!IS_INT(initial) && !IS_FLOAT(initial))
        return jaiThrow(vm.cTypeError, "Atomic holds an int or a float, not %s",
                        jaiTypeNameStatic(initial));
    return wrap((JaiShared *)jaiSharedAtomicNew(initial), out);
}

static bool nAtomicLoad(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedAtomic *a;
    if (!atomicArg(args[0], "shared_atomic_load", &a)) return false;
    *out = atomicValue(a, atomic_load(&a->bits));
    return true;
}

static bool nAtomicStore(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedAtomic *a;
    int64_t bits;
    if (!atomicArg(args[0], "shared_atomic_store", &a)) return false;
    if (!atomicBits(a, args[1], 2, "shared_atomic_store", &bits)) return false;
    atomic_store(&a->bits, bits);
    *out = NULL_VAL;
    return true;
}

static bool nAtomicExchange(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedAtomic *a;
    int64_t bits;
    if (!atomicArg(args[0], "shared_atomic_exchange", &a)) return false;
    if (!atomicBits(a, args[1], 2, "shared_atomic_exchange", &bits)) return false;
    *out = atomicValue(a, atomic_exchange(&a->bits, bits));
    return true;
}

static bool nAtomicAdd(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedAtomic *a;
    if (!atomicArg(args[0], "shared_atomic_add", &a)) return false;
    if (!a->isFloat) {
        int64_t delta;
        if (!jaiArgInt(args[1], 2, "shared_atomic_add", &delta)) return false;
        *out = INT_VAL(atomic_fetch_add(&a->bits, delta) + delta);
        return true;
    }
    double delta;
    if (!jaiArgNumber(args[1], 2, "shared_atomic_add", &delta)) return false;
    int64_t seen = atomic_load(&a->bits);
    for (;;) {
        double now;
        memcpy(&now, &seen, 8);
        double next = now + delta;
        int64_t nextBits;
        memcpy(&nextBits, &next, 8);
        if (atomic_compare_exchange_weak(&a->bits, &seen, nextBits)) {
            *out = FLOAT_VAL(next);
            return true;
        }
    }
}

static bool nAtomicCas(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedAtomic *a;
    int64_t expected, desired;
    if (!atomicArg(args[0], "shared_atomic_cas", &a)) return false;
    if (!atomicBits(a, args[1], 2, "shared_atomic_cas", &expected)) return false;
    if (!atomicBits(a, args[2], 3, "shared_atomic_cas", &desired)) return false;
    *out = BOOL_VAL(atomic_compare_exchange_strong(&a->bits, &expected, desired));
    return true;
}

static bool mutexArg(Value v, int index, const char *fnName, JaiSharedMutex **out) {
    JaiShared *ref;
    if (!jaiArgShared(v, index, fnName, JAI_SHARED_MUTEX, &ref)) return false;
    *out = (JaiSharedMutex *)ref;
    return true;
}

static bool condArg(Value v, const char *fnName, JaiSharedCond **out) {
    JaiShared *ref;
    if (!jaiArgShared(v, 1, fnName, JAI_SHARED_COND, &ref)) return false;
    *out = (JaiSharedCond *)ref;
    return true;
}

static bool nMutexNew(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    return wrap((JaiShared *)jaiSharedMutexNew(), out);
}

static bool nMutexLock(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedMutex *m;
    if (!mutexArg(args[0], 1, "shared_mutex_lock", &m)) return false;
    if (jaiSharedMutexLock(m, 0) == JAI_WAIT_INTERRUPTED) return throwInterrupted();
    *out = NULL_VAL;
    return true;
}

static bool nMutexTryLock(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedMutex *m;
    if (!mutexArg(args[0], 1, "shared_mutex_try_lock", &m)) return false;
    *out = BOOL_VAL(jaiSharedMutexTry(m));
    return true;
}

static bool nMutexUnlock(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedMutex *m;
    if (!mutexArg(args[0], 1, "shared_mutex_unlock", &m)) return false;
    if (!jaiSharedMutexUnlock(m))
        return jaiThrow(vm.cRuntimeError, "unlock of a Mutex that is not locked");
    *out = NULL_VAL;
    return true;
}

static bool nCondNew(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    return wrap((JaiShared *)jaiSharedCondNew(), out);
}

static bool condWait(Value *args, uint64_t deadline, const char *fnName, Value *out) {
    JaiSharedCond *c;
    JaiSharedMutex *m;
    if (!condArg(args[0], fnName, &c) || !mutexArg(args[1], 2, fnName, &m)) return false;
    JaiWait w = jaiSharedCondWait(c, m, deadline);
    if (w == JAI_WAIT_INTERRUPTED) return throwInterrupted();
    *out = BOOL_VAL(w == JAI_WAIT_OK);
    return true;
}

static bool nCondWait(int argc, Value *args, Value *out) {
    (void)argc;
    if (!condWait(args, 0, "shared_cond_wait", out)) return false;
    *out = NULL_VAL;
    return true;
}

static bool nCondWaitTimeout(int argc, Value *args, Value *out) {
    (void)argc;
    uint64_t deadline;
    if (!timeoutArg(args[2], 3, "shared_cond_wait_timeout", &deadline)) return false;
    return condWait(args, deadline, "shared_cond_wait_timeout", out);
}

static bool nCondNotify(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedCond *c;
    if (!condArg(args[0], "shared_cond_notify", &c)) return false;
    jaiSharedCondNotify(c, false);
    *out = NULL_VAL;
    return true;
}

static bool nCondNotifyAll(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedCond *c;
    if (!condArg(args[0], "shared_cond_notify_all", &c)) return false;
    jaiSharedCondNotify(c, true);
    *out = NULL_VAL;
    return true;
}

static bool nBufferNew(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t nbytes;
    if (!jaiArgInt(args[0], 1, "shared_buffer_new", &nbytes)) return false;
    if (nbytes < 0 || nbytes > ((int64_t)1 << 40))
        return jaiThrow(vm.cValueError, "SharedBuffer size must be between 0 and 2**40 bytes, got %lld",
                        (long long)nbytes);
    JaiSharedBuffer *b = jaiSharedBufferNew((size_t)nbytes);
    if (b == NULL) return jaiThrow(vm.cOSError, "cannot map %lld bytes of shared memory", (long long)nbytes);
    return wrap(&b->base, out);
}

static bool nBufferFromBytes(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "shared_buffer_from_bytes(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    ObjBytes *src = AS_BYTES(args[0]);
    JaiSharedBuffer *b = jaiSharedBufferNew((size_t)src->length);
    if (b == NULL) return jaiThrow(vm.cOSError, "cannot map %u bytes of shared memory", src->length);
    if (src->length > 0) memcpy(b->data, src->data, src->length);
    return wrap(&b->base, out);
}

static bool bufferArg(Value v, const char *fnName, JaiSharedBuffer **out) {
    JaiShared *ref;
    if (!jaiArgShared(v, 1, fnName, JAI_SHARED_BUFFER, &ref)) return false;
    *out = (JaiSharedBuffer *)ref;
    return true;
}

static bool nBufferLen(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedBuffer *b;
    if (!bufferArg(args[0], "shared_buffer_len", &b)) return false;
    *out = INT_VAL((int64_t)b->size);
    return true;
}

static bool nBufferLive(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    *out = INT_VAL(jaiSharedBufferLive());
    return true;
}

static bool nBufferView(int argc, Value *args, Value *out) {
    (void)argc;
    JaiSharedBuffer *b;
    int64_t stg, offset, count;
    if (!bufferArg(args[0], "shared_view", &b)) return false;
    if (!jaiArgInt(args[1], 2, "shared_view", &stg) || !jaiArgInt(args[2], 3, "shared_view", &offset) ||
        !jaiArgInt(args[3], 4, "shared_view", &count))
        return false;
    if (stg != LIST_STORE_I64 && stg != LIST_STORE_F64 && stg != LIST_STORE_U8)
        return jaiThrow(vm.cValueError, "shared_view(): unknown element storage %lld", (long long)stg);
    int64_t width = (int64_t)jaiListStoreWidth((uint8_t)stg);
    int64_t size = (int64_t)b->size;
    if (offset < 0 || offset > size || offset % width != 0)
        return jaiThrow(vm.cValueError,
                        "view offset %lld must be a multiple of %lld within the buffer's %lld bytes",
                        (long long)offset, (long long)width, (long long)size);
    if (count < 0) count = (size - offset) / width;
    if (count > (size - offset) / width || count > INT32_MAX)
        return jaiThrow(vm.cValueError, "a view of %lld elements from byte %lld overruns the buffer's %lld bytes",
                        (long long)count, (long long)offset, (long long)size);
    *out = OBJ_VAL(jaiListNewView(b, (uint8_t)stg, (size_t)offset, (int)count));
    return true;
}

static bool viewSlot(Value v, Value index, const char *fnName, ObjList **list, int64_t **slot) {
    if (!IS_LIST(v) || !AS_LIST(v)->external ||
        (AS_LIST(v)->stg != LIST_STORE_I64 && AS_LIST(v)->stg != LIST_STORE_F64))
        return jaiThrow(vm.cTypeError, "%s() argument 1: expected an i64 or f64 shared view, got %s",
                        fnName, jaiTypeNameStatic(v));
    int at;
    *list = AS_LIST(v);
    if (!jaiSeqIndexArg(index, 2, fnName, (*list)->count, &at)) return false;
    *slot = (int64_t *)(*list)->items + at;
    return true;
}

static Value viewValue(const ObjList *l, int64_t bits) {
    if (l->stg == LIST_STORE_I64) return INT_VAL(bits);
    double d;
    memcpy(&d, &bits, 8);
    return FLOAT_VAL(d);
}

static bool viewBits(const ObjList *l, Value v, int index, const char *fnName, int64_t *bits) {
    if (l->stg == LIST_STORE_I64) return jaiArgInt(v, index, fnName, bits);
    double d;
    if (!jaiArgNumber(v, index, fnName, &d)) return false;
    memcpy(bits, &d, 8);
    return true;
}

static bool nViewLoad(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *l;
    int64_t *slot;
    if (!viewSlot(args[0], args[1], "atomic_load", &l, &slot)) return false;
    *out = viewValue(l, __atomic_load_n(slot, __ATOMIC_SEQ_CST));
    return true;
}

static bool nViewStore(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *l;
    int64_t *slot, bits;
    if (!viewSlot(args[0], args[1], "atomic_store", &l, &slot)) return false;
    if (!viewBits(l, args[2], 3, "atomic_store", &bits)) return false;
    __atomic_store_n(slot, bits, __ATOMIC_SEQ_CST);
    *out = NULL_VAL;
    return true;
}

static bool nViewExchange(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *l;
    int64_t *slot, bits;
    if (!viewSlot(args[0], args[1], "atomic_exchange", &l, &slot)) return false;
    if (!viewBits(l, args[2], 3, "atomic_exchange", &bits)) return false;
    *out = viewValue(l, __atomic_exchange_n(slot, bits, __ATOMIC_SEQ_CST));
    return true;
}

static bool nViewCas(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *l;
    int64_t *slot, expected, desired;
    if (!viewSlot(args[0], args[1], "atomic_cas", &l, &slot)) return false;
    if (!viewBits(l, args[2], 3, "atomic_cas", &expected)) return false;
    if (!viewBits(l, args[3], 4, "atomic_cas", &desired)) return false;
    *out = BOOL_VAL(__atomic_compare_exchange_n(slot, &expected, desired, false, __ATOMIC_SEQ_CST,
                                                __ATOMIC_SEQ_CST));
    return true;
}

static bool nViewAdd(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *l;
    int64_t *slot;
    if (!viewSlot(args[0], args[1], "atomic_add", &l, &slot)) return false;
    if (l->stg == LIST_STORE_I64) {
        int64_t delta;
        if (!jaiArgInt(args[2], 3, "atomic_add", &delta)) return false;
        *out = INT_VAL(__atomic_add_fetch(slot, delta, __ATOMIC_SEQ_CST));
        return true;
    }
    double delta;
    if (!jaiArgNumber(args[2], 3, "atomic_add", &delta)) return false;
    int64_t seen = __atomic_load_n(slot, __ATOMIC_RELAXED);
    for (;;) {
        double now, next;
        memcpy(&now, &seen, 8);
        next = now + delta;
        int64_t nextBits;
        memcpy(&nextBits, &next, 8);
        if (__atomic_compare_exchange_n(slot, &seen, nextBits, true, __ATOMIC_SEQ_CST,
                                        __ATOMIC_RELAXED)) {
            *out = FLOAT_VAL(next);
            return true;
        }
    }
}

static bool nSharedClass(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_CLASS(args[0]))
        return jaiThrow(vm.cTypeError, "@shared applies to a class, not %s", jaiTypeNameStatic(args[0]));
    ObjList *specs;
    if (!jaiArgList(args[1], 2, "shared_class", &specs)) return false;
    ObjClass *atomicClass = NULL;
    Value found;
    if (vm.cIsolateError != NULL && vm.cIsolateError->module != NULL &&
        jaiTableGet(&vm.cIsolateError->module->globals, OBJ_VAL(jaiStringInternC("atomic")), &found) &&
        IS_CLASS(found))
        atomicClass = AS_CLASS(found);
    if (!jaiSharedClassBind(AS_CLASS(args[0]), specs, atomicClass)) return false;
    *out = NULL_VAL;
    return true;
}

static bool nPerformanceCores(int argc, Value *args, Value *out) {
    (void)argc; (void)args;
    *out = INT_VAL(jaiPerformanceCoreCount());
    return true;
}

static bool nFnRef(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *what;
    if (!jaiArgString(args[1], 2, "isolate_fn_ref", &what)) return false;
    char path[JAI_MAX_PATH];
    ObjString *name;
    if (!topLevelTarget(args[0], what->chars, path, sizeof path, &name)) return false;
    Value items[2] = { OBJ_VAL(jaiStringNew(path, strlen(path))), OBJ_VAL(name) };
    jaiPushRoot(items[0]);
    *out = OBJ_VAL(jaiTupleNew(items, 2));
    jaiPopRoot();
    return true;
}

static bool nFnResolve(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path, *name;
    if (!jaiArgString(args[0], 1, "isolate_fn_resolve", &path) ||
        !jaiArgString(args[1], 2, "isolate_fn_resolve", &name))
        return false;
    ObjModule *m = jaiIsolateModuleFor(path->chars);
    if (m == NULL) {
        if (vm.hasException) return false;
        return jaiThrow(vm.cImportError, "cannot load '%s' in a pool worker", path->chars);
    }
    if (!jaiModuleGet(m, jaiStringIntern(name->chars, name->length), out) || !IS_CLOSURE(*out))
        return jaiThrow(vm.cNameError, "'%s' is not a top-level function of '%s'", name->chars,
                        path->chars);
    return true;
}

void jaiRegisterIsolatePrimitives(void) {
    jaiDefineNative("__prim__.isolate_spawn",        nIsolateSpawn,       5, 6);
    jaiDefineNative("__prim__.isolate_performance_cores", nPerformanceCores, 0, 0);
    jaiDefineNative("__prim__.isolate_join",         nIsolateJoin,        1, 1);
    jaiDefineNative("__prim__.isolate_join_timeout", nIsolateJoinTimeout, 2, 2);
    jaiDefineNative("__prim__.isolate_alive",        nIsolateAlive,       1, 1);
    jaiDefineNative("__prim__.isolate_handle_id",    nIsolateHandleId,    1, 1);
    jaiDefineNative("__prim__.isolate_handle_name",  nIsolateHandleName,  1, 1);
    jaiDefineNative("__prim__.isolate_id",           nIsolateId,          0, 0);
    jaiDefineNative("__prim__.isolate_is_main",      nIsolateIsMain,      0, 0);
    jaiDefineNative("__prim__.isolate_bind_errors",  nIsolateBindErrors,  2, 2);

    jaiDefineNative("__prim__.chan_new",          nChanNew,         1, 2);
    jaiDefineNative("__prim__.chan_send",         nChanSend,        2, 2);
    jaiDefineNative("__prim__.chan_try_send",     nChanTrySend,     2, 2);
    jaiDefineNative("__prim__.chan_recv",         nChanRecv,        1, 1);
    jaiDefineNative("__prim__.chan_next",         nChanNext,        1, 1);
    jaiDefineNative("__prim__.chan_try_recv",     nChanTryRecv,     1, 1);
    jaiDefineNative("__prim__.chan_recv_timeout", nChanRecvTimeout, 2, 2);
    jaiDefineNative("__prim__.chan_close",        nChanClose,       1, 1);
    jaiDefineNative("__prim__.chan_len",          nChanLen,         1, 1);
    jaiDefineNative("__prim__.chan_select",       nChanSelect,      2, 2);

    jaiDefineNative("__prim__.shared_atomic_new",      nAtomicNew,      0, 1);
    jaiDefineNative("__prim__.shared_atomic_load",     nAtomicLoad,     1, 1);
    jaiDefineNative("__prim__.shared_atomic_store",    nAtomicStore,    2, 2);
    jaiDefineNative("__prim__.shared_atomic_exchange", nAtomicExchange, 2, 2);
    jaiDefineNative("__prim__.shared_atomic_add",      nAtomicAdd,      2, 2);
    jaiDefineNative("__prim__.shared_atomic_cas",      nAtomicCas,      3, 3);

    jaiDefineNative("__prim__.shared_mutex_new",      nMutexNew,     0, 0);
    jaiDefineNative("__prim__.shared_mutex_lock",     nMutexLock,    1, 1);
    jaiDefineNative("__prim__.shared_mutex_try_lock", nMutexTryLock, 1, 1);
    jaiDefineNative("__prim__.shared_mutex_unlock",   nMutexUnlock,  1, 1);

    jaiDefineNative("__prim__.shared_cond_new",          nCondNew,         0, 0);
    jaiDefineNative("__prim__.shared_cond_wait",         nCondWait,        2, 2);
    jaiDefineNative("__prim__.shared_cond_wait_timeout", nCondWaitTimeout, 3, 3);
    jaiDefineNative("__prim__.shared_cond_notify",       nCondNotify,      1, 1);
    jaiDefineNative("__prim__.shared_cond_notify_all",   nCondNotifyAll,   1, 1);

    jaiDefineNative("__prim__.shared_buffer_new",   nBufferNew,    1, 1);
    jaiDefineNative("__prim__.shared_buffer_from_bytes", nBufferFromBytes, 1, 1);
    jaiDefineNative("__prim__.shared_buffer_len",   nBufferLen,    1, 1);
    jaiDefineNative("__prim__.shared_buffer_live",  nBufferLive,   0, 0);
    jaiDefineNative("__prim__.shared_view",         nBufferView,   4, 4);
    jaiDefineNative("__prim__.shared_view_load",    nViewLoad,     2, 2);
    jaiDefineNative("__prim__.shared_view_store",   nViewStore,    3, 3);
    jaiDefineNative("__prim__.shared_view_exchange", nViewExchange, 3, 3);
    jaiDefineNative("__prim__.shared_view_cas",     nViewCas,      4, 4);
    jaiDefineNative("__prim__.shared_view_add",     nViewAdd,      3, 3);
    jaiDefineNative("__prim__.shared_class",        nSharedClass,  2, 2);
    jaiDefineNative("__prim__.isolate_fn_ref",      nFnRef,        2, 2);
    jaiDefineNative("__prim__.isolate_fn_resolve",  nFnResolve,    2, 2);
}
