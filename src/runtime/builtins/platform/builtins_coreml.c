// __prim__.coreml_* primitives, running a model on the neural accelerator alongside GPU work.
#include "runtime/runtime.h"
#include "runtime/handles.h"
#include <stdint.h>
#include <string.h>

#include "native/native.h"
#include "vm/gc.h"

#define COREML_ERROR_BUFFER 1024

static bool requireModel(Value v, int index, const char *fnName, JaiCoreMLModel **out) {
    void *ptr = NULL;
    if (!jaiHandleGet(v, index, HANDLE_COREML_MODEL, fnName, &ptr)) return false;
    *out = (JaiCoreMLModel *)ptr;
    return true;
}

static bool nCoreMLOpen(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_STRING(args[0]))
        return jaiThrow(vm.cTypeError, "coreml_open() argument 1 is %s, expected a string",
                        jaiTypeNameStatic(args[0]));
    int64_t units;
    if (!jaiArgInt(args[1], 2, "coreml_open", &units)) return false;
    if (units < 0 || units > 3)
        return jaiThrow(vm.cValueError,
                        "coreml_open(): compute units must be 0 to 3, got %lld",
                        (long long)units);

    // A string someone appended to is a view with no NUL at its end, so copy it terminated.
    ObjString *pathStr = jaiStringTerminated(AS_STRING(args[0]));
    if (pathStr == NULL) return false;
    jaiGCPushRoot(OBJ_VAL((Obj *)pathStr));
    char trouble[COREML_ERROR_BUFFER];
    JaiCoreMLModel *model = jaiCoreMLOpen(pathStr->chars, (int)units,
                                          trouble, sizeof(trouble));
    jaiGCPopRoot();
    if (model == NULL) {
        return jaiThrow(vm.cRuntimeError, "coreml_open(): %s",
                        trouble[0] != '\0' ? trouble : "no CoreML on this machine");
    }
    *out = INT_VAL(jaiHandleAdd(HANDLE_COREML_MODEL, model));
    return true;
}

static bool nCoreMLClose(int argc, Value *args, Value *out) {
    (void)argc;
    JaiCoreMLModel *model;
    if (!requireModel(args[0], 1, "coreml_close", &model)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiCoreMLClose(model);
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLNames(int argc, Value *args, Value *out) {
    (void)argc;
    JaiCoreMLModel *model;
    int64_t outputs;
    if (!requireModel(args[0], 1, "coreml_names", &model)) return false;
    if (!jaiArgInt(args[1], 2, "coreml_names", &outputs)) return false;
    const int count = jaiCoreMLCount(model, outputs != 0);
    if (count < 0) return jaiThrow(vm.cRuntimeError, "coreml_names(): the model has no such side");

    ObjList *list = jaiListNew(count);
    if (list == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(list));
    for (int i = 0; i < count; i++) {
        const char *name = jaiCoreMLName(model, outputs != 0, i);
        ObjString *held = jaiStringInternC(name != NULL ? name : "");
        if (held == NULL) {
            jaiGCPopRoot();
            return false;
        }
        jaiListPush(list, OBJ_VAL(held));
    }
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nCoreMLShape(int argc, Value *args, Value *out) {
    (void)argc;
    JaiCoreMLModel *model;
    int64_t outputs, index;
    if (!requireModel(args[0], 1, "coreml_shape", &model)) return false;
    if (!jaiArgInt(args[1], 2, "coreml_shape", &outputs)) return false;
    if (!jaiArgInt(args[2], 3, "coreml_shape", &index)) return false;

    int64_t dims[8];
    const int rank = jaiCoreMLShape(model, outputs != 0, (int)index, dims, 8);
    ObjList *list = jaiListNew(rank > 0 ? rank : 0);
    if (list == NULL) return false;
    if (rank > 0) {
        if (!jaiListReserveExact(list, rank)) return false;
        for (int i = 0; i < rank; i++) jaiListPut(list, i, INT_VAL(dims[i]));
        list->count = rank;
        list->version++;
    }
    *out = OBJ_VAL(list);
    return true;
}

typedef struct {
    JaiGpuBuffer **buffers;
    size_t        *offsets;
    int64_t       *shapes;
    int           *ranks;
    int            count;
    int            dims;
} CoreMLSide;

static void releaseSide(CoreMLSide *side) {
    if (side->buffers != NULL) JAI_FREE_ARRAY(JaiGpuBuffer *, side->buffers, (size_t)side->count);
    if (side->offsets != NULL) JAI_FREE_ARRAY(size_t, side->offsets, (size_t)side->count);
    if (side->shapes != NULL) JAI_FREE_ARRAY(int64_t, side->shapes, (size_t)side->dims);
    if (side->ranks != NULL) JAI_FREE_ARRAY(int, side->ranks, (size_t)side->count);
    side->buffers = NULL;
    side->offsets = NULL;
    side->shapes = NULL;
    side->ranks = NULL;
}

static bool readSide(Value handles, Value shapes, int index, const char *fnName,
                     CoreMLSide *side) {
    ObjList *held;
    ObjList *sizes;
    if (!jaiArgList(handles, index, fnName, &held)) return false;
    if (!jaiArgList(shapes, index + 1, fnName, &sizes)) return false;
    if (held->count != sizes->count)
        return jaiThrow(vm.cValueError, "%s(): %d buffers against %d shapes",
                        fnName, held->count, sizes->count);

    side->count = held->count;
    side->dims = 0;
    for (int i = 0; i < sizes->count; i++) {
        if (!IS_LIST(jaiListGet(sizes, i)))
            return jaiThrow(vm.cTypeError, "%s(): shape %d is %s, expected a list",
                            fnName, i, jaiTypeNameStatic(jaiListGet(sizes, i)));
        side->dims += AS_LIST(jaiListGet(sizes, i))->count;
    }
    if (side->count == 0) return true;

    side->buffers = JAI_ALLOC(JaiGpuBuffer *, (size_t)side->count);
    side->offsets = JAI_ALLOC(size_t, (size_t)side->count);
    side->ranks = JAI_ALLOC(int, (size_t)side->count);
    side->shapes = side->dims > 0 ? JAI_ALLOC(int64_t, (size_t)side->dims) : NULL;

    int at = 0;
    for (int i = 0; i < side->count; i++) {
        JaiGpuBuffer *native = NULL;
        int64_t origin = 0;
        if (!jaiGpuBufferOf(jaiListGet(held, i), index, fnName, &native, &origin)) {
            releaseSide(side);
            return false;
        }
        side->buffers[i] = native;
        side->offsets[i] = (size_t)origin;
        ObjList *shape = AS_LIST(jaiListGet(sizes, i));
        side->ranks[i] = shape->count;
        for (int d = 0; d < shape->count; d++) {
            if (!IS_INT(jaiListGet(shape, d))) {
                releaseSide(side);
                return jaiThrow(vm.cTypeError, "%s(): shape %d holds a non-integer", fnName, i);
            }
            side->shapes[at++] = AS_INT(jaiListGet(shape, d));
        }
    }
    return true;
}

static bool nCoreMLRun(int argc, Value *args, Value *out) {
    (void)argc;
    JaiCoreMLModel *model;
    if (!requireModel(args[0], 1, "coreml_run", &model)) return false;

    CoreMLSide ins = {0};
    CoreMLSide outs = {0};
    if (!readSide(args[1], args[2], 2, "coreml_run", &ins)) return false;
    if (!readSide(args[3], args[4], 4, "coreml_run", &outs)) {
        releaseSide(&ins);
        return false;
    }

    char trouble[COREML_ERROR_BUFFER];
    const bool ok = jaiCoreMLRun(model, ins.buffers, ins.offsets, ins.shapes, ins.ranks,
                                 outs.buffers, outs.offsets, outs.shapes, outs.ranks,
                                 trouble, sizeof(trouble));
    releaseSide(&ins);
    releaseSide(&outs);
    if (!ok) {
        return jaiThrow(vm.cRuntimeError, "coreml_run(): %s",
                        trouble[0] != '\0' ? trouble : "the model did not run");
    }
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLStart(int argc, Value *args, Value *out) {
    (void)argc;
    JaiCoreMLModel *model;
    if (!requireModel(args[0], 1, "coreml_start", &model)) return false;

    CoreMLSide ins = {0};
    CoreMLSide outs = {0};
    if (!readSide(args[1], args[2], 2, "coreml_start", &ins)) return false;
    if (!readSide(args[3], args[4], 4, "coreml_start", &outs)) {
        releaseSide(&ins);
        return false;
    }
    char trouble[COREML_ERROR_BUFFER];
    JaiCoreMLTicket *ticket = jaiCoreMLStart(model, ins.buffers, ins.offsets, ins.shapes,
                                             ins.ranks, outs.buffers, outs.offsets,
                                             outs.shapes, outs.ranks, trouble, sizeof(trouble));
    releaseSide(&ins);
    releaseSide(&outs);
    if (ticket == NULL) {
        return jaiThrow(vm.cRuntimeError, "coreml_start(): %s",
                        trouble[0] != '\0' ? trouble : "the model would not start");
    }
    *out = INT_VAL(jaiHandleAdd(HANDLE_COREML_TICKET, ticket));
    return true;
}

static bool nCoreMLWait(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_TICKET, "coreml_wait", &ptr)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    char trouble[COREML_ERROR_BUFFER];
    const bool ok = jaiCoreMLWait((JaiCoreMLTicket *)ptr, trouble, sizeof(trouble));
    if (!ok) {
        return jaiThrow(vm.cRuntimeError, "coreml_wait(): %s",
                        trouble[0] != '\0' ? trouble : "the model did not finish");
    }
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLReady(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_TICKET, "coreml_ready", &ptr)) return false;
    *out = BOOL_VAL(jaiCoreMLTicketReady((JaiCoreMLTicket *)ptr));
    return true;
}

static bool nCoreMLDrop(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_TICKET, "coreml_drop", &ptr)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiCoreMLTicketDrop((JaiCoreMLTicket *)ptr);
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLDebugFail(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t count;
    if (!jaiArgInt(args[0], 1, "coreml_debug_fail", &count)) return false;
    jaiCoreMLDebugFail((int)count);
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLDebugHold(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t ms;
    if (!jaiArgInt(args[0], 1, "coreml_debug_hold", &ms)) return false;
    jaiCoreMLDebugHold((int)ms);
    *out = NULL_VAL;
    return true;
}

static bool nDeviceBacklog(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t device;
    if (!jaiArgInt(args[0], 1, "gpu_device_backlog", &device)) return false;
    double found[4];
    if (!jaiDeviceBacklog((int)device, found, 4))
        return jaiThrow(vm.cValueError, "gpu_device_backlog(): no device %lld", (long long)device);
    ObjList *list = jaiListNew(4);
    if (list == NULL) return false;
    for (int i = 0; i < 4; i++) jaiListPush(list, FLOAT_VAL(found[i]));
    *out = OBJ_VAL(list);
    return true;
}

static bool nDeviceWaitAll(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    jaiDeviceWaitAll();
    *out = NULL_VAL;
    return true;
}

static bool requireProgram(Value v, int index, const char *fnName, JaiMilProgram **out) {
    void *ptr = NULL;
    if (!jaiHandleGet(v, index, HANDLE_COREML_PROGRAM, fnName, &ptr)) return false;
    *out = (JaiMilProgram *)ptr;
    return true;
}

static bool idsOf(Value v, int index, const char *fnName, int **out, int *count) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return false;
    *count = list->count;
    *out = list->count > 0 ? JAI_ALLOC(int, (size_t)list->count) : NULL;
    for (int i = 0; i < list->count; i++) {
        if (!IS_INT(jaiListGet(list, i))) {
            if (*out != NULL) JAI_FREE_ARRAY(int, *out, (size_t)list->count);
            return jaiThrow(vm.cTypeError, "%s(): element %d of argument %d is not an integer",
                            fnName, i, index);
        }
        (*out)[i] = (int)AS_INT(jaiListGet(list, i));
    }
    return true;
}

static bool nCoreMLProgram(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_GRAPH_BUILDER, "coreml_program", &ptr)) return false;
    int *ins = NULL, *outs = NULL;
    int inCount = 0, outCount = 0;
    if (!idsOf(args[1], 2, "coreml_program", &ins, &inCount)) return false;
    if (!idsOf(args[2], 3, "coreml_program", &outs, &outCount)) {
        if (ins != NULL) JAI_FREE_ARRAY(int, ins, (size_t)inCount);
        return false;
    }
    JaiMilProgram *program = jaiMilTake((JaiGraphBuilder *)ptr, ins, inCount, outs, outCount);
    if (ins != NULL) JAI_FREE_ARRAY(int, ins, (size_t)inCount);
    if (outs != NULL) JAI_FREE_ARRAY(int, outs, (size_t)outCount);
    if (program == NULL) return jaiThrow(vm.cRuntimeError, "coreml_program(): no Core ML on this machine");
    *out = INT_VAL(jaiHandleAdd(HANDLE_COREML_PROGRAM, program));
    return true;
}

static bool nCoreMLProgramRefusal(int argc, Value *args, Value *out) {
    (void)argc;
    JaiMilProgram *program;
    if (!requireProgram(args[0], 1, "coreml_program_refusal", &program)) return false;
    const char *why = jaiMilRefusal(program);
    if (why == NULL) {
        *out = NULL_VAL;
        return true;
    }
    ObjString *text = jaiStringInternC(why);
    if (text == NULL) return false;
    *out = OBJ_VAL(text);
    return true;
}

static bool nCoreMLProgramDigest(int argc, Value *args, Value *out) {
    (void)argc;
    JaiMilProgram *program;
    int64_t half;
    if (!requireProgram(args[0], 1, "coreml_program_digest", &program)) return false;
    if (!jaiArgInt(args[1], 2, "coreml_program_digest", &half)) return false;
    char digest[80];
    char trouble[COREML_ERROR_BUFFER];
    if (!jaiMilDigest(program, (int)half, digest, sizeof(digest), trouble, sizeof(trouble))) {
        return jaiThrow(vm.cRuntimeError, "coreml_program_digest(): %s",
                        trouble[0] != '\0' ? trouble : "the program could not be written");
    }
    ObjString *text = jaiStringInternC(digest);
    if (text == NULL) return false;
    *out = OBJ_VAL(text);
    return true;
}

static bool nCoreMLProgramCompile(int argc, Value *args, Value *out) {
    (void)argc;
    JaiMilProgram *program;
    int64_t half;
    if (!requireProgram(args[0], 1, "coreml_program_compile", &program)) return false;
    if (!jaiArgInt(args[1], 2, "coreml_program_compile", &half)) return false;
    char path[4096];
    char trouble[COREML_ERROR_BUFFER];
    if (!jaiMilCompile(program, (int)half, path, sizeof(path), trouble, sizeof(trouble))) {
        return jaiThrow(vm.cRuntimeError, "coreml_program_compile(): %s",
                        trouble[0] != '\0' ? trouble : "the program would not compile");
    }
    ObjString *text = jaiStringInternC(path);
    if (text == NULL) return false;
    *out = OBJ_VAL(text);
    return true;
}

static bool nCoreMLProgramFree(int argc, Value *args, Value *out) {
    (void)argc;
    JaiMilProgram *program;
    if (!requireProgram(args[0], 1, "coreml_program_free", &program)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiCoreMLProgramRelease(program);
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLPrepare(int argc, Value *args, Value *out) {
    (void)argc;
    JaiMilProgram *program;
    int64_t half, units;
    if (!requireProgram(args[0], 1, "coreml_prepare", &program)) return false;
    if (!jaiArgInt(args[1], 2, "coreml_prepare", &half)) return false;
    if (!jaiArgInt(args[2], 3, "coreml_prepare", &units)) return false;
    if (units < 0 || units > 3)
        return jaiThrow(vm.cValueError, "coreml_prepare(): compute units must be 0 to 3, got %lld",
                        (long long)units);
    JaiCoreMLJob *job = jaiCoreMLPrepare(program, (int)half, (int)units);
    if (job == NULL) return jaiThrow(vm.cRuntimeError, "coreml_prepare(): no Core ML on this machine");
    *out = INT_VAL(jaiHandleAdd(HANDLE_COREML_JOB, job));
    return true;
}

static bool nCoreMLJobReady(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_JOB, "coreml_job_ready", &ptr)) return false;
    *out = BOOL_VAL(jaiCoreMLJobReady((JaiCoreMLJob *)ptr));
    return true;
}

static bool nCoreMLJobTake(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_JOB, "coreml_job_take", &ptr)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    char path[4096];
    char trouble[COREML_ERROR_BUFFER];
    double seconds = 0.0;
    JaiCoreMLModel *model = jaiCoreMLJobTake((JaiCoreMLJob *)ptr, path, sizeof path, &seconds,
                                             trouble, sizeof trouble);
    if (model == NULL) {
        return jaiThrow(vm.cRuntimeError, "coreml_job_take(): %s",
                        trouble[0] != '\0' ? trouble : "the program could not be prepared");
    }
    ObjList *list = jaiListNew(3);
    if (list == NULL) {
        jaiCoreMLClose(model);
        return false;
    }
    jaiGCPushRoot(OBJ_VAL(list));
    ObjString *text = jaiStringInternC(path);
    if (text == NULL) {
        jaiGCPopRoot();
        jaiCoreMLClose(model);
        return false;
    }
    jaiListPush(list, OBJ_VAL(text));
    jaiListPush(list, INT_VAL(jaiHandleAdd(HANDLE_COREML_MODEL, model)));
    jaiListPush(list, FLOAT_VAL(seconds));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nCoreMLJobDrop(int argc, Value *args, Value *out) {
    (void)argc;
    void *ptr = NULL;
    if (!jaiHandleGet(args[0], 1, HANDLE_COREML_JOB, "coreml_job_drop", &ptr)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiCoreMLJobDrop((JaiCoreMLJob *)ptr);
    *out = NULL_VAL;
    return true;
}

static bool nCoreMLCompileCount(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = INT_VAL(jaiMilCompileCount());
    return true;
}

static bool nCoreMLCachePrune(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = INT_VAL(jaiMilCachePruneNow());
    return true;
}

static bool nCoreMLDevices(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_STRING(args[0]))
        return jaiThrow(vm.cTypeError, "coreml_devices() argument 1 is %s, expected a string",
                        jaiTypeNameStatic(args[0]));
    int64_t units;
    if (!jaiArgInt(args[1], 2, "coreml_devices", &units)) return false;
    ObjString *pathStr = jaiStringTerminated(AS_STRING(args[0]));
    if (pathStr == NULL) return false;
    jaiGCPushRoot(OBJ_VAL((Obj *)pathStr));
    double found[6];
    char trouble[COREML_ERROR_BUFFER];
    const bool ok = jaiCoreMLDevices(pathStr->chars, (int)units, found, trouble, sizeof(trouble));
    jaiGCPopRoot();
    if (!ok) {
        return jaiThrow(vm.cRuntimeError, "coreml_devices(): %s",
                        trouble[0] != '\0' ? trouble : "no compute plan on this machine");
    }
    ObjList *list = jaiListNew(6);
    if (list == NULL) return false;
    for (int i = 0; i < 6; i++) jaiListPush(list, FLOAT_VAL(found[i]));
    *out = OBJ_VAL(list);
    return true;
}

void jaiRegisterCoreMLPrimitives(void) {
    jaiDefineNative("__prim__.coreml_program",         nCoreMLProgram,        3, 3);
    jaiDefineNative("__prim__.coreml_program_refusal", nCoreMLProgramRefusal, 1, 1);
    jaiDefineNative("__prim__.coreml_program_digest",  nCoreMLProgramDigest,  2, 2);
    jaiDefineNative("__prim__.coreml_program_compile", nCoreMLProgramCompile, 2, 2);
    jaiDefineNative("__prim__.coreml_program_free",    nCoreMLProgramFree,    1, 1);
    jaiDefineNative("__prim__.coreml_compile_count",   nCoreMLCompileCount,   0, 0);
    jaiDefineNative("__prim__.coreml_cache_prune",     nCoreMLCachePrune,     0, 0);
    jaiDefineNative("__prim__.coreml_devices",         nCoreMLDevices,        2, 2);
    jaiDefineNative("__prim__.coreml_open",  nCoreMLOpen,  2, 2);
    jaiDefineNative("__prim__.coreml_close", nCoreMLClose, 1, 1);
    jaiDefineNative("__prim__.coreml_names", nCoreMLNames, 2, 2);
    jaiDefineNative("__prim__.coreml_shape", nCoreMLShape, 3, 3);
    jaiDefineNative("__prim__.coreml_run",   nCoreMLRun,   5, 5);
    jaiDefineNative("__prim__.coreml_start", nCoreMLStart, 5, 5);
    jaiDefineNative("__prim__.coreml_wait",  nCoreMLWait,  1, 1);
    jaiDefineNative("__prim__.coreml_ready", nCoreMLReady, 1, 1);
    jaiDefineNative("__prim__.coreml_drop",  nCoreMLDrop,  1, 1);
    jaiDefineNative("__prim__.coreml_debug_fail", nCoreMLDebugFail, 1, 1);
    jaiDefineNative("__prim__.coreml_debug_hold", nCoreMLDebugHold, 1, 1);
    jaiDefineNative("__prim__.gpu_device_backlog",  nDeviceBacklog, 1, 1);
    jaiDefineNative("__prim__.coreml_wait_all", nDeviceWaitAll, 0, 0);
    jaiDefineNative("__prim__.coreml_prepare",   nCoreMLPrepare, 3, 3);
    jaiDefineNative("__prim__.coreml_job_ready", nCoreMLJobReady, 1, 1);
    jaiDefineNative("__prim__.coreml_job_take",  nCoreMLJobTake, 1, 1);
    jaiDefineNative("__prim__.coreml_job_drop",  nCoreMLJobDrop, 1, 1);
}
