// __prim__.gpu_record_* and gpu_program_* primitives: record a run of kernel dispatches once and replay it.

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "native/native.h"
#include "vm/gc.h"

#define PROGRAM_MAX_SLOTS 256

static bool requireProgram(Value v, int index, const char *fnName, JaiGpuProgram **out) {
    void *ptr = NULL;
    if (!jaiHandleGet(v, index, HANDLE_GPU_PROGRAM, fnName, &ptr)) return false;
    *out = (JaiGpuProgram *)ptr;
    return true;
}

static bool slotsOf(Value v, int index, const char *fnName, JaiGpuBuffer **buffers,
                    size_t *offsets, int *count) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return false;
    if (list->count > PROGRAM_MAX_SLOTS)
        return jaiThrow(vm.cValueError, "%s(): at most %d buffers, got %d", fnName,
                        PROGRAM_MAX_SLOTS, list->count);
    for (int i = 0; i < list->count; i++) {
        int64_t origin = 0;
        if (!jaiGpuBufferOf(jaiListGet(list, i), index, fnName, &buffers[i], &origin))
            return false;
        offsets[i] = (size_t)origin * sizeof(float);
    }
    *count = list->count;
    return true;
}

static bool nGpuRecordBegin(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    if (!requireGpu("gpu_record_begin")) return false;
    *out = BOOL_VAL(jaiGpuRecordBegin());
    return true;
}

static bool nGpuRecordOverlap(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(jaiGpuRecordOverlap());
    return true;
}

static bool nGpuRecordEnd(int argc, Value *args, Value *out) {
    (void)argc;
    JaiGpuBuffer *buffers[PROGRAM_MAX_SLOTS];
    size_t offsets[PROGRAM_MAX_SLOTS];
    int count = 0;
    const char *why = NULL;
    if (!slotsOf(args[0], 1, "gpu_record_end", buffers, offsets, &count)) {
        (void)jaiGpuRecordEnd(NULL, NULL, 0, &why);
        return false;
    }
    JaiGpuProgram *program = jaiGpuRecordEnd(buffers, offsets, count, &why);
    if (program == NULL) {
        *out = OBJ_VAL(jaiStringInternC(why != NULL ? why : "the recording failed"));
        return true;
    }
    *out = INT_VAL(jaiHandleAdd(HANDLE_GPU_PROGRAM, program));
    return true;
}

static bool nGpuProgramRun(int argc, Value *args, Value *out) {
    (void)argc;
    JaiGpuProgram *program;
    if (!requireProgram(args[0], 1, "gpu_program_run", &program)) return false;
    JaiGpuBuffer *buffers[PROGRAM_MAX_SLOTS];
    size_t offsets[PROGRAM_MAX_SLOTS];
    int count = 0;
    if (!slotsOf(args[1], 2, "gpu_program_run", buffers, offsets, &count)) return false;
    if (!jaiGpuProgramRun(program, buffers, offsets, count)) {
        const char *why = jaiGpuTakeError();
        if (why != NULL && why[0] != '\0')
            return jaiThrow(vm.cRuntimeError, "gpu_program_run(): %s", why);
        return jaiThrow(vm.cRuntimeError,
                        "gpu_program_run(): the program was not given the buffers it was "
                        "recorded with");
    }
    *out = NULL_VAL;
    return true;
}

static bool nGpuProgramLength(int argc, Value *args, Value *out) {
    (void)argc;
    JaiGpuProgram *program;
    if (!requireProgram(args[0], 1, "gpu_program_length", &program)) return false;
    *out = INT_VAL(jaiGpuProgramLength(program));
    return true;
}

static bool nGpuProgramFree(int argc, Value *args, Value *out) {
    (void)argc;
    JaiGpuProgram *program;
    if (!requireProgram(args[0], 1, "gpu_program_free", &program)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiGpuProgramFree(program);
    *out = NULL_VAL;
    return true;
}

void jaiRegisterGpuReplayPrimitives(void) {
    jaiDefineNative("__prim__.gpu_record_begin",   nGpuRecordBegin,   0, 0);
    jaiDefineNative("__prim__.gpu_record_overlap", nGpuRecordOverlap, 0, 0);
    jaiDefineNative("__prim__.gpu_record_end",     nGpuRecordEnd,     1, 1);
    jaiDefineNative("__prim__.gpu_program_run",    nGpuProgramRun,    2, 2);
    jaiDefineNative("__prim__.gpu_program_length", nGpuProgramLength, 1, 1);
    jaiDefineNative("__prim__.gpu_program_free",   nGpuProgramFree,   1, 1);
}
