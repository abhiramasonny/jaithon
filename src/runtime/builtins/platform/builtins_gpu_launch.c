// GPU-backed typed lists (items in a shared MTLBuffer) and asynchronous launches of compiled kernels.

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "vm/gc.h"

#define LAUNCH_ERROR_BUFFER 4096

typedef struct {
    ObjList *list;
    void    *buffer;
} DeviceEntry;

static pthread_mutex_t gDeviceLock = PTHREAD_MUTEX_INITIALIZER;
static DeviceEntry *gDevice;
static size_t gDeviceCap, gDeviceUsed;

#define DEVICE_TOMB ((ObjList *)(uintptr_t)1)

static size_t deviceSlot(const ObjList *list) {
    uintptr_t h = (uintptr_t)list;
    h ^= h >> 17;
    h *= 0x9E3779B97F4A7C15ull;
    return (size_t)(h >> 7) & (gDeviceCap - 1);
}

static void deviceInsertLocked(ObjList *list, void *buffer) {
    if ((gDeviceUsed + 1) * 2 > gDeviceCap) {
        DeviceEntry *old = gDevice;
        size_t oldCap = gDeviceCap;
        gDeviceCap = gDeviceCap == 0 ? 64 : gDeviceCap * 2;
        gDevice = calloc(gDeviceCap, sizeof *gDevice);
        gDeviceUsed = 0;
        for (size_t i = 0; i < oldCap; i++) {
            if (old[i].list != NULL && old[i].list != DEVICE_TOMB)
                deviceInsertLocked(old[i].list, old[i].buffer);
        }
        free(old);
    }
    size_t at = deviceSlot(list);
    while (gDevice[at].list != NULL && gDevice[at].list != DEVICE_TOMB) at = (at + 1) & (gDeviceCap - 1);
    gDevice[at].list = list;
    gDevice[at].buffer = buffer;
    gDeviceUsed++;
}

static size_t deviceFindLocked(const ObjList *list) {
    if (gDeviceCap == 0) return SIZE_MAX;
    size_t at = deviceSlot(list);
    while (gDevice[at].list != NULL) {
        if (gDevice[at].list == list) return at;
        at = (at + 1) & (gDeviceCap - 1);
    }
    return SIZE_MAX;
}

static void deviceRelease(ObjList *list) {
    pthread_mutex_lock(&gDeviceLock);
    size_t at = deviceFindLocked(list);
    void *buffer = NULL;
    if (at != SIZE_MAX) {
        buffer = gDevice[at].buffer;
        gDevice[at].list = DEVICE_TOMB;
        gDevice[at].buffer = NULL;
    }
    pthread_mutex_unlock(&gDeviceLock);
    JAI_LIST_DEVICE_OWNED(list) = false;
    if (buffer != NULL) jaiGpuArrayFree(buffer);
}

void *jaiGpuArrayBufferOf(const ObjList *list) {
    if (!JAI_LIST_DEVICE_ITEMS(list)) return NULL;
    pthread_mutex_lock(&gDeviceLock);
    size_t at = deviceFindLocked(list);
    void *buffer = at != SIZE_MAX ? gDevice[at].buffer : NULL;
    pthread_mutex_unlock(&gDeviceLock);
    return buffer;
}

static bool nGpuArrayNew(int argc, Value *args, Value *out) {
    (void)argc;
    if (!requireGpu("gpu_array_new")) return false;
    int64_t stg, count;
    if (!jaiArgInt(args[0], 1, "gpu_array_new", &stg) ||
        !jaiArgInt(args[1], 2, "gpu_array_new", &count))
        return false;
    if (stg < LIST_STORE_I64 || stg > LIST_STORE_I32)
        return jaiThrow(vm.cValueError, "gpu_array_new(): unknown storage %lld", (long long)stg);
    if (count < 0 || count > INT32_MAX / 2)
        return jaiThrow(vm.cValueError, "gpu_array_new(): bad length %lld", (long long)count);
    size_t bytes = (size_t)count * jaiListStoreWidth((uint8_t)stg);
    if (bytes < 16) bytes = 16;
    ObjList *list = jaiListNew(0);
    jaiGCPushRoot(OBJ_VAL(list));
    void *contents = NULL;
    void *buffer = jaiGpuArrayNew(bytes, &contents);
    if (buffer == NULL) {
        jaiGCPopRoot();
        return jaiThrow(vm.cRuntimeError, "gpu_array_new(): could not allocate %zu bytes", bytes);
    }
    jaiListDeviceRelease = deviceRelease;
    pthread_mutex_lock(&gDeviceLock);
    deviceInsertLocked(list, buffer);
    pthread_mutex_unlock(&gDeviceLock);
    list->stg = (uint8_t)stg;
    jaiWideListsSeen = true;
    list->items = contents;
    list->count = (int)count;
    list->capacity = (int)count;
    JAI_LIST_DEVICE_ITEMS(list) = true;
    JAI_LIST_DEVICE_OWNED(list) = true;
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nGpuArrayIs(int argc, Value *args, Value *out) {
    (void)argc;
    *out = BOOL_VAL(IS_LIST(args[0]) && JAI_LIST_DEVICE_ITEMS(AS_LIST(args[0])));
    return true;
}

static bool nGpuCompileSafe(int argc, Value *args, Value *out) {
    (void)argc;
    if (!requireGpu("gpu_compile_safe")) return false;
    ObjString *source, *entry;
    if (!jaiArgString(args[0], 1, "gpu_compile_safe", &source) ||
        !jaiArgString(args[1], 2, "gpu_compile_safe", &entry))
        return false;
    ObjString *sourceText = jaiStringTerminated(source);
    if (sourceText == NULL) return false;
    jaiGCPushRoot(OBJ_VAL((Obj *)sourceText));
    ObjString *entryText = jaiStringTerminated(entry);
    if (entryText == NULL) {
        jaiGCPopRoot();
        return false;
    }
    jaiGCPushRoot(OBJ_VAL((Obj *)entryText));
    char errors[LAUNCH_ERROR_BUFFER];
    JaiGpuKernel *kernel = jaiGpuCompileSafe(sourceText->chars, entryText->chars, errors,
                                             sizeof errors);
    jaiGCPopRoots(2);
    if (kernel == NULL)
        return jaiThrow(vm.cValueError, "gpu_compile_safe(): %s",
                        errors[0] != '\0' ? errors : "the kernel did not build");
    *out = INT_VAL(jaiHandleAdd(HANDLE_GPU_KERNEL, kernel));
    return true;
}

static bool dimsOf(ObjList *list, int index, const char *what, uint32_t *dims, int *count) {
    if (list->count > 3)
        return jaiThrow(vm.cValueError, "gpu_launch(): %s has more than 3 entries", what);
    for (int i = 0; i < list->count; i++) {
        Value v = jaiListGet(list, i);
        if (!IS_INT(v) || AS_INT(v) < 0 || AS_INT(v) > UINT32_MAX)
            return jaiThrow(vm.cValueError, "gpu_launch() argument %d: bad %s entry", index, what);
        dims[i] = (uint32_t)AS_INT(v);
    }
    *count = list->count;
    return true;
}

static bool nGpuLaunch(int argc, Value *args, Value *out) {
    (void)argc;
    if (!requireGpu("gpu_launch")) return false;
    void *ptr;
    if (!jaiHandleGet(args[0], 1, HANDLE_GPU_KERNEL, "gpu_launch", &ptr)) return false;
    JaiGpuKernel *kernel = (JaiGpuKernel *)ptr;
    ObjList *lists, *dimList, *groupList;
    if (!jaiArgList(args[1], 2, "gpu_launch", &lists)) return false;
    if (!IS_BYTES(args[2]))
        return jaiThrow(vm.cTypeError, "gpu_launch() argument 3: expected bytes, got %s",
                        jaiTypeNameStatic(args[2]));
    if (!jaiArgList(args[3], 4, "gpu_launch", &dimList) ||
        !jaiArgList(args[4], 5, "gpu_launch", &groupList))
        return false;
    uint32_t dims[3] = {1, 1, 1}, group[3] = {1, 1, 1};
    int dimCount = 0, groupCount = 0;
    if (!dimsOf(dimList, 4, "dims", dims, &dimCount) ||
        !dimsOf(groupList, 5, "group", group, &groupCount))
        return false;
    if (dimCount == 0) return jaiThrow(vm.cValueError, "gpu_launch(): dims is empty");
    if (lists->count > 30)
        return jaiThrow(vm.cValueError, "gpu_launch(): at most 30 arrays, got %d", lists->count);
    void *buffers[32];
    for (int i = 0; i < lists->count; i++) {
        Value v = jaiListGet(lists, i);
        void *buffer = IS_LIST(v) ? jaiGpuArrayBufferOf(AS_LIST(v)) : NULL;
        if (buffer == NULL)
            return jaiThrow(vm.cTypeError,
                            "gpu_launch(): input %d is not a GPU array, got %s", i,
                            jaiTypeNameStatic(v));
        buffers[i] = buffer;
    }
    ObjBytes *params = AS_BYTES(args[2]);
    char errors[LAUNCH_ERROR_BUFFER];
    int slot = jaiGpuLaunch(kernel, buffers, lists->count, params->data, params->length, dims,
                            dimCount, group, groupCount, errors, sizeof errors);
    if (slot < 0)
        return jaiThrow(vm.cRuntimeError, "gpu_launch(): %s",
                        errors[0] != '\0' ? errors : "the launch failed");
    for (int i = 0; i < lists->count; i++) jaiListTouch(AS_LIST(jaiListGet(lists, i)));
    *out = INT_VAL(slot);
    return true;
}

static bool nGpuLaunchWait(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t slot;
    if (!jaiArgInt(args[0], 1, "gpu_launch_wait", &slot)) return false;
    uint32_t words[4] = {0};
    char errors[LAUNCH_ERROR_BUFFER];
    if (!jaiGpuLaunchWait((int)slot, words, errors, sizeof errors))
        return jaiThrow(vm.cRuntimeError, "gpu_launch_wait(): %s",
                        errors[0] != '\0' ? errors : "the launch failed");
    ObjList *list = jaiListNewStored(4, LIST_STORE_I64);
    for (int i = 0; i < 4; i++) ((int64_t *)list->items)[i] = words[i];
    list->count = 4;
    *out = OBJ_VAL(list);
    return true;
}

static bool nGpuLaunchDone(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t slot;
    if (!jaiArgInt(args[0], 1, "gpu_launch_done", &slot)) return false;
    int done = jaiGpuLaunchDone((int)slot);
    if (done < 0) return jaiThrow(vm.cValueError, "gpu_launch_done(): not a launch in flight");
    *out = BOOL_VAL(done != 0);
    return true;
}

void jaiRegisterGpuLaunchPrimitives(void) {
    jaiDefineNative("__prim__.gpu_array_new",    nGpuArrayNew,    2, 2);
    jaiDefineNative("__prim__.gpu_array_is",     nGpuArrayIs,     1, 1);
    jaiDefineNative("__prim__.gpu_compile_safe", nGpuCompileSafe, 2, 2);
    jaiDefineNative("__prim__.gpu_launch",       nGpuLaunch,      5, 5);
    jaiDefineNative("__prim__.gpu_launch_wait",  nGpuLaunchWait,  1, 1);
    jaiDefineNative("__prim__.gpu_launch_done",  nGpuLaunchDone,  1, 1);
}
