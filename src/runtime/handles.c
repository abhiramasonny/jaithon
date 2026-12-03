// The one handle table, shared by std.thread, std.gui and std.gpu.

#include <pthread.h>
#include <stdlib.h>

#include "runtime/handles.h"

#include "common/common.h"
#include "vm/vm.h"
#include "runtime/runtime.h"

typedef struct {
    HandleKind kind;
    void      *ptr;
} HandleSlot;

static HandleSlot *gHandles;
static int         gHandleCount;
static int         gHandleCapacity;
static pthread_mutex_t gHandleLock = PTHREAD_MUTEX_INITIALIZER;

static const char *handleKindName(HandleKind kind) {
    switch (kind) {
    case HANDLE_THREAD:     return "thread";
    case HANDLE_MUTEX:      return "mutex";
    case HANDLE_COND:       return "condition";
    case HANDLE_ATOMIC:     return "atomic";
    case HANDLE_WINDOW:     return "window";
    case HANDLE_GPU_BUFFER: return "GPU buffer";
    case HANDLE_GRAPH_BUILDER: return "graph builder";
    case HANDLE_GRAPH_PLAN: return "graph plan";
    case HANDLE_COREML_MODEL: return "CoreML model";
    case HANDLE_COREML_TICKET: return "CoreML prediction";
    case HANDLE_COREML_PROGRAM: return "CoreML program";
    case HANDLE_COREML_JOB: return "CoreML compile";
    case HANDLE_GPU_KERNEL: return "GPU kernel";
    case HANDLE_GPU_PROGRAM: return "GPU program";
    case HANDLE_RENDER_MESH: return "render mesh";
    case HANDLE_RENDER_TEXTURE: return "render texture";
    case HANDLE_RENDER_SCENE: return "render scene";
    case HANDLE_RENDER_TARGET: return "render target";
    case HANDLE_VIDEO_WRITER: return "video writer";
    case HANDLE_FREE:       break;
    }
    return "handle";
}

int64_t jaiHandleAdd(HandleKind kind, void *ptr) {
    pthread_mutex_lock(&gHandleLock);
    for (int i = 0; i < gHandleCount; i++) {
        if (gHandles[i].kind != HANDLE_FREE) continue;
        gHandles[i].kind = kind;
        gHandles[i].ptr = ptr;
        pthread_mutex_unlock(&gHandleLock);
        return i + 1;
    }
    if (gHandleCount + 1 > gHandleCapacity) {
        int grown = JAI_GROW_CAP(gHandleCapacity);
        HandleSlot *slots = (HandleSlot *)realloc(gHandles, sizeof(HandleSlot) * (size_t)grown);
        if (slots == NULL) JAI_PANIC("out of memory growing the handle table");
        gHandles = slots;
        gHandleCapacity = grown;
    }
    gHandles[gHandleCount].kind = kind;
    gHandles[gHandleCount].ptr = ptr;
    int64_t id = ++gHandleCount;
    pthread_mutex_unlock(&gHandleLock);
    return id;
}

bool jaiHandleGet(Value v, int index, HandleKind kind, const char *fnName,
                  void **out) {
    int64_t id;
    if (!jaiArgInt(v, index, fnName, &id)) return false;
    pthread_mutex_lock(&gHandleLock);
    void *ptr = NULL;
    if (id >= 1 && id <= gHandleCount && gHandles[id - 1].kind == kind)
        ptr = gHandles[id - 1].ptr;
    pthread_mutex_unlock(&gHandleLock);
    if (ptr == NULL)
        return jaiThrow(vm.cValueError, "%s(): %lld is not a live %s handle",
                        fnName, (long long)id, handleKindName(kind));
    *out = ptr;
    return true;
}

void jaiHandleRelease(int64_t id) {
    pthread_mutex_lock(&gHandleLock);
    if (id >= 1 && id <= gHandleCount) {
        gHandles[id - 1].kind = HANDLE_FREE;
        gHandles[id - 1].ptr = NULL;
    }
    pthread_mutex_unlock(&gHandleLock);
}
