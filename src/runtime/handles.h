// Integer handles for native resources the GC cannot trace, such as threads, mutexes, windows and device memory.
// The VM thread alone touches the table, so no lock is needed. 0 is never a valid handle.
#ifndef JAI_HANDLES_H
#define JAI_HANDLES_H

#include "vm/value.h"

typedef enum {
    HANDLE_FREE = 0,
    HANDLE_THREAD,
    HANDLE_MUTEX,
    HANDLE_COND,
    HANDLE_ATOMIC,
    HANDLE_WINDOW,
    HANDLE_GPU_BUFFER,
    HANDLE_GPU_KERNEL,
    HANDLE_GRAPH_BUILDER,
    HANDLE_GRAPH_PLAN,
    HANDLE_COREML_MODEL,
    HANDLE_COREML_TICKET,
    HANDLE_COREML_PROGRAM,
    HANDLE_COREML_JOB,
    HANDLE_GPU_PROGRAM,
    HANDLE_RENDER_MESH,
    HANDLE_RENDER_TEXTURE,
    HANDLE_RENDER_SCENE,
    HANDLE_RENDER_TARGET,
    HANDLE_VIDEO_WRITER,
} HandleKind;

int64_t jaiHandleAdd(HandleKind kind, void *ptr);

bool jaiHandleGet(Value v, int index, HandleKind kind, const char *fnName,
                  void **out);

void jaiHandleRelease(int64_t id);

#endif
