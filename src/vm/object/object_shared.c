// ObjShared: an isolate-local handle that holds one reference to a block living outside every heap.

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"

ObjShared *jaiSharedNew(JaiShared *ref) {
    ObjShared *sh = JAI_ALLOCATE_OBJ(ObjShared, OBJ_SHARED);
    sh->ref = ref;
    jaiHeapBytes += JAI_SHARED_WEIGHT;
    return sh;
}

const char *jaiSharedKindName(uint32_t kind) {
    switch ((JaiSharedKind)kind) {
    case JAI_SHARED_CHANNEL: return "channel";
    case JAI_SHARED_BUFFER:  return "buffer";
    case JAI_SHARED_ATOMIC:  return "atomic";
    case JAI_SHARED_MUTEX:   return "mutex";
    case JAI_SHARED_COND:    return "condition";
    case JAI_SHARED_ISOLATE: return "isolate";
    }
    return "shared";
}
