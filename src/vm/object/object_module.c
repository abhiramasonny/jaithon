// ObjModule: a loaded source file's globals and exports, plus the version counter that retires JIT-compiled code.

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"
#include "vm/table.h"

ObjModule *jaiModuleNew(ObjString *name, ObjString *path) {
    pushObjRoot(name);
    pushObjRoot(path);
    ObjModule *module = JAI_ALLOCATE_OBJ(ObjModule, OBJ_MODULE);
    jaiGCPopRoots(2);

    module->name = name;
    module->path = path;
    jaiTableInit(&module->globals);
    jaiTableInit(&module->exports);
    module->state = MOD_UNLOADED;
    module->sourceFileId = -1;
    return module;
}

bool jaiModuleGet(ObjModule *m, ObjString *name, Value *out) {
    return jaiTableGetInterned(&m->globals, name, out);
}

void jaiModuleSet(ObjModule *m, ObjString *name, Value v) {
    jaiGCPushRoot(OBJ_VAL(m));
    jaiGCPushRoot(v);
    Value prev = NULL_VAL;
    const bool added = jaiTableSetInternedPrev(&m->globals, name, v, &prev);
    jaiGCPopRoots(2);

    // Compiled code reads only class, closure and native globals by value, so other updates need no version bump.
    if (added || ((IS_OBJ(prev) || IS_OBJ(v)) &&
                  (!jaiValueIsInertGlobal(prev) || !jaiValueIsInertGlobal(v)))) {
        m->version++;
    }
}

bool jaiModuleIsExported(ObjModule *m, ObjString *name) {
    Value ignored;
    return jaiTableGetInterned(&m->exports, name, &ignored);
}
