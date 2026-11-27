// ObjFile: a handle to an OS file, with the readable, writable and binary flags parsed from its open mode.

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"

ObjFile *jaiFileNew(FILE *handle, ObjString *path,
                    const char *mode) {
    pushObjRoot(path);
    ObjFile *file = JAI_ALLOCATE_OBJ(ObjFile, OBJ_FILE);
    jaiGCPopRoot();

    const char *p = mode != NULL ? mode : "r";
    bool readable = false;
    bool writable = false;
    bool binary = false;
    bool update = false;

    for (; *p != '\0'; ++p) {
        switch (*p) {
            case '+': update = true; break;
            case 'r': readable = true; break;
            case 'w':
            case 'a':
            case 'x': writable = true; break;
            case 'b': binary = true; break;
            default: break;
        }
    }

    file->handle = handle;
    file->path = path;
    file->readable = readable || update;
    file->writable = writable || update;
    file->binary = binary;
    file->closed = handle == NULL;
    return file;
}
