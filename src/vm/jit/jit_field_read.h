// Builtin methods whose whole body is a load from the receiver, so the JIT invoke arm can emit that load alone.
#ifndef JAI_VM_JIT_FIELD_READ_H
#define JAI_VM_JIT_FIELD_READ_H

#include "vm/object/object.h"
#include "vm/table.h"
#include "vm/value.h"

#include <stddef.h>
#include <string.h>

typedef struct {
    ObjType     type;
    const char *name;
    uint8_t     argc;
    uint16_t    offset;
    uint8_t     width;
    ValueType   tag;
    bool        lazy;
    uint32_t    sentinel;
} JaiJitFieldRead;

static const JaiJitFieldRead JAI_JIT_FIELD_READS[] = {
    {OBJ_STRING, "len", 0, (uint16_t)offsetof(ObjString, scalars), 4, VAL_INT,
     true, UINT32_MAX},
    {OBJ_LIST, "len", 0, (uint16_t)offsetof(ObjList, count), 4, VAL_INT,
     false, 0},
    {OBJ_DICT, "len", 0,
     (uint16_t)(offsetof(ObjDict, table) + offsetof(JaiTable, count)), 4,
     VAL_INT, false, 0},
    {OBJ_SET, "len", 0,
     (uint16_t)(offsetof(ObjSet, table) + offsetof(JaiTable, count)), 4,
     VAL_INT, false, 0},
    {OBJ_TUPLE, "len", 0, (uint16_t)offsetof(ObjTuple, count), 4, VAL_INT,
     false, 0},
    {OBJ_BYTES, "len", 0, (uint16_t)offsetof(ObjBytes, length), 4, VAL_INT,
     false, 0},
};

#define JAI_JIT_FIELD_READ_COUNT \
    ((int)(sizeof(JAI_JIT_FIELD_READS) / sizeof(JAI_JIT_FIELD_READS[0])))

static inline const JaiJitFieldRead *jaiJitFieldReadFor(ObjType type,
                                                        const char *name,
                                                        size_t nameLen,
                                                        unsigned argc) {
    for (int i = 0; i < JAI_JIT_FIELD_READ_COUNT; i++) {
        const JaiJitFieldRead *r = &JAI_JIT_FIELD_READS[i];
        if (r->type != type || r->argc != argc) continue;
        if (strlen(r->name) != nameLen) continue;
        if (memcmp(r->name, name, nameLen) != 0) continue;
        return r;
    }
    return NULL;
}

#endif
