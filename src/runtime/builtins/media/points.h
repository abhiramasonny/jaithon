// Reads the integer x and y fields of Point instances for C primitives, without copying them into lists.
#ifndef JAI_BUILTINS_POINTS_H
#define JAI_BUILTINS_POINTS_H

#include <stdint.h>

#include "runtime/runtime.h"

typedef struct {
    ObjClass  *klass;
    int        slotX, slotY;
    ObjString *nameX, *nameY;
} JaiPointReader;

JAI_INLINE void jaiPointReaderInit(JaiPointReader *r) {
    r->klass = NULL;
    r->slotX = -1;
    r->slotY = -1;
    r->nameX = jaiStringInternC("x");
    r->nameY = jaiStringInternC("y");
}

JAI_INLINE bool jaiReadPoint(JaiPointReader *r, Value v, int64_t *x, int64_t *y) {
    if (!IS_INSTANCE(v)) return false;
    ObjInstance *point = AS_INSTANCE(v);
    if (point->klass != r->klass) {
        r->klass = point->klass;
        r->slotX = jaiClassFieldSlot(point->klass, r->nameX);
        r->slotY = jaiClassFieldSlot(point->klass, r->nameY);
    }
    if (r->slotX < 0 || r->slotY < 0) return false;
    if (r->slotX >= point->fieldCount || r->slotY >= point->fieldCount) return false;
    const Value vx = point->fields[r->slotX];
    const Value vy = point->fields[r->slotY];
    if (!IS_INT(vx) || !IS_INT(vy)) return false;
    *x = AS_INT(vx);
    *y = AS_INT(vy);
    return true;
}

#endif
