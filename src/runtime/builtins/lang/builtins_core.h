// builtins_core.h: declarations shared by the core builtins translation units.
#ifndef JAI_BUILTINS_CORE_H
#define JAI_BUILTINS_CORE_H

#include "runtime/builtins/builtins.h"

bool valueLength(Value v, int64_t *out);

ObjList *collectIterable(Value v);

ObjList *sortedCopy(ObjList *items, ObjList *keys, bool reverse,
                    const char *fnName);

bool nIntConv(int argc, Value *args, Value *out);
bool nFloatConv(int argc, Value *args, Value *out);
bool nBoolConv(int argc, Value *args, Value *out);
bool nListConv(int argc, Value *args, Value *out);
bool nDictConv(int argc, Value *args, Value *out);
bool nSetConv(int argc, Value *args, Value *out);
bool nTupleConv(int argc, Value *args, Value *out);
bool nBytesConv(int argc, Value *args, Value *out);

bool nMin(int argc, Value *args, Value *out);
bool nMax(int argc, Value *args, Value *out);
bool nSum(int argc, Value *args, Value *out);
bool nSorted(int argc, Value *args, Value *out);
bool nReversed(int argc, Value *args, Value *out);
bool nEnumerate(int argc, Value *args, Value *out);
bool nZip(int argc, Value *args, Value *out);
bool nMap(int argc, Value *args, Value *out);
bool nFilter(int argc, Value *args, Value *out);
bool nAny(int argc, Value *args, Value *out);
bool nAll(int argc, Value *args, Value *out);

#endif
