// Types and plumbing shared by the str, format and bytes translation units.
// Not a public interface.
#ifndef JAI_BUILTINS_STR_H
#define JAI_BUILTINS_STR_H

#include "runtime/methods.h"
#include "runtime/runtime.h"

#define JAI_COUNT_OF(a) (sizeof(a) / sizeof((a)[0]))

typedef struct {
    const char *name;
    JaiNativeFn fn;
    int8_t      minArity;
    int8_t      maxArity;
    const char *const *params;
} JaiStrMethodEntry;

typedef struct {
    const JaiStrMethodEntry *entries;
    size_t                   count;
    uint64_t                *hashes;
    bool                     ready;
} JaiStrMethodTable;

void jaiStrTableWarm(JaiStrMethodTable *table);
bool jaiStrLookupMethod(JaiStrMethodTable *table, Value receiver,
                        ObjString *name, Value *out);

size_t jaiStrByteOffsetOf(ObjString *s, size_t index);

const char *jaiStrFindBytes(const char *hay, size_t hayLen,
                            const char *needle, size_t needleLen);

bool jaiStrTakeBuf(JaiBuf *buf, Value *out);

bool jaiStrWantStr(Value v, const char *method, const char *what,
                   ObjString **out);
bool jaiStrWantInt(Value v, const char *method, const char *what, int64_t *out);

bool jaiStrOptInt(int argc, Value *args, int slot, const char *method,
                  const char *what, int64_t fallback, int64_t *out);

int jaiStrCapacityFor(size_t n);

int jaiStrDigitValue(char c);

bool jaiStrSliceBound(Value v, const char *name, int64_t fallback, int64_t *out);

bool jaiFormatValue(JaiBuf *out, Value value, const char *spec, size_t specLen,
                    const char *where);

bool jaiFormatTemplate(ObjString *tmpl, Value *args, int argc, Value *out,
                       const char *where);

void jaiStrDefinePrim(ObjModule *ns, const char *name, JaiNativeFn fn,
                      int minArity, int maxArity);

void jaiBytesRegisterPrimitives(ObjModule *ns);
void jaiWireRegisterPrimitives(ObjModule *ns);
void jaiCryptoRegisterPrimitives(ObjModule *ns);
bool jaiShmRange(Value handle, int64_t offset, int64_t count, const char *fnName, uint8_t **ptr);
void jaiRasterRegisterPrimitives(ObjModule *ns);
void jaiContoursRegisterPrimitives(ObjModule *ns);
void jaiShapeRegisterPrimitives(ObjModule *ns);

#endif
