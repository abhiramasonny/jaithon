// Typed tier: loading compiled code blobs, wrapping their entries as callables, and the module hook.
#ifndef JAI_VM_TIER_H
#define JAI_VM_TIER_H

#include <stddef.h>
#include <stdint.h>

#include "vm/value.h"
#include "vm/object/object.h"

bool jaiTierInstallWords(const uint32_t *words, size_t count, int *outHandle);
bool jaiTierMakeEntry(int handle, int64_t offset, ObjString *sig, ObjString *rets,
                      ObjString *written, Value fallback, Value *out);
// Gives the entry made last a strict twin that runs when the entry's guards fail.
void jaiTierSetSlow(Value entry, int handle, int64_t offset);

#endif
