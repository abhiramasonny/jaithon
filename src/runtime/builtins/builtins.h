// Declarations shared by builtins.c, builtins_core.c and builtins_prim.c.
// Not public API; runtime.h declares what the VM and registrar call.

#ifndef JAI_BUILTINS_H
#define JAI_BUILTINS_H

#include "runtime/runtime.h"

bool jaiBuiltinIsCallable(Value v);

bool jaiBuiltinArgTypeError(int index, const char *fnName, const char *expected,
                            Value got);

bool jaiBuiltinMatchesType(Value v, Value t, bool *matched);

bool jaiBuiltinAddI64(int64_t a, int64_t b, int64_t *out);
bool jaiBuiltinOverflowError(const char *op);

void jaiRegisterOperatorPrimitives(void);

#endif
