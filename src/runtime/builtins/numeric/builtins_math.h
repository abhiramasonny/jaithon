// Shared declarations for the builtins_math translation units. Not a public interface.
#ifndef JAI_BUILTINS_MATH_H
#define JAI_BUILTINS_MATH_H

#include "runtime/runtime.h"
#include "runtime/methods.h"

static const double kTwoPow63 = 9223372036854775808.0;

static inline bool argNumberFast(Value v, int position, const char *fnName,
                                 double *out) {
    if (IS_FLOAT(v)) {
        *out = AS_FLOAT(v);
        return true;
    }
    if (IS_INT(v)) {
        *out = (double)AS_INT(v);
        return true;
    }
    return jaiArgNumber(v, position, fnName, out);
}

static inline bool argIntFast(Value v, int position, const char *fnName,
                              int64_t *out) {
    if (IS_INT(v)) {
        *out = AS_INT(v);
        return true;
    }
    return jaiArgInt(v, position, fnName, out);
}

static inline bool domainError(const char *fnName, const char *expected,
                               double got) {
    return jaiThrow(vm.cValueError, "%s() expects %s, got %g",
                    fnName, expected, got);
}

#endif
