// builtins_enum.c: the methods every enum value has, whatever its enum (currently `ordinal`).
// Looked up only after a variant's fields and the enum's own methods miss.
#include "runtime/builtins/collections/builtins_seq.h"
#include "runtime/methods.h"
#include "vm/vm.h"

static bool enumValOrdinal(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_ENUM_VAL(args[0])) {
        return jaiThrow(vm.cTypeError, "ordinal(): receiver is not an enum value");
    }
    *out = INT_VAL((int64_t)AS_ENUM_VAL(args[0])->tag);
    return true;
}

static const JaiSeqMethod kEnumValMethods[] = {
    JAI_METHOD("ordinal", enumValOrdinal, 1, 1),
};

bool jaiEnumValMethod(Value receiver, ObjString *name, Value *out) {
    return JAI_BIND_FROM(kEnumValMethods, receiver, name, out);
}
