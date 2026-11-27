// Checks that each JIT field-reading builtin returns the tag and payload its table entry declares.
#include "common/common.h"
#include "common/diag.h"
#include "runtime/runtime.h"
#include "vm/jit/jit_field_read.h"
#include "vm/object/object.h"
#include "vm/vm.h"

#include <stdio.h>
#include <string.h>

static int gFailures = 0;
static int gChecks = 0;

static void fail(const JaiJitFieldRead *r, const char *what) {
    fprintf(stderr, "FAIL: %s.%s: %s\n", jaiObjTypeName(r->type), r->name,
            what);
    gFailures++;
}

static int64_t fieldLoad(const JaiJitFieldRead *r, Value receiver) {
    const char *base = (const char *)AS_OBJ(receiver);
    if (r->width == 4) {
        uint32_t v;
        memcpy(&v, base + r->offset, sizeof v);
        return (int64_t)(uint64_t)v;
    }
    uint64_t v;
    memcpy(&v, base + r->offset, sizeof v);
    return (int64_t)v;
}

static bool callIt(const JaiJitFieldRead *r, Value receiver, Value *out) {
    Value bound;
    if (!jaiBuiltinMethod(receiver, jaiStringInternC(r->name), &bound)) {
        fail(r, "jaiBuiltinMethod does not resolve this name on this type");
        return false;
    }
    Value native = IS_BOUND(bound) ? AS_BOUND(bound)->method : bound;
    if (!IS_NATIVE(native)) {
        fail(r, "resolves to something that is not a native");
        return false;
    }
    Value args[1] = {receiver};
    if (!jaiInvokeNativeWithReceiver(native, args, 1, out)) {
        fail(r, "the native raised on a plain receiver");
        return false;
    }
    return true;
}

static void checkAgrees(const JaiJitFieldRead *r, Value receiver,
                        const char *what) {
    gChecks++;
    Value got;
    if (!callIt(r, receiver, &got)) return;

    if (got.type != r->tag) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "%s: the table declares tag %d, the native returned %d", what,
                 (int)r->tag, (int)got.type);
        fail(r, msg);
        return;
    }
    int64_t field = fieldLoad(r, receiver);
    if (field != AS_INT(got)) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "%s: the field at +%u reads %lld, the native returned %lld",
                 what, (unsigned)r->offset, (long long)field,
                 (long long)AS_INT(got));
        fail(r, msg);
    }
}

static bool buildReceiver(ObjType type, int n, Value *out,
                          size_t *headerBytes) {
    switch (type) {
    case OBJ_STRING: {
        char buf[128];
        size_t at = 0;
        for (int i = 0; i < n && at + 2 < sizeof buf; i++) {
            buf[at++] = (char)0xC3;
            buf[at++] = (char)0xA9;
        }
        *out = OBJ_VAL(jaiStringNew(buf, at));
        *headerBytes = sizeof(ObjString);
        return true;
    }
    case OBJ_LIST: {
        ObjList *l = jaiListNew(n + 3);
        for (int i = 0; i < n; i++) jaiListSetRaw(l, i, INT_VAL(1000 + i));
        l->count = n;
        *out = OBJ_VAL(l);
        *headerBytes = sizeof(ObjList);
        return true;
    }
    case OBJ_DICT: {
        ObjDict *d = jaiDictNew();
        jaiPushRoot(OBJ_VAL(d));
        for (int i = 0; i < n + 2; i++) jaiDictSet(d, INT_VAL(i), INT_VAL(i));
        for (int i = n; i < n + 2; i++) jaiDictDelete(d, INT_VAL(i));
        jaiPopRoot();
        *out = OBJ_VAL(d);
        *headerBytes = sizeof(ObjDict);
        return true;
    }
    case OBJ_SET: {
        ObjSet *s = jaiSetNew();
        jaiPushRoot(OBJ_VAL(s));
        for (int i = 0; i < n + 2; i++) jaiSetAdd(s, INT_VAL(i));
        for (int i = n; i < n + 2; i++) jaiSetDelete(s, INT_VAL(i));
        jaiPopRoot();
        *out = OBJ_VAL(s);
        *headerBytes = sizeof(ObjSet);
        return true;
    }
    case OBJ_TUPLE: {
        Value items[64];
        for (int i = 0; i < n && i < 64; i++) items[i] = INT_VAL(1000 + i);
        *out = OBJ_VAL(jaiTupleNew(items, n < 64 ? n : 64));
        *headerBytes = sizeof(ObjTuple);
        return true;
    }
    case OBJ_BYTES: {
        uint8_t data[64];
        for (int i = 0; i < n && i < 64; i++) data[i] = (uint8_t)(200 + i);
        *out = OBJ_VAL(jaiBytesNew(data, (size_t)(n < 64 ? n : 64)));
        *headerBytes = sizeof(ObjBytes);
        return true;
    }
    default:
        return false;
    }
}

static bool discriminates(const JaiJitFieldRead *r, Value receiver,
                          size_t headerBytes, size_t *aliasAt) {
    const char *base = (const char *)AS_OBJ(receiver);
    int64_t want = fieldLoad(r, receiver);
    for (size_t at = 0; at + r->width <= headerBytes; at += 4) {
        if (at == r->offset) continue;
        int64_t other;
        if (r->width == 4) {
            uint32_t v;
            memcpy(&v, base + at, sizeof v);
            other = (int64_t)(uint64_t)v;
        } else {
            uint64_t v;
            memcpy(&v, base + at, sizeof v);
            other = (int64_t)v;
        }
        if (other == want) { *aliasAt = at; return false; }
    }
    return true;
}

int main(void) {
    jaiDiagInit(&gDiags);
    gDiags.colorOutput = false;
    vm.optLevel = 2;
    jaiVMInit();
    jaiModulePathInit(".");
    if (!jaiLoadPrelude()) {
        fprintf(stderr, "FATAL: prelude failed to load\n");
        return 2;
    }

    printf("jit field-reading builtins\n");
    for (int i = 0; i < JAI_JIT_FIELD_READ_COUNT; i++) {
        const JaiJitFieldRead *r = &JAI_JIT_FIELD_READS[i];

        gChecks++;
        if (r->width != 4 && r->width != 8) {
            fail(r, "width is neither 4 nor 8");
            continue;
        }
        if (r->argc != 0) {
            fail(r, "this test only covers a zero-argument builtin");
            continue;
        }

        const int sizes[] = {0, 1, 7, 19, 23};
        bool discriminated = false;
        bool sawUnset = false;
        size_t aliasAt = 0;
        for (unsigned s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
            Value recv;
            size_t headerBytes = 0;
            if (!buildReceiver(r->type, sizes[s], &recv, &headerBytes)) {
                fail(r, "this test has no receiver builder for that type");
                break;
            }
            jaiPushRoot(recv);
            if (OBJ_TYPE(recv) != r->type) {
                fail(r, "the receiver this test built is not that type");
                jaiPopRoot();
                break;
            }

            bool freshEnough = OBJ_TYPE(recv) != OBJ_STRING ||
                               !JAI_STR_INTERNED(AS_STRING(recv));
            if (r->lazy && freshEnough) {
                sawUnset = true;
                gChecks++;
                int64_t before = fieldLoad(r, recv);
                if (before != (int64_t)(uint64_t)r->sentinel) {
                    fail(r, "a freshly built receiver does not hold the "
                            "declared sentinel");
                }
            }
            checkAgrees(r, recv, r->lazy ? "with the memo empty" : "");
            if (r->lazy) checkAgrees(r, recv, "with the memo filled");
            if (discriminates(r, recv, headerBytes, &aliasAt)) {
                discriminated = true;
            }
            jaiPopRoot();
        }
        if (r->lazy) {
            gChecks++;
            if (!sawUnset) {
                fail(r, "every receiver this test built was interned, so the "
                        "empty-memo case was never exercised");
            }
        }
        gChecks++;
        if (!discriminated) {
            char msg[160];
            snprintf(msg, sizeof msg,
                     "no receiver this test builds tells the field at +%u "
                     "apart from the word at +%u",
                     (unsigned)r->offset, (unsigned)aliasAt);
            fail(r, msg);
        }
    }

    printf("%d checks, %d failures\n", gChecks, gFailures);
    return gFailures == 0 ? 0 : 1;
}
