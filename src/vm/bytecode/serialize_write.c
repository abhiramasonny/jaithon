// The .jaic writer: string table, per-record constant pools, and the container emitter.

#include "vm/bytecode/serialize_internal.h"

typedef struct {
    const ValueArray *pool;
    ValueArray        extra;
} PoolWriter;

static uint32_t poolTotal(const PoolWriter *w) {
    return (uint32_t)w->pool->count + (uint32_t)w->extra.count;
}

static Value poolAt(const PoolWriter *w, uint32_t i) {
    if (i < (uint32_t)w->pool->count) return w->pool->data[i];
    return w->extra.data[i - (uint32_t)w->pool->count];
}

static bool poolSame(Value a, Value b) {
    if (!IS_OBJ(a) || !IS_OBJ(b)) return false;
    Obj *x = AS_OBJ(a), *y = AS_OBJ(b);
    if (x == y) return true;
    if (x == NULL || y == NULL || x->type != y->type) return false;
    if (x->type != OBJ_STRING) return false;

    const ObjString *sa = (const ObjString *)x, *sb = (const ObjString *)y;
    return sa->length == sb->length && sa->hash == sb->hash &&
           memcmp(sa->chars, sb->chars, sa->length) == 0;
}

static bool poolIndexOf(PoolWriter *w, Value v, uint32_t *out) {
    uint32_t total = poolTotal(w);
    for (uint32_t i = 0; i < total; i++) {
        if (poolSame(poolAt(w, i), v)) {
            *out = i;
            return true;
        }
    }
    if (total >= JAIC_CONST_MAX) return false;

    jaiValueArrayPush(&w->extra, v);
    *out = total;
    return true;
}

static bool poolIndexOfString(PoolWriter *w, ObjString *s, uint32_t *out) {
    if (s == NULL) return false;
    return poolIndexOf(w, OBJ_VAL(s), out);
}

typedef struct {
    const ObjString **items;
    uint32_t          count;
    uint32_t          capacity;
    JaiTable          index;
} StrTab;

static void strTabInit(StrTab *st) {
    st->items = NULL;
    st->count = 0;
    st->capacity = 0;
    jaiTableInit(&st->index);
}

static void strTabFree(StrTab *st) {
    JAI_FREE_ARRAY(const ObjString *, st->items, st->capacity);
    jaiTableFree(&st->index);
    st->items = NULL;
    st->count = 0;
    st->capacity = 0;
}

static bool strTabIntern(StrTab *st, const ObjString *s, uint32_t *out) {
    if (s == NULL) return false;

    Value existing;
    if (jaiTableGetInterned(&st->index, (ObjString *)s, &existing) &&
        IS_INT(existing)) {
        *out = (uint32_t)AS_INT(existing);
        return true;
    }
    if (st->count >= JAIC_CONST_MAX) return false;

    if (st->capacity < st->count + 1) {
        uint32_t oldCapacity = st->capacity;
        st->capacity = (uint32_t)JAI_GROW_CAP((int)oldCapacity);
        st->items = JAI_GROW_ARRAY(const ObjString *, st->items, oldCapacity,
                                   st->capacity);
    }
    st->items[st->count] = s;
    *out = st->count;
    (void)jaiTableSetInterned(&st->index, (ObjString *)s, INT_VAL(st->count));
    st->count++;
    return true;
}

static void bufWriteUleb(JaiBuf *b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0) byte |= 0x80u;
        jaiBufPush(b, byte);
    } while (v != 0);
}

static void writeStrTab(JaiBuf *b, const StrTab *st) {
    bufWriteUleb(b, st->count);
    for (uint32_t i = 0; i < st->count; i++) {
        const ObjString *s = st->items[i];
        bufWriteUleb(b, s->length);
        jaiBufAppend(b, s->chars, s->length);
    }
}

static bool writeFunction(JaiBuf *b, JaiBuf *sidecar, StrTab *st,
                          const ObjFunction *fn, int depth);
static bool writeConstant(JaiBuf *b, JaiBuf *sidecar, PoolWriter *w, StrTab *st,
                          Value v, int depth);

static bool writeConstant(JaiBuf *b, JaiBuf *sidecar, PoolWriter *w, StrTab *st,
                          Value v, int depth) {
    if (depth > JAIC_MAX_DEPTH) return false;

    switch (jaiValueType(v)) {
    case VAL_NULL:
        jaiBufPush(b, K_NULL);
        return true;
    case VAL_BOOL:
        jaiBufPush(b, K_BOOL);
        jaiBufPush(b, AS_BOOL(v) ? 1u : 0u);
        return true;
    case VAL_INT:
        jaiBufPush(b, K_INT);
        jaiBufWriteU64(b, (uint64_t)AS_INT(v));
        return true;
    case VAL_FLOAT:
        jaiBufPush(b, K_FLOAT);
        jaiBufWriteF64(b, AS_FLOAT(v));
        return true;
    case VAL_OBJ:
        break;
    }

    Obj *o = AS_OBJ(v);
    if (o == NULL) return false;

    switch (o->type) {
    case OBJ_STRING: {
        uint32_t index = 0;
        if (!strTabIntern(st, (const ObjString *)o, &index)) return false;
        jaiBufPush(b, K_STRREF);
        bufWriteUleb(b, index);
        return true;
    }
    case OBJ_BYTES: {
        const ObjBytes *bytes = (const ObjBytes *)o;
        jaiBufPush(b, K_BYTES);
        jaiBufWriteU32(b, bytes->length);
        jaiBufAppend(b, bytes->data, bytes->length);
        return true;
    }
    case OBJ_FUNCTION:
        jaiBufPush(b, K_FUNC);
        return writeFunction(b, sidecar, st, (const ObjFunction *)o, depth + 1);
    case OBJ_TUPLE: {
        const ObjTuple *t = (const ObjTuple *)o;
        jaiBufPush(b, K_TUPLE);
        jaiBufWriteU32(b, t->count);
        for (uint32_t i = 0; i < t->count; i++) {
            if (!writeConstant(b, sidecar, w, st, t->items[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

static bool initFlagIsRecoverable(const ObjFunction *fn) {
    bool marked  = (fn->flags & FN_INIT) != 0;
    bool derived = (fn->flags & FN_METHOD) != 0 && fn->name != NULL &&
                   fn->name->length == 4 &&
                   memcmp(fn->name->chars, "init", 4) == 0;
    return derived || !marked;
}

static bool writeFunction(JaiBuf *b, JaiBuf *sidecar, StrTab *st,
                          const ObjFunction *fn, int depth) {
    if (fn == NULL || depth > JAIC_MAX_DEPTH) return false;
    if (fn->flags & ~JAIC_KNOWN_FN_FLAGS) return false;
    if (!initFlagIsRecoverable(fn)) return false;
    if (fn->chunk.count < 0 || fn->chunk.lineStreamLen < 0) return false;
    if ((fn->chunk.count > 0 && fn->chunk.code == NULL) ||
        (fn->chunk.lineStreamLen > 0 && fn->chunk.lineStream == NULL) ||
        (fn->exceptionCount > 0 && fn->exceptions == NULL) ||
        (fn->defaultCount > 0 && fn->defaultOffsets == NULL) ||
        (fn->paramCount > 0 && fn->paramNames == NULL)) {
        return false;
    }

    PoolWriter w = { &fn->chunk.constants, { NULL, 0, 0 } };
    JaiBuf constants;
    uint32_t *paramIndices = NULL;
    uint32_t nameIndex = JAIC_NO_NAME;
    bool ok = true;

    jaiBufInit(&constants);

    if (fn->name != NULL && !poolIndexOfString(&w, fn->name, &nameIndex)) {
        ok = false;
    }
    if (ok && fn->paramCount > 0) {
        paramIndices = JAI_ALLOC(uint32_t, fn->paramCount);
        for (uint16_t i = 0; i < fn->paramCount && ok; i++) {
            ObjString *name = fn->paramNames[i];
            if (name == NULL) {
                paramIndices[i] = JAIC_NO_NAME;
            } else if (!poolIndexOfString(&w, name, &paramIndices[i])) {
                ok = false;
            }
        }
    }

    for (uint32_t i = 0; ok && i < poolTotal(&w); i++) {
        ok = writeConstant(&constants, sidecar, &w, st, poolAt(&w, i),
                           depth + 1);
    }

    uint32_t constCount = poolTotal(&w);
    if (ok && constCount >= JAIC_CONST_MAX) ok = false;

    if (ok) {
        jaiBufWriteU32(b, nameIndex);
        jaiBufPush(b, fn->arity);
        jaiBufWriteU16(b, (uint16_t)(fn->flags & 0xFFFFu));
        jaiBufWriteU16(b, fn->maxSlots);
        jaiBufWriteU16(b, fn->upvalueCount);

        jaiBufWriteU32(b, (uint32_t)fn->chunk.count);
        jaiBufAppend(b, fn->chunk.code, (size_t)fn->chunk.count);

        jaiBufWriteU32(b, constCount);
        jaiBufAppend(b, constants.data, constants.count);

        if (sidecar != NULL) {
            jaiBufWriteU32(b, 0);
            jaiBufWriteU32(sidecar, (uint32_t)fn->chunk.lineStreamLen);
            jaiBufAppend(sidecar, fn->chunk.lineStream,
                         (size_t)fn->chunk.lineStreamLen);
        } else {
            jaiBufWriteU32(b, (uint32_t)fn->chunk.lineStreamLen);
            jaiBufAppend(b, fn->chunk.lineStream,
                         (size_t)fn->chunk.lineStreamLen);
        }

        jaiBufWriteU16(b, fn->exceptionCount);
        for (uint16_t i = 0; i < fn->exceptionCount; i++) {
            const ExceptionEntry *e = &fn->exceptions[i];
            jaiBufWriteU32(b, e->start);
            jaiBufWriteU32(b, e->end);
            jaiBufWriteU32(b, e->handler);
            jaiBufWriteU32(b, e->typeConst);
        }

        jaiBufWriteU16(b, fn->defaultCount);
        for (uint8_t i = 0; i < fn->defaultCount; i++) {
            jaiBufWriteU32(b, fn->defaultOffsets[i]);
        }

        jaiBufWriteU16(b, fn->paramCount);
        for (uint16_t i = 0; i < fn->paramCount; i++) {
            jaiBufWriteU32(b, paramIndices[i]);
        }
    }

    if (paramIndices != NULL) JAI_FREE_ARRAY(uint32_t, paramIndices, fn->paramCount);
    jaiBufFree(&constants);
    jaiValueArrayFree(&w.extra);
    return ok;
}

static int64_t sourceMtime(const ObjModule *module) {
    struct stat st;
    if (module == NULL || module->path == NULL) return 0;
    if (stat(module->path->chars, &st) != 0) return 0;
    return (int64_t)st.st_mtime;
}

static bool writeModulePool(JaiBuf *b, StrTab *st, ObjModule *module,
                            uint32_t *outCount) {
    uint32_t count = 0;
    if (module != NULL) {
        int slot = 0;
        Value key, value;
        while (jaiTableNext(&module->exports, &slot, &key, &value)) {
            if (IS_STRING(key)) count++;
        }
    }
    if (count >= JAIC_CONST_MAX) return false;

    jaiBufWriteU32(b, count);
    if (module != NULL) {
        int slot = 0;
        Value key, value;
        while (jaiTableNext(&module->exports, &slot, &key, &value)) {
            if (!IS_STRING(key)) continue;
            uint32_t index = 0;
            if (!strTabIntern(st, AS_STRING(key), &index)) return false;
            jaiBufPush(b, K_STRREF);
            bufWriteUleb(b, index);
        }
    }
    *outCount = count;
    return true;
}

uint8_t *jaiSerializeModule(ObjModule *module, ObjFunction *body,
                            uint64_t sourceHash, uint32_t flags,
                            size_t *outSize, uint8_t **outSidecar,
                            size_t *outSidecarSize) {
    if (outSize != NULL) *outSize = 0;
    if (outSidecar != NULL) *outSidecar = NULL;
    if (outSidecarSize != NULL) *outSidecarSize = 0;
    if (body == NULL || flags > 0xFFFFu) return NULL;

    bool strip = (flags & JAIC_FLAG_DEBUG) == 0 && outSidecar != NULL;
    JaiBuf sidecarBuf;
    jaiBufInit(&sidecarBuf);
    JaiBuf *sidecar = strip ? &sidecarBuf : NULL;

    JaiBuf b;
    jaiBufInit(&b);
    jaiBufAppend(&b, JAIC_MAGIC, 4);
    jaiBufWriteU16(&b, JAIC_VERSION);
    jaiBufWriteU16(&b, (uint16_t)flags);
    jaiBufWriteU32(&b, JAI_COMPILER_VERSION);
    jaiBufWriteU32(&b, JAI_BUILD_ID);
    jaiBufWriteU64(&b, sourceHash);

    const ObjString *path = module != NULL ? module->path : NULL;
    uint32_t pathLen = path != NULL ? path->length : 0;
    if (pathLen > UINT16_MAX) {
        jaiBufFree(&b);
        return NULL;
    }
    jaiBufWriteU16(&b, (uint16_t)pathLen);
    if (pathLen > 0) jaiBufAppend(&b, path->chars, pathLen);
    jaiBufWriteU64(&b, (uint64_t)sourceMtime(module));

    StrTab st;
    strTabInit(&st);
    JaiBuf body_buf;
    jaiBufInit(&body_buf);

    uint32_t exportCount = 0;
    bool ok = writeModulePool(&body_buf, &st, module, &exportCount);
    if (ok) ok = writeFunction(&body_buf, sidecar, &st, body, 0);

    if (ok) {
        jaiBufWriteU32(&body_buf, exportCount);
        for (uint32_t i = 0; i < exportCount; i++) {
            jaiBufWriteU32(&body_buf, i);
        }
        jaiBufWriteU32(&body_buf, 0);
    }

    if (ok) {
        writeStrTab(&b, &st);
        jaiBufAppend(&b, body_buf.data, body_buf.count);
    }

    jaiBufFree(&body_buf);
    strTabFree(&st);

    if (!ok) {
        jaiBufFree(&b);
        jaiBufFree(&sidecarBuf);
        return NULL;
    }

    if (strip && sidecarBuf.count > 0) {
        JaiBuf sc;
        jaiBufInit(&sc);
        jaiBufAppend(&sc, JAID_MAGIC, 4);
        jaiBufWriteU16(&sc, JAID_VERSION);
        jaiBufWriteU16(&sc, 0);
        jaiBufWriteU64(&sc, sourceHash);
        jaiBufAppend(&sc, sidecarBuf.data, sidecarBuf.count);
        jaiBufWriteU32(&sc, jaiCrc32(sc.data, sc.count));
        if (outSidecar != NULL) *outSidecar = sc.data;
        if (outSidecarSize != NULL) *outSidecarSize = sc.count;
    }
    jaiBufFree(&sidecarBuf);

    jaiBufWriteU32(&b, jaiCrc32(b.data, b.count));

    size_t size = b.count;
    uint8_t *data = b.data;
    if (b.capacity > size) data = (uint8_t *)jaiRealloc(b.data, b.capacity, size);
    jaiBufInit(&b);

    if (outSize != NULL) *outSize = size;
    return data;
}
