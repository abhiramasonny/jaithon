// The .jaic reader: bounds-checked cursor, constant and function records, and entry points.

#include "vm/bytecode/serialize_internal.h"

typedef struct Cursor_ {
    const uint8_t *data;
    size_t         size;
    size_t         pos;
    bool           bad;
    uint16_t       version;
    Value         *strings;
    uint32_t       stringCount;
    struct Cursor_ *sidecar;
} Cursor;

static size_t curLeft(const Cursor *c) {
    if (c->bad || c->pos > c->size) return 0;
    return c->size - c->pos;
}

static bool curTake(Cursor *c, size_t n, const uint8_t **out) {
    if (c->bad || n > curLeft(c)) {
        c->bad = true;
        return false;
    }
    if (out != NULL) *out = c->data + c->pos;
    c->pos += n;
    return true;
}

static bool curSkip(Cursor *c, size_t n) { return curTake(c, n, NULL); }

static bool curFits(const Cursor *c, uint64_t count, uint64_t each) {
    return !c->bad && count <= (uint64_t)curLeft(c) / (each > 0 ? each : 1);
}

static uint8_t curU8(Cursor *c) {
    const uint8_t *p;
    if (!curTake(c, 1, &p)) return 0;
    return p[0];
}

static uint16_t curU16(Cursor *c) {
    const uint8_t *p;
    if (!curTake(c, 2, &p)) return 0;
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t curU32(Cursor *c) {
    const uint8_t *p;
    if (!curTake(c, 4, &p)) return 0;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t curU64(Cursor *c) {
    const uint8_t *p;
    if (!curTake(c, 8, &p)) return 0;
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static double curF64(Cursor *c) {
    uint64_t bits = curU64(c);
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static bool curUleb(Cursor *c, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    for (int i = 0; i < 10; i++) {
        const uint8_t *p = NULL;
        if (!curTake(c, 1, &p)) return false;
        if (shift < 64) v |= (uint64_t)(p[0] & 0x7Fu) << shift;
        shift += 7;
        if ((p[0] & 0x80u) == 0) {
            *out = v;
            return true;
        }
    }
    c->bad = true;
    return false;
}

// The intern table holds its strings weakly, so the array must stay a GC root until the pools reference them.
static bool readStrTab(Cursor *c) {
    uint64_t count = 0;
    if (!curUleb(c, &count)) return false;
    if (count >= JAIC_CONST_MAX) return false;
    if (count == 0) return true;
    if (!curFits(c, count, 1)) return false;

    c->strings = JAI_ALLOC(Value, (size_t)count);
    for (uint64_t i = 0; i < count; i++) c->strings[i] = NULL_VAL;
    c->stringCount = (uint32_t)count;
    jaiGCPushRootRange(c->strings, (int)count);

    for (uint64_t i = 0; i < count; i++) {
        uint64_t len = 0;
        if (!curUleb(c, &len)) return false;
        if (len > curLeft(c)) return false;
        const uint8_t *p = NULL;
        if (!curTake(c, (size_t)len, &p)) return false;
        ObjString *s = jaiStringIntern((const char *)p, (uint32_t)len);
        if (s == NULL) return false;
        c->strings[i] = OBJ_VAL(s);
    }
    return true;
}

uint32_t readU32At(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static ObjFunction *readFunction(Cursor *c, ObjModule *module, int depth);

static ObjString *poolString(const ValueArray *pool, uint32_t index) {
    if (index >= (uint32_t)pool->count) return NULL;
    Value v = pool->data[index];
    return IS_STRING(v) ? AS_STRING(v) : NULL;
}

static bool readBlob(Cursor *c, const uint8_t **out, uint32_t *outLen) {
    uint32_t len = curU32(c);
    if (c->bad || len > curLeft(c)) {
        c->bad = true;
        return false;
    }
    const uint8_t *p = NULL;
    if (len > 0 && !curTake(c, len, &p)) return false;
    *out = p;
    *outLen = len;
    return true;
}

static bool readConstant(Cursor *c, ObjModule *module, Value *out, int depth);

static bool readTuple(Cursor *c, ObjModule *module, Value *out, int depth) {
    uint32_t count = curU32(c);
    if (c->bad || count > JAIC_CONST_MAX || !curFits(c, count, 1) ||
        count > (uint32_t)INT_MAX) {
        return false;
    }

    Value *items = count > 0 ? JAI_ALLOC(Value, count) : NULL;
    int rooted = 0;
    bool ok = true;

    for (uint32_t i = 0; i < count && ok; i++) {
        Value v;
        ok = readConstant(c, module, &v, depth + 1);
        if (!ok) break;
        items[i] = v;
        jaiGCPushRoot(v);
        rooted++;
    }

    ObjTuple *t = ok ? jaiTupleNew(items, (int)count) : NULL;
    jaiGCPopRoots(rooted);
    if (items != NULL) JAI_FREE_ARRAY(Value, items, count);

    if (!ok || t == NULL) return false;
    *out = OBJ_VAL(t);
    return true;
}

static bool readConstant(Cursor *c, ObjModule *module, Value *out, int depth) {
    if (depth > JAIC_MAX_DEPTH) {
        c->bad = true;
        return false;
    }

    uint8_t tag = curU8(c);
    if (c->bad) return false;

    switch (tag) {
    case K_NULL:
        *out = NULL_VAL;
        return true;
    case K_BOOL: {
        uint8_t v = curU8(c);
        if (c->bad || v > 1) return false;
        *out = BOOL_VAL(v != 0);
        return true;
    }
    case K_INT: {
        uint64_t bits = curU64(c);
        if (c->bad) return false;
        *out = INT_VAL((int64_t)bits);
        return true;
    }
    case K_FLOAT: {
        double d = curF64(c);
        if (c->bad) return false;
        *out = FLOAT_VAL(d);
        return true;
    }
    case K_STRREF: {
        uint64_t index = 0;
        if (!curUleb(c, &index)) return false;
        if (c->strings == NULL || index >= c->stringCount) return false;
        if (!IS_STRING(c->strings[index])) return false;
        *out = c->strings[index];
        return true;
    }
    case K_BYTES: {
        const uint8_t *p = NULL;
        uint32_t len = 0;
        if (!readBlob(c, &p, &len)) return false;
        ObjBytes *bytes = jaiBytesNew(p, len);
        if (bytes == NULL) return false;
        *out = OBJ_VAL(bytes);
        return true;
    }
    case K_FUNC: {
        ObjFunction *fn = readFunction(c, module, depth + 1);
        if (fn == NULL) return false;
        *out = OBJ_VAL(fn);
        return true;
    }
    case K_TUPLE:
        return readTuple(c, module, out, depth);
    default:
        return false;
    }
}

static bool readConstantPool(Cursor *c, ObjModule *module, ValueArray *out,
                             uint32_t count, int depth, int *pushedRoots) {
    for (uint32_t i = 0; i < count; i++) {
        if (curLeft(c) == 0) return false;

        Value v = NULL_VAL;
        if (!readConstant(c, module, &v, depth)) return false;

        jaiValueArrayPush(out, v);
        if (pushedRoots != NULL) {
            jaiGCPushRoot(v);
            (*pushedRoots)++;
        }
    }
    return true;
}

static bool rebuildCaches(Chunk *chunk) {
    long maxIndex = -1;

    for (int off = 0; off < chunk->count;) {
        uint8_t raw = chunk->code[off];
        if (raw >= OP_COUNT) return false;
        OpCode op = (OpCode)raw;

        int size = jaiOpOperandSize(op);
        if (op == OP_CLOSURE) {
            if (off + 1 + 3 > chunk->count) return false;
            uint32_t k = jaiReadU24(chunk->code + off + 1);
            if (k >= (uint32_t)chunk->constants.count) return false;
            Value fn = chunk->constants.data[k];
            if (!IS_FUNCTION(fn)) return false;
            size = 3 + 3 * (int)AS_FUNCTION(fn)->upvalueCount;
        }
        if (size < 0 || off > chunk->count - 1 - size) return false;

        int cacheAt = jaiOpCacheOperand(op);
        if (cacheAt >= 0) {
            long idx = (long)jaiReadU16(chunk->code + off + 1 + cacheAt);
            if (idx > maxIndex) maxIndex = idx;
        }
        off += 1 + size;
    }

    return jaiChunkReserveCaches(chunk, (int)(maxIndex + 1)) &&
           chunk->cacheCount == (int)(maxIndex + 1);
}

static ObjFunction *readFunction(Cursor *c, ObjModule *module, int depth) {
    if (depth > JAIC_MAX_DEPTH) {
        c->bad = true;
        return NULL;
    }

    ObjFunction *fn = jaiFunctionNew();
    jaiGCPushRoot(OBJ_VAL(fn));
    int roots = 1;

    fn->module = module;
    fn->chunk.sourceFileId = module != NULL ? module->sourceFileId : -1;

    uint32_t nameIndex = curU32(c);
    uint8_t arity = curU8(c);
    uint32_t flags = c->version >= JAIC_VERSION_FNFLAGS16 ? curU16(c) : curU8(c);
    uint16_t maxSlots = curU16(c);
    uint16_t upvalueCount = curU16(c);
    if (c->bad || upvalueCount > JAI_MAX_UPVALUES) goto fail;

    {
        uint32_t codeLength = curU32(c);
        if (c->bad || codeLength > curLeft(c) || codeLength > (uint32_t)INT_MAX) {
            goto fail;
        }
        if (codeLength > 0) {
            const uint8_t *p = NULL;
            if (!curTake(c, codeLength, &p)) goto fail;
            fn->chunk.code = JAI_ALLOC(uint8_t, codeLength);
            memcpy(fn->chunk.code, p, codeLength);
            fn->chunk.count = (int)codeLength;
            fn->chunk.capacity = (int)codeLength;
        }
    }

    {
        uint32_t constCount = curU32(c);
        if (c->bad || constCount >= JAIC_CONST_MAX || !curFits(c, constCount, 1)) {
            goto fail;
        }
        if (!readConstantPool(c, module, &fn->chunk.constants, constCount,
                              depth + 1, NULL)) {
            goto fail;
        }
    }

    {
        uint32_t lineBytes = curU32(c);
        if (c->bad || lineBytes > curLeft(c) || lineBytes > (uint32_t)INT_MAX) {
            goto fail;
        }
        Cursor *lineSrc = c;
        if (lineBytes == 0 && c->sidecar != NULL) {
            uint32_t sidecarBytes = curU32(c->sidecar);
            if (c->sidecar->bad || sidecarBytes > curLeft(c->sidecar)) {
                c->sidecar = NULL;
            } else {
                lineBytes = sidecarBytes;
                lineSrc = c->sidecar;
            }
        }
        if (lineBytes > 0) {
            const uint8_t *p = NULL;
            if (!curTake(lineSrc, lineBytes, &p)) goto fail;
            fn->chunk.lineStream = JAI_ALLOC(uint8_t, lineBytes);
            memcpy(fn->chunk.lineStream, p, lineBytes);
            fn->chunk.lineStreamLen = (int)lineBytes;
            fn->chunk.lineStreamCap = (int)lineBytes;
        }
    }

    {
        uint16_t excCount = curU16(c);
        if (c->bad || !curFits(c, excCount, JAIC_EXC_ENTRY)) goto fail;
        if (excCount > 0) {
            fn->exceptions = JAI_ALLOC(ExceptionEntry, excCount);
            fn->exceptionCount = excCount;
            for (uint16_t i = 0; i < excCount; i++) {
                fn->exceptions[i].start = curU32(c);
                fn->exceptions[i].end = curU32(c);
                fn->exceptions[i].handler = curU32(c);
                fn->exceptions[i].typeConst = curU32(c);
            }
            if (c->bad) goto fail;
        }
    }

    {
        uint16_t defaultCount = curU16(c);
        if (c->bad || defaultCount > UINT8_MAX ||
            !curFits(c, defaultCount, JAIC_U32_ENTRY)) {
            goto fail;
        }
        if (defaultCount > 0) {
            fn->defaultOffsets = JAI_ALLOC(uint32_t, defaultCount);
            fn->defaultCount = (uint8_t)defaultCount;
            for (uint16_t i = 0; i < defaultCount; i++) {
                fn->defaultOffsets[i] = curU32(c);
            }
            if (c->bad) goto fail;
        }
    }

    {
        uint16_t paramCount = curU16(c);
        if (c->bad || !curFits(c, paramCount, JAIC_U32_ENTRY)) goto fail;
        if (paramCount > 0) {
            ObjString **names = JAI_ALLOC(ObjString *, paramCount);
            memset(names, 0, sizeof(ObjString *) * (size_t)paramCount);
            fn->paramNames = names;
            fn->paramCount = paramCount;
            for (uint16_t i = 0; i < paramCount; i++) {
                uint32_t idx = curU32(c);
                if (idx == JAIC_NO_NAME) continue;
                names[i] = poolString(&fn->chunk.constants, idx);
                if (names[i] == NULL) goto fail;
            }
            if (c->bad) goto fail;
        }
    }

    if (nameIndex != JAIC_NO_NAME) {
        ObjString *name = poolString(&fn->chunk.constants, nameIndex);
        if (name == NULL) goto fail;
        fn->name = name;
        fn->qualifiedName = name;
    }

    fn->arity = arity;
    fn->flags = flags;
    fn->maxSlots = maxSlots;
    fn->upvalueCount = upvalueCount;
    if ((flags & FN_METHOD) && fn->name != NULL && fn->name->length == 4 &&
        memcmp(fn->name->chars, "init", 4) == 0) {
        fn->flags |= FN_INIT;
    }

    for (uint16_t i = 0; i < fn->exceptionCount; i++) {
        const ExceptionEntry *e = &fn->exceptions[i];
        if (e->start > e->end || e->end > (uint32_t)fn->chunk.count ||
            e->handler >= (uint32_t)fn->chunk.count) {
            goto fail;
        }
        if (e->typeConst != UINT32_MAX &&
            e->typeConst >= (uint32_t)fn->chunk.constants.count) {
            goto fail;
        }
    }
    for (uint8_t i = 0; i < fn->defaultCount; i++) {
        if (fn->defaultOffsets[i] >= (uint32_t)fn->chunk.count) goto fail;
    }

    if (!rebuildCaches(&fn->chunk)) goto fail;
    if ((fn->flags & FN_TRACE) && fn->chunk.caches != NULL) {
        for (int i = 0; i < fn->chunk.cacheCount; i++) {
            fn->chunk.caches[i].obsBudget = JAI_IC_OBS_BUDGET_TRACE;
        }
    }

    jaiGCPopRoots(roots);
    return fn;

fail:
    c->bad = true;
    jaiGCPopRoots(roots);
    return NULL;
}

#define JAIC_MIN_SIZE 32u

static bool jaiSeedAnyVersion(void) {
    static int state = -1;
    if (state < 0) {
        const char *v = getenv("JAITHON_SEED_ANY");
        state = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        if (state) {
            fprintf(stderr,
                    "warning: JAITHON_SEED_ANY is set -- the seed's minimum "
                    "version is not being enforced.\n"
                    "note: this exists to reseed a wedged tree; run `make "
                    "reseed` and then unset it.\n");
        }
    }
    return state == 1;
}

ObjFunction *deserializeWithSidecar(const uint8_t *data, size_t size,
                                    ObjModule *module,
                                    uint64_t expectedHash, bool fromSeed,
                                    const uint8_t *sidecar,
                                    size_t sidecarSize,
                                    size_t sidecarOffset);

static ObjFunction *deserialize(const uint8_t *data, size_t size,
                                ObjModule *module, uint64_t expectedHash,
                                bool fromSeed) {
    return deserializeWithSidecar(data, size, module, expectedHash, fromSeed,
                                  NULL, 0, 0);
}

ObjFunction *jaiDeserializeSeed(const uint8_t *data, size_t size,
                                ObjModule *module, uint64_t expectedHash) {
    return deserialize(data, size, module, expectedHash, true);
}

ObjFunction *jaiDeserializeModule(const uint8_t *data, size_t size,
                                  ObjModule *module, uint64_t expectedHash) {
    return deserialize(data, size, module, expectedHash, false);
}

ObjFunction *deserializeWithSidecar(const uint8_t *data, size_t size,
                                    ObjModule *module,
                                    uint64_t expectedHash, bool fromSeed,
                                    const uint8_t *sidecar,
                                    size_t sidecarSize,
                                    size_t sidecarOffset) {
    if (data == NULL || module == NULL || size < JAIC_MIN_SIZE) return NULL;
    if (memcmp(data, JAIC_MAGIC, 4) != 0) return NULL;

    if (jaiCrc32(data, size - 4) != readU32At(data + size - 4)) return NULL;

    Cursor c = { data, size - 4, 4, false, 0, NULL, 0, NULL };
    Cursor sidecarCursor = { sidecar, sidecarSize, sidecarOffset, false, 0,
                             NULL, 0, NULL };
    if (sidecar != NULL) c.sidecar = &sidecarCursor;

    uint16_t version = curU16(&c);
    if (version < JAIC_VERSION_MIN || version > JAIC_VERSION) return NULL;
    c.version = version;
    (void)curU16(&c);
    uint32_t recordedCompiler = curU32(&c);
    if (jaiSeedAnyVersion()) {
    } else if (fromSeed) {
        if (recordedCompiler > JAI_COMPILER_VERSION ||
            recordedCompiler < JAI_SEED_MIN_VERSION) {
            static bool told = false;
            if (!told) {
                told = true;
                fprintf(stderr,
                        "jaithon: the seed declares compiler version %u; this "
                        "build accepts %u..%u.\n"
                        "note: the seed is the only bootstrap, so nothing can "
                        "compile until this is resolved.\n"
                        "help: JAITHON_SEED_ANY=1 make reseed  -- then rebuild "
                        "and unset it.\n",
                        (unsigned)recordedCompiler,
                        (unsigned)JAI_SEED_MIN_VERSION,
                        (unsigned)JAI_COMPILER_VERSION);
            }
            return NULL;
        }
    } else if (recordedCompiler != JAI_COMPILER_VERSION) {
        return NULL;
    }
    uint32_t recordedBuildId = curU32(&c);
    if (!fromSeed && recordedBuildId != JAI_BUILD_ID) return NULL;
    uint64_t recordedHash = curU64(&c);
    if (!fromSeed && recordedHash != expectedHash) return NULL;

    uint16_t pathLen = curU16(&c);
    if (!curSkip(&c, pathLen)) return NULL;
    (void)curU64(&c);
    if (c.bad) return NULL;

    ValueArray modulePool;
    jaiValueArrayInit(&modulePool);
    int poolRoots = 0;
    ObjFunction *body = NULL;
    bool ok = true;

    if (version >= JAIC_VERSION_STRTAB) {
        ok = readStrTab(&c);
    }

    uint32_t poolCount = ok ? curU32(&c) : 0;
    if (ok && (c.bad || poolCount >= JAIC_CONST_MAX ||
               !curFits(&c, poolCount, 1))) {
        ok = false;
    }
    if (ok) {
        ok = readConstantPool(&c, module, &modulePool, poolCount, 0, &poolRoots);
    }

    if (ok) {
        body = readFunction(&c, module, 0);
        ok = body != NULL;
    }
    if (ok) {
        jaiGCPushRoot(OBJ_VAL(body));
        poolRoots++;
    }

    uint32_t exportCount = 0;
    uint32_t *exportIndices = NULL;
    if (ok) {
        exportCount = curU32(&c);
        if (c.bad || !curFits(&c, exportCount, JAIC_U32_ENTRY)) {
            ok = false;
        } else if (exportCount > 0) {
            exportIndices = JAI_ALLOC(uint32_t, exportCount);
            for (uint32_t i = 0; i < exportCount; i++) {
                exportIndices[i] = curU32(&c);
                if (poolString(&modulePool, exportIndices[i]) == NULL) ok = false;
            }
            if (c.bad) ok = false;
        }
    }

    if (ok) {
        uint32_t importCount = curU32(&c);
        if (c.bad || !curFits(&c, importCount, 2 * JAIC_U32_ENTRY)) {
            ok = false;
        } else {
            for (uint32_t i = 0; i < importCount && ok; i++) {
                uint32_t pathIndex = curU32(&c);
                uint32_t aliasIndex = curU32(&c);
                if (c.bad) { ok = false; break; }
                if (poolString(&modulePool, pathIndex) == NULL) ok = false;
                if (aliasIndex != JAIC_NO_NAME &&
                    poolString(&modulePool, aliasIndex) == NULL) {
                    ok = false;
                }
            }
        }
    }

    if (ok && (c.bad || c.pos != c.size)) ok = false;

    if (ok) {
        for (uint32_t i = 0; i < exportCount; i++) {
            ObjString *name = poolString(&modulePool, exportIndices[i]);
            (void)jaiTableSetInterned(&module->exports, name, BOOL_VAL(true));
        }
    }

    if (exportIndices != NULL) {
        JAI_FREE_ARRAY(uint32_t, exportIndices, exportCount);
    }
    jaiValueArrayFree(&modulePool);
    jaiGCPopRoots(poolRoots);
    if (c.strings != NULL) {
        jaiGCPopRootRange();
        JAI_FREE_ARRAY(Value, c.strings, c.stringCount);
    }
    return ok ? body : NULL;
}
