// Message codec: deep-copies a value graph into one malloc'd block and rebuilds it in the receiving isolate.

#include <inttypes.h>
#include <stdlib.h>

#include "runtime/isolate.h"
#include "vm/gc.h"

enum {
    TAG_NULL, TAG_TRUE, TAG_FALSE, TAG_INT, TAG_FLOAT, TAG_STR, TAG_BYTES,
    TAG_LIST, TAG_TUPLE, TAG_DICT, TAG_SET, TAG_ENUM, TAG_INSTANCE, TAG_REF,
    TAG_SHARED, TAG_VIEW,
};

#define MSG_MAX_DEPTH 512

typedef enum { SEG_ITEM, SEG_KEY, SEG_VALUE, SEG_ELEMENT, SEG_FIELD, SEG_PAYLOAD } SegKind;

typedef struct {
    SegKind     kind;
    int64_t     index;
    Value       key;
    const char *name;
} PathSeg;

typedef struct {
    uint8_t    *buf;
    size_t      len, cap;
    JaiShared **shared;
    uint32_t    sharedCount, sharedCap;
    Obj       **seen;
    uint32_t    seenCount, seenCap;
    uint32_t   *index;
    uint32_t    indexCap;
    PathSeg     path[MSG_MAX_DEPTH];
    int         depth;
    const char *root;
} Encoder;

static _Thread_local Encoder sEnc;

void jaiMsgReleaseScratch(void) {
    free(sEnc.buf);
    free(sEnc.shared);
    free(sEnc.seen);
    free(sEnc.index);
    memset(&sEnc, 0, sizeof sEnc);
}

static void reserve(Encoder *e, size_t more) {
    if (e->len + more <= e->cap) return;
    size_t cap = e->cap < 256 ? 256 : e->cap;
    while (cap < e->len + more) cap *= 2;
    uint8_t *grown = (uint8_t *)realloc(e->buf, cap);
    if (grown == NULL) JAI_PANIC("out of memory encoding a message");
    e->buf = grown;
    e->cap = cap;
}

static inline void put(Encoder *e, const void *p, size_t n) {
    if (n == 0) return;
    reserve(e, n);
    memcpy(e->buf + e->len, p, n);
    e->len += n;
}

static inline void putTag(Encoder *e, uint8_t tag) { put(e, &tag, 1); }
static inline void putU32(Encoder *e, uint32_t v) { put(e, &v, 4); }

static void putText(Encoder *e, const char *s, size_t n) {
    putU32(e, (uint32_t)n);
    put(e, s, n);
}

static uint32_t hashObj(const Obj *o, uint32_t mask) {
    return (uint32_t)(((uintptr_t)o >> 4) * 0x9e3779b1u) & mask;
}

static void indexRebuild(Encoder *e, uint32_t cap) {
    free(e->index);
    e->index = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (e->index == NULL) JAI_PANIC("out of memory encoding a message");
    e->indexCap = cap;
    for (uint32_t i = 0; i < e->seenCount; i++) {
        uint32_t h = hashObj(e->seen[i], cap - 1);
        while (e->index[h] != 0) h = (h + 1) & (cap - 1);
        e->index[h] = i + 1;
    }
}

static bool seenBefore(Encoder *e, const Obj *o, uint32_t *at) {
    if (e->seenCount <= 16) {
        for (uint32_t i = 0; i < e->seenCount; i++) {
            if (e->seen[i] == o) { *at = i; return true; }
        }
        return false;
    }
    uint32_t mask = e->indexCap - 1;
    for (uint32_t h = hashObj(o, mask);; h = (h + 1) & mask) {
        uint32_t slot = e->index[h];
        if (slot == 0) return false;
        if (e->seen[slot - 1] == o) { *at = slot - 1; return true; }
    }
}

static void remember(Encoder *e, Obj *o) {
    if (e->seenCount == e->seenCap) {
        e->seenCap = e->seenCap < 16 ? 16 : e->seenCap * 2;
        e->seen = (Obj **)realloc(e->seen, e->seenCap * sizeof(Obj *));
        if (e->seen == NULL) JAI_PANIC("out of memory encoding a message");
    }
    e->seen[e->seenCount++] = o;
    if (e->seenCount <= 16) return;
    if (e->seenCount * 2 > e->indexCap) {
        indexRebuild(e, e->indexCap < 64 ? 64 : e->indexCap * 2);
        return;
    }
    uint32_t mask = e->indexCap - 1;
    uint32_t h = hashObj(o, mask);
    while (e->index[h] != 0) h = (h + 1) & mask;
    e->index[h] = e->seenCount;
}

static void renderKey(JaiBuf *b, Value key) {
    char text[64];
    if (IS_STRING(key)) {
        ObjString *s = AS_STRING(key);
        jaiBufPush(b, '"');
        jaiBufAppend(b, s->chars, s->length > 40 ? 40 : s->length);
        jaiBufPush(b, '"');
        return;
    }
    if (IS_INT(key)) {
        snprintf(text, sizeof text, "%" PRId64, AS_INT(key));
        jaiBufAppendStr(b, text);
        return;
    }
    jaiBufAppendStr(b, jaiTypeNameStatic(key));
}

static bool refuse(Encoder *e, const char *why) {
    JaiBuf b;
    jaiBufInit(&b);
    jaiBufAppendStr(&b, e->root);
    for (int i = 0; i < e->depth; i++) {
        const PathSeg *s = &e->path[i];
        char text[48];
        switch (s->kind) {
        case SEG_ITEM:
            snprintf(text, sizeof text, "[%" PRId64 "]", s->index);
            jaiBufAppendStr(&b, text);
            break;
        case SEG_PAYLOAD:
            snprintf(text, sizeof text, ".payload[%" PRId64 "]", s->index);
            jaiBufAppendStr(&b, text);
            break;
        case SEG_KEY:
            jaiBufAppendStr(&b, ".key ");
            renderKey(&b, s->key);
            break;
        case SEG_VALUE:
            jaiBufPush(&b, '[');
            renderKey(&b, s->key);
            jaiBufPush(&b, ']');
            break;
        case SEG_ELEMENT:
            jaiBufAppendStr(&b, ".element");
            break;
        case SEG_FIELD:
            jaiBufAppendStr(&b, ".field '");
            jaiBufAppendStr(&b, s->name);
            jaiBufPush(&b, '\'');
            break;
        }
    }
    jaiBufPush(&b, '\0');
    bool r = jaiThrow(vm.cTypeError, "cannot send %s: %s", (const char *)b.data, why);
    jaiBufFree(&b);
    return r;
}

static bool encodeValue(Encoder *e, Value v);

static bool enter(Encoder *e, SegKind kind) {
    if (e->depth >= MSG_MAX_DEPTH)
        return refuse(e, "the value is nested too deeply");
    e->path[e->depth].kind = kind;
    e->path[e->depth].index = 0;
    e->path[e->depth].key = NULL_VAL;
    e->path[e->depth].name = NULL;
    e->depth++;
    return true;
}

static bool classIdentity(Encoder *e, ObjModule *module, ObjString *name,
                          Value self, const char *what) {
    char path[JAI_MAX_PATH];
    Value bound;
    if (module == NULL || !jaiTableGet(&module->globals, OBJ_VAL(name), &bound) ||
        !IS_OBJ(bound) || AS_OBJ(bound) != AS_OBJ(self)) {
        char why[256];
        snprintf(why, sizeof why,
                 "%s '%s' is not defined at a module's top level, so the "
                 "receiver cannot find it", what, name->chars);
        return refuse(e, why);
    }
    if (!jaiSourcePathOf(module, path, sizeof path)) {
        char why[256];
        snprintf(why, sizeof why, "%s '%s' comes from a module with no source file",
                 what, name->chars);
        return refuse(e, why);
    }
    putText(e, path, strlen(path));
    putText(e, name->chars, name->length);
    return true;
}

static bool encodeInstance(Encoder *e, ObjInstance *inst) {
    ObjClass *klass = inst->klass;
    for (ObjClass *c = klass; c != NULL; c = c->superclass) {
        if (c->module == NULL) {
            char why[256];
            snprintf(why, sizeof why,
                     "instances of '%s' cannot be rebuilt in another isolate "
                     "because it extends the builtin class '%s'",
                     klass->name->chars, c->name->chars);
            return refuse(e, why);
        }
    }
    if (klass->sharedSize != 0 && IS_NULL(jaiSharedInstanceHandle(inst))) return false;
    putTag(e, TAG_INSTANCE);
    if (!classIdentity(e, klass->module, klass->name, OBJ_VAL(klass), "class"))
        return false;
    uint16_t n = 0;
    for (uint16_t i = 0; i < klass->fieldCount; i++)
        if (!klass->fields[i].isStatic) n++;
    put(e, &n, 2);
    for (uint16_t i = 0; i < klass->fieldCount; i++) {
        const FieldInfo *f = &klass->fields[i];
        if (f->isStatic) continue;
        putText(e, f->name->chars, f->name->length);
        if (!enter(e, SEG_FIELD)) return false;
        e->path[e->depth - 1].name = f->name->chars;
        Value fv = f->slot < inst->fieldCount ? inst->fields[f->slot] : NULL_VAL;
        if (!encodeValue(e, fv)) return false;
        e->depth--;
    }
    return true;
}

static uint32_t addShared(Encoder *e, JaiShared *ref) {
    if (e->sharedCount == e->sharedCap) {
        e->sharedCap = e->sharedCap < 4 ? 4 : e->sharedCap * 2;
        e->shared = (JaiShared **)realloc(e->shared, e->sharedCap * sizeof *e->shared);
        if (e->shared == NULL) JAI_PANIC("out of memory encoding a message");
    }
    e->shared[e->sharedCount] = ref;
    return e->sharedCount++;
}

static bool encodeView(Encoder *e, ObjList *l) {
    JaiSharedBuffer *b = jaiSharedBufferAt(l->items);
    if (b == NULL) return refuse(e, "a shared view whose buffer is gone");
    putTag(e, TAG_VIEW);
    putU32(e, addShared(e, &b->base));
    uint8_t head[2] = { l->stg, l->elemKind };
    put(e, head, 2);
    uint64_t offset = (uint64_t)((uint8_t *)l->items - b->data);
    put(e, &offset, 8);
    putU32(e, (uint32_t)l->count);
    return true;
}

static bool encodeList(Encoder *e, ObjList *l) {
    if (l->external) return encodeView(e, l);
    putTag(e, TAG_LIST);
    uint8_t head[2] = { l->stg, l->elemKind };
    put(e, head, 2);
    putU32(e, (uint32_t)l->count);
    if (l->stg != LIST_STORE_BOXED) {
        put(e, l->items, (size_t)l->count * jaiListStoreWidth(l->stg));
        return true;
    }
    if (!enter(e, SEG_ITEM)) return false;
    for (int i = 0; i < l->count; i++) {
        e->path[e->depth - 1].index = i;
        if (!encodeValue(e, ((Value *)l->items)[i])) return false;
    }
    e->depth--;
    return true;
}

static bool encodeTable(Encoder *e, JaiTable *t, bool pairs) {
    putU32(e, (uint32_t)t->count);
    int slot = 0;
    Value k, v;
    uint32_t written = 0;
    while (jaiTableNext(t, &slot, &k, &v)) {
        if (!enter(e, pairs ? SEG_KEY : SEG_ELEMENT)) return false;
        e->path[e->depth - 1].key = k;
        if (!encodeValue(e, k)) return false;
        e->depth--;
        if (pairs) {
            if (!enter(e, SEG_VALUE)) return false;
            e->path[e->depth - 1].key = k;
            if (!encodeValue(e, v)) return false;
            e->depth--;
        }
        written++;
    }
    if (written != (uint32_t)t->count) return refuse(e, "a dict or set changed while it was being sent");
    return true;
}

static bool encodeObject(Encoder *e, Obj *o, Value v) {
    switch (o->type) {
    case OBJ_STRING:
    case OBJ_STRBUF: {
        ObjString *s = AS_STRING(v);
        putTag(e, TAG_STR);
        putText(e, s->chars, s->length);
        return true;
    }
    case OBJ_BYTES: {
        ObjBytes *b = AS_BYTES(v);
        putTag(e, TAG_BYTES);
        putU32(e, b->length);
        put(e, b->data, b->length);
        return true;
    }
    case OBJ_SHARED: {
        uint32_t at = addShared(e, AS_SHARED(v)->ref);
        putTag(e, TAG_SHARED);
        putU32(e, at);
        return true;
    }
    default:
        break;
    }

    uint32_t at;
    if (seenBefore(e, o, &at)) {
        putTag(e, TAG_REF);
        putU32(e, at);
        return true;
    }

    switch (o->type) {
    case OBJ_LIST:
        remember(e, o);
        return encodeList(e, (ObjList *)o);
    case OBJ_TUPLE: {
        ObjTuple *t = (ObjTuple *)o;
        remember(e, o);
        putTag(e, TAG_TUPLE);
        putU32(e, t->count);
        if (!enter(e, SEG_ITEM)) return false;
        for (uint32_t i = 0; i < t->count; i++) {
            e->path[e->depth - 1].index = i;
            if (!encodeValue(e, t->items[i])) return false;
        }
        e->depth--;
        return true;
    }
    case OBJ_DICT: {
        ObjDict *d = (ObjDict *)o;
        remember(e, o);
        putTag(e, TAG_DICT);
        uint8_t kinds[2] = { d->keyKind, d->valKind };
        put(e, kinds, 2);
        return encodeTable(e, &d->table, true);
    }
    case OBJ_SET:
        remember(e, o);
        putTag(e, TAG_SET);
        return encodeTable(e, &((ObjSet *)o)->table, false);
    case OBJ_ENUM_VAL: {
        ObjEnumVal *ev = (ObjEnumVal *)o;
        remember(e, o);
        putTag(e, TAG_ENUM);
        if (ev->type == NULL) return refuse(e, "an enum value with no enum type");
        if (!classIdentity(e, ev->type->module, ev->type->name, OBJ_VAL(ev->type), "enum"))
            return false;
        put(e, &ev->tag, 2);
        put(e, &ev->count, 1);
        if (!enter(e, SEG_PAYLOAD)) return false;
        for (int i = 0; i < (int)ev->count; i++) {
            e->path[e->depth - 1].index = i;
            if (!encodeValue(e, ev->payload[i])) return false;
        }
        e->depth--;
        return true;
    }
    case OBJ_INSTANCE:
        remember(e, o);
        return encodeInstance(e, (ObjInstance *)o);
    default: {
        char why[160];
        snprintf(why, sizeof why,
                 "a %s cannot move between isolates; send data or a shared "
                 "object instead", jaiTypeNameStatic(v));
        return refuse(e, why);
    }
    }
}

static bool encodeValue(Encoder *e, Value v) {
    switch (jaiValueType(v)) {
    case VAL_NULL:  putTag(e, TAG_NULL); return true;
    case VAL_BOOL:  putTag(e, AS_BOOL(v) ? TAG_TRUE : TAG_FALSE); return true;
    case VAL_INT:   putTag(e, TAG_INT); put(e, &v.as.integer, 8); return true;
    case VAL_FLOAT: putTag(e, TAG_FLOAT); put(e, &v.as.number, 8); return true;
    case VAL_OBJ:   break;
    }
    return encodeObject(e, AS_OBJ(v), v);
}

static bool encodeScratch(Value v, const char *root) {
    Encoder *e = &sEnc;
    e->len = 0;
    e->sharedCount = 0;
    e->seenCount = 0;
    e->depth = 0;
    e->root = root;
    if (e->indexCap != 0) memset(e->index, 0, e->indexCap * sizeof(uint32_t));
    return encodeValue(e, v);
}

static JaiMsg *finishMsg(void) {
    Encoder *e = &sEnc;
    JaiMsg *msg = (JaiMsg *)malloc(sizeof(JaiMsg) + e->len);
    if (msg == NULL) JAI_PANIC("out of memory encoding a message");
    msg->len = e->len;
    msg->sharedCount = e->sharedCount;
    msg->borrowed = 0;
    msg->shared = NULL;
    memcpy(msg->data, e->buf, e->len);
    if (e->sharedCount > 0) {
        msg->shared = (JaiShared **)malloc(e->sharedCount * sizeof(JaiShared *));
        if (msg->shared == NULL) JAI_PANIC("out of memory encoding a message");
        for (uint32_t i = 0; i < e->sharedCount; i++) {
            msg->shared[i] = e->shared[i];
            jaiSharedRetain(e->shared[i]);
        }
    }
    return msg;
}

JaiMsg *jaiMsgEncode(Value v, const char *root) {
    if (!encodeScratch(v, root)) return NULL;
    return finishMsg();
}

JaiMsg *jaiMsgEncodeSmall(Value v, const char *root, JaiMsg *small) {
    if (!encodeScratch(v, root)) return NULL;
    Encoder *e = &sEnc;
    if (e->sharedCount != 0 || e->len > JAI_MSG_SMALL) return finishMsg();
    small->len = e->len;
    small->sharedCount = 0;
    small->borrowed = 1;
    small->shared = NULL;
    memcpy(small->data, e->buf, e->len);
    return small;
}

void jaiMsgFree(JaiMsg *msg) {
    if (msg == NULL || msg->borrowed) return;
    for (uint32_t i = 0; i < msg->sharedCount; i++) jaiSharedRelease(msg->shared[i]);
    free(msg->shared);
    free(msg);
}

typedef struct {
    const JaiMsg  *msg;
    const uint8_t *at;
    const uint8_t *end;
    Value         *objs;
    uint32_t       objCount, objCap;
    int            rooted;
    const uint8_t *lastPath;
    uint32_t       lastPathLen;
    const uint8_t *lastName;
    uint32_t       lastNameLen;
    Obj           *lastFound;
} Decoder;

static bool corrupt(void) {
    return jaiThrow(vm.cRuntimeError, "received a malformed message");
}

static bool take(Decoder *d, void *out, size_t n) {
    if ((size_t)(d->end - d->at) < n) return corrupt();
    if (n > 0) memcpy(out, d->at, n);
    d->at += n;
    return true;
}

static bool takeText(Decoder *d, const uint8_t **s, uint32_t *n) {
    if (!take(d, n, 4)) return false;
    if ((size_t)(d->end - d->at) < *n) return corrupt();
    *s = d->at;
    d->at += *n;
    return true;
}

static void keep(Decoder *d, Value v) {
    jaiGCPushRoot(v);
    d->rooted++;
}

static uint32_t slotFor(Decoder *d, Value v) {
    if (d->objCount == d->objCap) {
        d->objCap = d->objCap < 16 ? 16 : d->objCap * 2;
        d->objs = (Value *)realloc(d->objs, d->objCap * sizeof(Value));
        if (d->objs == NULL) JAI_PANIC("out of memory decoding a message");
    }
    d->objs[d->objCount] = v;
    if (!IS_NULL(v)) keep(d, v);
    return d->objCount++;
}

ObjModule *jaiIsolateModuleFor(const char *path) {
    ObjModule *m = jaiModuleByPath(path);
    if (m != NULL) return m;
    int slot = 0;
    Value key, value;
    char source[JAI_MAX_PATH];
    while (jaiTableNext(&vm.modules, &slot, &key, &value)) {
        if (!IS_MODULE(value)) continue;
        if (jaiSourcePathOf(AS_MODULE(value), source, sizeof source) &&
            strcmp(source, path) == 0)
            return AS_MODULE(value);
    }
    return jaiImportPath(path);
}

static bool resolveType(Decoder *d, ObjType want, Obj **out) {
    const uint8_t *path, *name;
    uint32_t pathLen, nameLen;
    if (!takeText(d, &path, &pathLen) || !takeText(d, &name, &nameLen)) return false;
    if (d->lastFound != NULL && d->lastFound->type == want &&
        pathLen == d->lastPathLen && nameLen == d->lastNameLen &&
        memcmp(path, d->lastPath, pathLen) == 0 && memcmp(name, d->lastName, nameLen) == 0) {
        *out = d->lastFound;
        return true;
    }
    char pathText[JAI_MAX_PATH];
    if (pathLen >= sizeof pathText) return corrupt();
    memcpy(pathText, path, pathLen);
    pathText[pathLen] = '\0';

    ObjModule *m = jaiIsolateModuleFor(pathText);
    if (m == NULL) {
        if (vm.hasException) return false;
        return jaiThrow(vm.cImportError, "cannot load '%s' to rebuild a received value",
                        pathText);
    }
    ObjString *key = jaiStringIntern((const char *)name, nameLen);
    Value found;
    if (!jaiTableGet(&m->globals, OBJ_VAL(key), &found) || !IS_OBJ(found) ||
        AS_OBJ(found)->type != want) {
        return jaiThrow(vm.cTypeError,
                        "cannot rebuild a received value: '%.*s' in '%s' is not the %s it was sent as",
                        (int)nameLen, (const char *)name, pathText,
                        want == OBJ_CLASS ? "class" : "enum");
    }
    d->lastPath = path;
    d->lastPathLen = pathLen;
    d->lastName = name;
    d->lastNameLen = nameLen;
    d->lastFound = AS_OBJ(found);
    *out = AS_OBJ(found);
    return true;
}

static bool decodeValue(Decoder *d, Value *out, int depth);

static bool decodeItems(Decoder *d, uint32_t n, Value **items, int depth) {
    *items = n > 0 ? (Value *)malloc(n * sizeof(Value)) : NULL;
    if (n > 0 && *items == NULL) JAI_PANIC("out of memory decoding a message");
    for (uint32_t i = 0; i < n; i++) {
        if (!decodeValue(d, &(*items)[i], depth + 1)) {
            free(*items);
            return false;
        }
        keep(d, (*items)[i]);
    }
    return true;
}

static bool decodeList(Decoder *d, Value *out, int depth) {
    uint8_t head[2];
    uint32_t n;
    if (!take(d, head, 2) || !take(d, &n, 4)) return false;
    if (head[0] > LIST_STORE_I32) return corrupt();
    ObjList *l = jaiListNew(0);
    *out = OBJ_VAL(l);
    (void)slotFor(d, *out);
    l->stg = head[0];
    if (l->stg > LIST_STORE_U8) jaiWideListsSeen = true;
    l->elemKind = head[1];
    if (n > 0) jaiListReserve(l, (int)n);
    if (head[0] != LIST_STORE_BOXED) {
        size_t bytes = (size_t)n * jaiListStoreWidth(head[0]);
        if ((size_t)(d->end - d->at) < bytes) return corrupt();
        if (bytes > 0) memcpy(l->items, d->at, bytes);
        d->at += bytes;
        l->count = (int)n;
        return true;
    }
    for (uint32_t i = 0; i < n; i++) {
        Value item;
        if (!decodeValue(d, &item, depth + 1)) return false;
        ((Value *)l->items)[i] = item;
        l->count = (int)i + 1;
    }
    return true;
}

static bool decodeView(Decoder *d, Value *out) {
    uint32_t i, n;
    uint8_t head[2];
    uint64_t offset;
    if (!take(d, &i, 4) || !take(d, head, 2) || !take(d, &offset, 8) || !take(d, &n, 4))
        return false;
    if (i >= d->msg->sharedCount || d->msg->shared[i]->kind != JAI_SHARED_BUFFER) return corrupt();
    if (head[0] != LIST_STORE_I64 && head[0] != LIST_STORE_F64 && head[0] != LIST_STORE_U8)
        return corrupt();
    JaiSharedBuffer *b = (JaiSharedBuffer *)d->msg->shared[i];
    if (offset > b->size || (uint64_t)n * jaiListStoreWidth(head[0]) > b->size - offset)
        return corrupt();
    ObjList *l = jaiListNewView(b, head[0], (size_t)offset, (int)n);
    l->elemKind = head[1];
    *out = OBJ_VAL(l);
    (void)slotFor(d, *out);
    return true;
}

static bool decodeInstance(Decoder *d, Value *out, int depth) {
    Obj *found;
    if (!resolveType(d, OBJ_CLASS, &found)) return false;
    ObjClass *klass = (ObjClass *)found;
    ObjInstance *inst = jaiInstanceNew(klass);
    *out = OBJ_VAL(inst);
    (void)slotFor(d, *out);
    uint16_t n;
    if (!take(d, &n, 2)) return false;
    for (uint16_t i = 0; i < n; i++) {
        const uint8_t *name;
        uint32_t nameLen;
        if (!takeText(d, &name, &nameLen)) return false;
        ObjString *key = jaiStringIntern((const char *)name, nameLen);
        keep(d, OBJ_VAL(key));
        Value fv;
        if (!decodeValue(d, &fv, depth + 1)) return false;
        int slot = jaiClassFieldSlot(klass, key);
        if (slot < 0 || slot >= inst->fieldCount)
            return jaiThrow(vm.cTypeError,
                            "cannot rebuild a received '%s': this isolate's class has no field '%s'",
                            klass->name->chars, key->chars);
        inst->fields[slot] = fv;
    }
    return true;
}

static bool decodeEnum(Decoder *d, Value *out, int depth) {
    Obj *found;
    if (!resolveType(d, OBJ_ENUM, &found)) return false;
    ObjEnum *en = (ObjEnum *)found;
    uint16_t tag;
    uint8_t count;
    if (!take(d, &tag, 2) || !take(d, &count, 1)) return false;
    if (tag >= en->variantCount)
        return jaiThrow(vm.cTypeError, "cannot rebuild a received '%s': no variant %u",
                        en->name->chars, (unsigned)tag);
    uint32_t slot = slotFor(d, NULL_VAL);
    if (count == 0) {
        EnumVariant *var = &en->variants[tag];
        if (var->unit == NULL) var->unit = jaiEnumValNew(en, tag, NULL, 0);
        *out = OBJ_VAL(var->unit);
        d->objs[slot] = *out;
        return true;
    }
    Value *items;
    if (!decodeItems(d, count, &items, depth)) return false;
    ObjEnumVal *ev = jaiEnumValNew(en, tag, items, count);
    free(items);
    *out = OBJ_VAL(ev);
    d->objs[slot] = *out;
    keep(d, *out);
    return true;
}

static bool decodeTable(Decoder *d, Value *out, bool pairs, int depth) {
    uint8_t kinds[2] = {0, 0};
    if (pairs && !take(d, kinds, 2)) return false;
    uint32_t n;
    if (!take(d, &n, 4)) return false;
    ObjDict *dict = NULL;
    ObjSet *set = NULL;
    if (pairs) {
        dict = jaiDictNew();
        *out = OBJ_VAL(dict);
    } else {
        set = jaiSetNew();
        *out = OBJ_VAL(set);
    }
    (void)slotFor(d, *out);
    for (uint32_t i = 0; i < n; i++) {
        Value k;
        if (!decodeValue(d, &k, depth + 1)) return false;
        keep(d, k);
        if (pairs) {
            Value v;
            if (!decodeValue(d, &v, depth + 1)) return false;
            keep(d, v);
            if (!jaiDictSet(dict, k, v) && vm.hasException) return false;
        } else {
            if (!jaiSetAdd(set, k) && vm.hasException) return false;
        }
    }
    if (dict != NULL) {
        dict->keyKind = kinds[0];
        dict->valKind = kinds[1];
    }
    return true;
}

static bool decodeValue(Decoder *d, Value *out, int depth) {
    if (depth > MSG_MAX_DEPTH + 8) return corrupt();
    uint8_t tag;
    if (!take(d, &tag, 1)) return false;
    switch (tag) {
    case TAG_NULL:  *out = NULL_VAL; return true;
    case TAG_TRUE:  *out = BOOL_VAL(true); return true;
    case TAG_FALSE: *out = BOOL_VAL(false); return true;
    case TAG_INT: {
        int64_t i;
        if (!take(d, &i, 8)) return false;
        *out = INT_VAL(i);
        return true;
    }
    case TAG_FLOAT: {
        double f;
        if (!take(d, &f, 8)) return false;
        *out = FLOAT_VAL(f);
        return true;
    }
    case TAG_STR: {
        const uint8_t *s;
        uint32_t n;
        if (!takeText(d, &s, &n)) return false;
        *out = OBJ_VAL(jaiStringNew((const char *)s, n));
        return true;
    }
    case TAG_BYTES: {
        const uint8_t *s;
        uint32_t n;
        if (!takeText(d, &s, &n)) return false;
        *out = OBJ_VAL(jaiBytesNew(s, n));
        return true;
    }
    case TAG_SHARED: {
        uint32_t i;
        if (!take(d, &i, 4)) return false;
        if (i >= d->msg->sharedCount) return corrupt();
        JaiShared *ref = d->msg->shared[i];
        jaiSharedRetain(ref);
        *out = OBJ_VAL(jaiSharedNew(ref));
        return true;
    }
    case TAG_REF: {
        uint32_t i;
        if (!take(d, &i, 4)) return false;
        if (i >= d->objCount) return corrupt();
        if (IS_NULL(d->objs[i]))
            return jaiThrow(vm.cValueError,
                            "cannot rebuild a received value: it holds a cycle through a tuple or enum");
        *out = d->objs[i];
        return true;
    }
    case TAG_LIST:
        return decodeList(d, out, depth);
    case TAG_VIEW:
        return decodeView(d, out);
    case TAG_TUPLE: {
        uint32_t n;
        if (!take(d, &n, 4)) return false;
        uint32_t slot = slotFor(d, NULL_VAL);
        Value *items;
        if (!decodeItems(d, n, &items, depth)) return false;
        ObjTuple *t = jaiTupleNew(items, (int)n);
        free(items);
        *out = OBJ_VAL(t);
        d->objs[slot] = *out;
        keep(d, *out);
        return true;
    }
    case TAG_DICT:
        return decodeTable(d, out, true, depth);
    case TAG_SET:
        return decodeTable(d, out, false, depth);
    case TAG_ENUM:
        return decodeEnum(d, out, depth);
    case TAG_INSTANCE:
        return decodeInstance(d, out, depth);
    default:
        return corrupt();
    }
}

bool jaiMsgDecode(const JaiMsg *msg, Value *out) {
    Decoder d;
    memset(&d, 0, sizeof d);
    d.msg = msg;
    d.at = msg->data;
    d.end = msg->data + msg->len;
    *out = NULL_VAL;
    bool ok = decodeValue(&d, out, 0);
    if (ok && d.at != d.end) ok = corrupt();
    if (d.rooted > 0) jaiGCPopRoots(d.rooted);
    free(d.objs);
    if (!ok) *out = NULL_VAL;
    return ok;
}

bool jaiSourcePathOf(ObjModule *module, char *out, size_t size) {
    if (module == NULL || module->path == NULL) return false;
    const char *p = module->path->chars;
    size_t n = module->path->length;
    if (n > 7 && memcmp(p, "<test ", 6) == 0 && p[n - 1] == '>') {
        p += 6;
        n -= 7;
    }
    if (n == 0 || n >= size || p[0] == '<') return false;
    char raw[JAI_MAX_PATH];
    if (n >= sizeof raw) return false;
    memcpy(raw, p, n);
    raw[n] = '\0';
    if (raw[0] == '/') {
        memcpy(out, raw, n + 1);
        return true;
    }
    return jaiPathAbsolute(out, size, raw);
}
