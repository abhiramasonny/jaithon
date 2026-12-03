// value_render.c houses rendering of Values.
#include <math.h>
#include <stdlib.h>

#include "vm/value.h"
#include "vm/object/object.h"
#include "vm/gc.h"
#include "vm/table.h"
#include "vm/table_inline.h"
#include "vm/vm.h"
#include "vm/value_internal.h"

#define JAI_RENDER_MAX_DEPTH 64

JAI_INLINE void sinkWrite(ValSink *s, const char *data, size_t n) {
    if (n == 0) return;
    if (s->buf != NULL) {
        JaiBuf *b = s->buf;
        if (JAI_UNLIKELY(b->capacity - b->count < n)) jaiBufReserve(b, n);
        memcpy(b->data + b->count, data, n);
        b->count += n;
    } else {
        size_t wrote = fwrite(data, 1, n, s->file);
        (void)wrote;
    }
}

JAI_INLINE void sinkStr(ValSink *s, const char *str) {
    sinkWrite(s, str, strlen(str));
}

JAI_INLINE void sinkReserve(ValSink *s, size_t n) {
    if (s->buf != NULL && s->buf->capacity - s->buf->count < n)
        jaiBufReserve(s->buf, n);
}

static int writeInt64(char *out, int64_t value) {
    return writeInt64Inline(out, value);
}

JAI_INLINE void sinkInt(ValSink *s, int64_t value) {
    char digits[JAI_INT_DIGITS];
    sinkWrite(s, digits, (size_t)writeInt64(digits, value));
}

size_t formatDouble(char *out, size_t outSize, double d) {
    if (isnan(d)) {
        memcpy(out, "nan", 4);
        return 3;
    }
    if (isinf(d)) {
        if (d < 0) { memcpy(out, "-inf", 5); return 4; }
        memcpy(out, "inf", 4);
        return 3;
    }

    int64_t whole;
    if (d > -10000000000000000.0 && d < 10000000000000000.0 &&
        doubleIsExactInt(d, &whole)) {
        if (whole == 0 && signbit(d)) {
            memcpy(out, "-0.0", 5);
            return 4;
        }
        size_t len = (size_t)writeInt64(out, whole);
        memcpy(out + len, ".0", 3);
        return len + 2;
    }

    char sci[JAI_FLOAT_CHARS];
    int digits = 0, last = 0;
    for (int p = 1; p <= 3; p++) {
        snprintf(sci, sizeof sci, "%.*e", p - 1, d);
        last = p;
        if (strtod(sci, NULL) == d) { digits = p; break; }
    }
    if (digits == 0) {
        int low = 4, high = 17;
        while (low < high) {
            int p = low + (high - low) / 2;
            snprintf(sci, sizeof sci, "%.*e", p - 1, d);
            last = p;
            if (strtod(sci, NULL) == d) high = p;
            else low = p + 1;
        }
        digits = low;
        if (last != digits)
            snprintf(sci, sizeof sci, "%.*e", digits - 1, d);
    }

    const char *e = strchr(sci, 'e');
    int exp = 0;
    if (e != NULL) {
        const char *p = e + 1;
        bool negative = *p == '-';
        if (*p == '-' || *p == '+') p++;
        while (*p >= '0' && *p <= '9') exp = exp * 10 + (*p++ - '0');
        if (negative) exp = -exp;
    }

    if (exp < -4 || exp >= 16) {
        size_t len = strlen(sci);
        memcpy(out, sci, len + 1);
        return len;
    }
    int decimals = digits - 1 - exp;
    if (decimals < 0) decimals = 0;
    int wrote = snprintf(out, outSize, "%.*f", decimals, d);
    if (wrote < 0) { out[0] = '\0'; return 0; }
    size_t len = (size_t)wrote;
    if (strchr(out, '.') == NULL) {
        if (len + 3 <= outSize) {
            memcpy(out + len, ".0", 3);
            len += 2;
        }
    }
    return len;
}

static const char hexUpper[] = "0123456789ABCDEF";

JAI_INLINE void sinkByteEscape(ValSink *s, unsigned byte) {
    char escaped[4] = {'\\', 'x', hexUpper[(byte >> 4) & 15],
                      hexUpper[byte & 15]};
    sinkWrite(s, escaped, sizeof escaped);
}

JAI_INLINE void sinkControlEscape(ValSink *s, unsigned cp) {
    char escaped[6] = {'\\', 'u', '{', 0, 0, '}'};
    if (cp < 16) {
        escaped[3] = hexUpper[cp];
        escaped[4] = '}';
        sinkWrite(s, escaped, 5);
    } else {
        escaped[3] = hexUpper[(cp >> 4) & 15];
        escaped[4] = hexUpper[cp & 15];
        sinkWrite(s, escaped, sizeof escaped);
    }
}

static void emitQuotedString(ValSink *s, const char *chars, size_t length) {
    const char *p = chars;
    const char *run = chars;
    const char *end = chars + length;

    sinkWrite(s, "\"", 1);
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        const char *escaped = NULL;
        switch (c) {
            case '\\': escaped = "\\\\"; break;
            case '"':  escaped = "\\\""; break;
            case '\n': escaped = "\\n";  break;
            case '\t': escaped = "\\t";  break;
            case '\r': escaped = "\\r";  break;
            default: break;
        }
        if (escaped != NULL) {
            sinkWrite(s, run, (size_t)(p - run));
            sinkWrite(s, escaped, 2);
            run = ++p;
            continue;
        }
        if (c < 0x80) {
            if (c < 0x20 || c == 0x7f) {
                sinkWrite(s, run, (size_t)(p - run));
                sinkControlEscape(s, (unsigned)c);
                run = ++p;
            } else {
                p++;
            }
            continue;
        }

        int len = 1;
        int32_t cp = jaiUtf8Decode(p, end, &len);
        if (len <= 0) len = 1;
        if (cp < 0 || (cp >= 0x80 && cp <= 0x9f)) {
            sinkWrite(s, run, (size_t)(p - run));
            if (cp < 0) sinkByteEscape(s, (unsigned)c);
            else sinkControlEscape(s, (unsigned)cp);
            p += len;
            run = p;
        } else {
            p += len;
        }
    }
    sinkWrite(s, run, (size_t)(end - run));
    sinkWrite(s, "\"", 1);
}

static void emitBytesLiteral(ValSink *s, const uint8_t *data, size_t length) {
    const uint8_t *p = data;
    const uint8_t *run = data;
    const uint8_t *end = data + length;

    sinkWrite(s, "b\"", 2);
    while (p < end) {
        uint8_t c = *p;
        const char *escaped = NULL;
        switch (c) {
            case '\\': escaped = "\\\\"; break;
            case '"':  escaped = "\\\""; break;
            case '\n': escaped = "\\n";  break;
            case '\t': escaped = "\\t";  break;
            case '\r': escaped = "\\r";  break;
            default: break;
        }
        if (escaped != NULL) {
            sinkWrite(s, (const char *)run, (size_t)(p - run));
            sinkWrite(s, escaped, 2);
            run = ++p;
        } else if (c >= 0x20 && c < 0x7f) {
            p++;
        } else {
            sinkWrite(s, (const char *)run, (size_t)(p - run));
            sinkByteEscape(s, (unsigned)c);
            run = ++p;
        }
    }
    sinkWrite(s, (const char *)run, (size_t)(end - run));
    sinkWrite(s, "\"", 1);
}

static _Thread_local const Obj *renderStack[JAI_RENDER_MAX_DEPTH];

JAI_INLINE bool renderInProgress(const Obj *o) {
    for (int i = renderDepth - 1; i >= 0; i--) {
        if (renderStack[i] == o) return true;
    }
    return false;
}

JAI_INLINE bool renderEnter(ValSink *s, const Obj *o, const char *elision) {
    if (renderInProgress(o) || renderDepth >= JAI_RENDER_MAX_DEPTH) {
        sinkStr(s, elision);
        return false;
    }
    renderStack[renderDepth++] = o;
    return true;
}

JAI_INLINE void renderLeave(void) {
    if (renderDepth > 0) renderDepth--;
}

static void renderFnLike(ValSink *s, Value v) {
    switch (OBJ_TYPE(v)) {
        case OBJ_FUNCTION: {
            ObjFunction *fn = AS_FUNCTION(v);
            sinkStr(s, "<fn ");
            sinkStr(s, fn->name != NULL ? fn->name->chars : "anonymous");
            sinkWrite(s, ">", 1);
            return;
        }
        case OBJ_CLOSURE: {
            ObjFunction *fn = AS_CLOSURE(v)->fn;
            const char *name = (fn != NULL && fn->name != NULL) ? fn->name->chars
                                                                : "anonymous";
            sinkStr(s, "<fn ");
            sinkStr(s, name);
            sinkWrite(s, ">", 1);
            return;
        }
        case OBJ_NATIVE: {
            ObjNative *n = AS_NATIVE(v);
            sinkStr(s, "<native fn ");
            sinkStr(s, n->name != NULL ? n->name->chars : "anonymous");
            sinkWrite(s, ">", 1);
            return;
        }
        case OBJ_BOUND: {
            ObjBound *b = AS_BOUND(v);
            const char *method = "anonymous";
            if (IS_CLOSURE(b->method)) {
                ObjFunction *fn = AS_CLOSURE(b->method)->fn;
                if (fn != NULL && fn->name != NULL) method = fn->name->chars;
            } else if (IS_NATIVE(b->method) && AS_NATIVE(b->method)->name != NULL) {
                method = AS_NATIVE(b->method)->name->chars;
            }
            sinkStr(s, "<bound method ");
            sinkStr(s, jaiTypeNameStatic(b->receiver));
            sinkWrite(s, ".", 1);
            sinkStr(s, method);
            sinkWrite(s, ">", 1);
            return;
        }
        default:
            sinkStr(s, "<fn>");
            return;
    }
}

static bool renderInstance(ValSink *s, ObjInstance *inst, bool repr, bool allowUser) {
    ObjClass *k = inst->klass;
    ObjString *dunder = NULL;

    if (allowUser && k != NULL) {
        if (repr) {
            if (!IS_NULL(k->dunderRepr)) dunder = vm.strRepr;
        } else if (!IS_NULL(k->dunderStr)) {
            dunder = vm.strStr;
        } else if (!IS_NULL(k->dunderRepr)) {
            dunder = vm.strRepr;
        }
    }
    if (dunder == NULL) {
        sinkWrite(s, "<", 1);
        sinkStr(s, classNameOf(k));
        sinkStr(s, " instance>");
        return true;
    }

    Value out;
    if (!jaiInvokeMethod(OBJ_VAL(inst), dunder, 0, NULL, &out)) {
        if (vm.hasException) return false;
        sinkWrite(s, "<", 1);
        sinkStr(s, classNameOf(k));
        sinkStr(s, " instance>");
        return true;
    }
    if (!IS_STRING(out)) {
        jaiThrow(vm.cTypeError, "%s must return str, not %s", dunder->chars,
                 jaiTypeNameStatic(out));
        return false;
    }

    ObjString *str = AS_STRING(out);
    bool rooted = tempRoot(out);
    sinkWrite(s, str->chars, str->length);
    tempUnroot(rooted);
    return true;
}

static bool renderList(ValSink *s, ObjList *l, bool allowUser) {
    if (!renderEnter(s, (const Obj *)l, "[...]")) return true;
    if (l->count > 0 && (size_t)l->count <= SIZE_MAX / 3)
        sinkReserve(s, (size_t)l->count * 3);
    sinkWrite(s, "[", 1);
    bool ok = true;

    for (int i = 0; i < l->count; i++) {
        if (i > 0) sinkWrite(s, ", ", 2);
        Value item = jaiListGet(l, i);
        bool rooted = tempRoot(item);
        ok = renderValue(s, item, true, allowUser);
        tempUnroot(rooted);
        if (!ok) break;
    }
    if (ok) sinkWrite(s, "]", 1);
    renderLeave();
    return ok;
}

static bool renderTuple(ValSink *s, ObjTuple *t, bool allowUser) {
    if (!renderEnter(s, (const Obj *)t, "(...)")) return true;
    if (t->count > 0 && (size_t)t->count <= SIZE_MAX / 3)
        sinkReserve(s, (size_t)t->count * 3);
    sinkWrite(s, "(", 1);
    bool ok = true;
    for (uint32_t i = 0; i < t->count; i++) {
        if (i > 0) sinkWrite(s, ", ", 2);
        ok = renderValue(s, t->items[i], true, allowUser);
        if (!ok) break;
    }

    if (ok && t->count == 1) sinkWrite(s, ",", 1);
    if (ok) sinkWrite(s, ")", 1);
    renderLeave();
    return ok;
}

static bool renderDict(ValSink *s, ObjDict *d, bool allowUser) {
    if (!renderEnter(s, (const Obj *)d, "{...}")) return true;
    if (d->table.count > 0 && (size_t)d->table.count <= SIZE_MAX / 6)
        sinkReserve(s, (size_t)d->table.count * 6);
    sinkWrite(s, "{", 1);
    bool ok = true;
    int i = 0, n = 0;
    Value k, val;
    while (jaiTableNext(&d->table, &i, &k, &val)) {
        if (n++ > 0) sinkWrite(s, ", ", 2);
        bool rk = tempRoot(k), rv = tempRoot(val);
        ok = renderValue(s, k, true, allowUser);
        if (ok) {
            sinkWrite(s, ": ", 2);
            ok = renderValue(s, val, true, allowUser);
        }
        tempUnroot(rv);
        tempUnroot(rk);
        if (!ok) break;
    }
    if (ok) sinkWrite(s, "}", 1);
    renderLeave();
    return ok;
}

static bool renderSet(ValSink *s, ObjSet *set, bool allowUser) {
    if (set->table.count == 0) { sinkStr(s, "set()"); return true; }
    if (!renderEnter(s, (const Obj *)set, "{...}")) return true;
    if ((size_t)set->table.count <= SIZE_MAX / 3)
        sinkReserve(s, (size_t)set->table.count * 3);
    sinkWrite(s, "{", 1);
    bool ok = true;
    int i = 0, n = 0;
    Value k, val;
    while (jaiTableNext(&set->table, &i, &k, &val)) {
        if (n++ > 0) sinkWrite(s, ", ", 2);
        bool rooted = tempRoot(k);
        ok = renderValue(s, k, true, allowUser);
        tempUnroot(rooted);
        if (!ok) break;
    }
    if (ok) sinkWrite(s, "}", 1);
    renderLeave();
    return ok;
}

static bool renderEnumVal(ValSink *s, ObjEnumVal *e, bool allowUser) {
    const char *typeName = (e->type != NULL && e->type->name != NULL)
                               ? e->type->name->chars : "enum";
    const char *variant = "?";
    if (e->type != NULL && e->tag < e->type->variantCount &&
        e->type->variants != NULL && e->type->variants[e->tag].name != NULL) {
        variant = e->type->variants[e->tag].name->chars;
    }
    sinkStr(s, typeName);
    sinkWrite(s, ".", 1);
    sinkStr(s, variant);
    if (e->count == 0) return true;

    if (!renderEnter(s, (const Obj *)e, "(...)")) return true;
    if ((size_t)e->count <= SIZE_MAX / 3)
        sinkReserve(s, (size_t)e->count * 3);
    sinkWrite(s, "(", 1);
    bool ok = true;
    for (int i = 0; i < (int)e->count; i++) {
        if (i > 0) sinkWrite(s, ", ", 2);
        ok = renderValue(s, e->payload[i], true, allowUser);
        if (!ok) break;
    }
    if (ok) sinkWrite(s, ")", 1);
    renderLeave();
    return ok;
}

static void renderRange(ValSink *s, ObjRange *r) {
    sinkInt(s, r->start);
    sinkWrite(s, r->inclusive ? "..=" : "..", r->inclusive ? 3 : 2);
    sinkInt(s, r->stop);
    if (r->step != 1) {
        sinkWrite(s, ":", 1);
        sinkInt(s, r->step);
    }
}

bool renderValue(ValSink *s, Value v, bool repr, bool allowUser) {
    switch (jaiValueType(v)) {
        case VAL_NULL: sinkStr(s, "null"); return true;
        case VAL_BOOL: sinkStr(s, AS_BOOL(v) ? "true" : "false"); return true;
        case VAL_INT:  sinkInt(s, AS_INT(v)); return true;
        case VAL_FLOAT: {
            char buf[JAI_FLOAT_CHARS];
            size_t len = formatDouble(buf, sizeof buf, AS_FLOAT(v));
            sinkWrite(s, buf, len);
            return true;
        }
        case VAL_OBJ: break;
    }

    switch (OBJ_TYPE(v)) {
        case OBJ_STRBUF: break;
        case OBJ_STRING: {
            ObjString *str = AS_STRING(v);
            if (repr) emitQuotedString(s, str->chars, str->length);
            else sinkWrite(s, str->chars, str->length);
            return true;
        }
        case OBJ_BYTES:
            emitBytesLiteral(s, AS_BYTES(v)->data, AS_BYTES(v)->length);
            return true;
        case OBJ_LIST:     return renderList(s, AS_LIST(v), allowUser);
        case OBJ_TUPLE:    return renderTuple(s, AS_TUPLE(v), allowUser);
        case OBJ_DICT:     return renderDict(s, AS_DICT(v), allowUser);
        case OBJ_SET:      return renderSet(s, AS_SET(v), allowUser);
        case OBJ_RANGE:    renderRange(s, AS_RANGE(v)); return true;
        case OBJ_ENUM_VAL: return renderEnumVal(s, AS_ENUM_VAL(v), allowUser);
        case OBJ_INSTANCE: return renderInstance(s, AS_INSTANCE(v), repr, allowUser);
        case OBJ_FUNCTION:
        case OBJ_CLOSURE:
        case OBJ_NATIVE:
        case OBJ_BOUND:
            renderFnLike(s, v);
            return true;
        case OBJ_CLASS:
            sinkStr(s, "<class ");
            sinkStr(s, classNameOf(AS_CLASS(v)));
            sinkWrite(s, ">", 1);
            return true;
        case OBJ_TRAIT: {
            ObjTrait *t = AS_TRAIT(v);
            sinkStr(s, "<trait ");
            sinkStr(s, t->name != NULL ? t->name->chars : "?");
            sinkWrite(s, ">", 1);
            return true;
        }
        case OBJ_MODULE: {
            ObjModule *m = AS_MODULE(v);
            sinkStr(s, "<module ");
            sinkStr(s, m->name != NULL ? m->name->chars : "?");
            sinkWrite(s, ">", 1);
            return true;
        }
        case OBJ_ENUM: {
            ObjEnum *e = AS_ENUM(v);
            sinkStr(s, "<enum ");
            sinkStr(s, e->name != NULL ? e->name->chars : "?");
            sinkWrite(s, ">", 1);
            return true;
        }
        case OBJ_FILE: {
            ObjFile *f = AS_FILE(v);
            const char *path = f->path != NULL ? f->path->chars : "?";
            sinkWrite(s, "<", 1);
            if (f->closed) sinkStr(s, "closed ");
            sinkStr(s, "file '");
            sinkStr(s, path);
            sinkStr(s, "'>");
            return true;
        }
        case OBJ_SHARED: {
            char text[64];
            snprintf(text, sizeof text, "<%s %p>",
                     jaiSharedKindName(AS_SHARED(v)->ref->kind),
                     (void *)AS_SHARED(v)->ref);
            sinkStr(s, text);
            return true;
        }
        case OBJ_ENUM_CTOR: {
            ObjEnumCtor *c = AS_ENUM_CTOR(v);
            const char *en = (c->type != NULL && c->type->name != NULL)
                                 ? c->type->name->chars : "?";
            const char *vn = (c->type != NULL && c->tag < c->type->variantCount &&
                              c->type->variants[c->tag].name != NULL)
                                 ? c->type->variants[c->tag].name->chars : "?";
            sinkStr(s, "<enum constructor ");
            sinkStr(s, en);
            sinkWrite(s, ".", 1);
            sinkStr(s, vn);
            sinkWrite(s, ">", 1);
            return true;
        }
        case OBJ_ITER:    sinkStr(s, "<iterator>"); return true;
        case OBJ_UPVALUE: sinkStr(s, "<upvalue>");  return true;
        case OBJ_TYPE_COUNT: break;
    }
    sinkStr(s, "<object>");
    return true;
}

static ObjString *renderToString(Value v, bool repr) {
    switch (jaiValueType(v)) {
    case VAL_INT: {
        char digits[JAI_INT_DIGITS];
        return jaiStringNew(digits, (size_t)writeInt64(digits, AS_INT(v)));
    }
    case VAL_FLOAT: {
        char digits[JAI_FLOAT_CHARS];
        size_t len = formatDouble(digits, sizeof digits, AS_FLOAT(v));
        return jaiStringNew(digits, len);
    }
    case VAL_BOOL:
        return AS_BOOL(v) ? jaiStringNew("true", 4) : jaiStringNew("false", 5);
    case VAL_NULL:
        return jaiStringNew("null", 4);
    case VAL_OBJ:
        break;
    }

    JaiBuf buf;
    jaiBufInit(&buf);
    ValSink sink = {&buf, NULL};

    bool rooted = tempRoot(v);
    bool ok = renderValue(&sink, v, repr, true);
    tempUnroot(rooted);

    if (!ok) {
        jaiBufFree(&buf);
        return NULL;
    }
    ObjString *out = jaiStringNew(buf.data != NULL ? (const char *)buf.data : "",
                                  buf.count);
    jaiBufFree(&buf);
    return out;
}

ObjString *jaiValueToStr(Value v) {
    if (IS_STRING(v)) return AS_STRING(v);
    return renderToString(v, false);
}

ObjString *jaiValueToRepr(Value v) {
    return renderToString(v, true);
}

void jaiPrintValue(FILE *out, Value v, bool repr) {
    if (out == NULL) return;
    ValSink sink = {NULL, out};
    (void)renderValue(&sink, v, repr, false);
}
