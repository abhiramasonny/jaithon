// Checks whether the initialised heap could be written out as an image, without writing anything.
#include <stdio.h>
#include <stdlib.h>

#include "vm/vm.h"
#include "vm/gc.h"
#include "vm/object/object.h"

void jaiSnapshotAudit(const char *when);
void jaiSnapshotWriteTrial(unsigned long long total);

void jaiSnapshotAudit(const char *when) {
    if (getenv("JAITHON_SNAPSHOT_AUDIT") == NULL) return;
    if (getenv("JAI_SNAP_TRACE")) setvbuf(stderr, NULL, _IONBF, 0);
    if (vm.gc == NULL) return;

    jaiGCCollect();

    unsigned long long byType[OBJ_TYPE_COUNT];
    for (int i = 0; i < OBJ_TYPE_COUNT; i++) byType[i] = 0;

    unsigned long long total = 0;
    unsigned long long openFiles = 0, closedFiles = 0;
    unsigned long long jitCode = 0, jitLoops = 0, osrForms = 0;
    unsigned long long constIndex = 0, openUpvalues = 0, namelessNatives = 0;

    for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
        total++;
        if (o->type < OBJ_TYPE_COUNT) byType[o->type]++;

        switch (o->type) {
        case OBJ_FILE: {
            ObjFile *f = (ObjFile *)o;
            if (f->handle != NULL) openFiles++; else closedFiles++;
            break;
        }
        case OBJ_FUNCTION: {
            ObjFunction *fn = (ObjFunction *)o;
            if (fn->jitCode != NULL || fn->jitFunc != NULL) jitCode++;
            if (fn->jitLoop != NULL) jitLoops++;
            if (fn->osrForms != NULL) osrForms++;
            if (fn->chunk.constIndex != NULL) constIndex++;
            break;
        }
        case OBJ_UPVALUE: {
            ObjUpvalue *uv = (ObjUpvalue *)o;
            if (uv->location != &uv->closed) openUpvalues++;
            break;
        }
        case OBJ_NATIVE: {
            ObjNative *n = (ObjNative *)o;
            if (n->name == NULL) namelessNatives++;
            break;
        }
        default:
            break;
        }
    }

    static const char *const kindName[OBJ_TYPE_COUNT] = {
        "string", "bytes", "list", "dict", "set", "tuple", "range",
        "function", "closure", "upvalue", "native", "bound",
        "class", "trait", "instance", "module", "enum", "enumval",
        "iter", "file", "enumctor", "strbuf",
    };

    fprintf(stderr, "[snapshot] audit at %s: %llu live objects\n", when, total);
    for (int i = 0; i < OBJ_TYPE_COUNT; i++) {
        if (byType[i] != 0)
            fprintf(stderr, "[snapshot]   %-10s %llu\n",
                    kindName[i] != NULL ? kindName[i] : "?", byType[i]);
    }
    fprintf(stderr,
            "[snapshot] blockers: open-file=%llu closed-file=%llu "
            "jit-code=%llu jit-loop=%llu osr-forms=%llu const-index=%llu "
            "open-upvalue=%llu nameless-native=%llu\n",
            openFiles, closedFiles, jitCode, jitLoops, osrForms, constIndex,
            openUpvalues, namelessNatives);
    unsigned long long soleBytes = 0, soleCount = 0, ownsArrays = 0;
    unsigned long long ownsByType[OBJ_TYPE_COUNT];
    for (int i = 0; i < OBJ_TYPE_COUNT; i++) ownsByType[i] = 0;
    unsigned long long sharedStrings = 0, ownStrings = 0;
    for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
        size_t sole = jaiObjSoleBlock(o);
        if (sole != 0) { soleCount++; soleBytes += sole; }
        else { ownsArrays++; if (o->type < OBJ_TYPE_COUNT) ownsByType[o->type]++; }
        if (o->type == OBJ_STRING) {
            if (((ObjString *)o)->owner != NULL) sharedStrings++;
            else ownStrings++;
        }
    }
    fprintf(stderr,
            "[snapshot] copy plan: %llu self-contained objects (%llu bytes), "
            "%llu own arrays or tables\n",
            soleCount, soleBytes, ownsArrays);
    for (int i = 0; i < OBJ_TYPE_COUNT; i++) {
        if (ownsByType[i] != 0)
            fprintf(stderr, "[snapshot]   owns-arrays %-10s %llu\n",
                    kindName[i] != NULL ? kindName[i] : "?", ownsByType[i]);
    }
    fprintf(stderr,
            "[snapshot] strings: %llu own their bytes, %llu point into a "
            "shared buffer\n", ownStrings, sharedStrings);

    {
        size_t cap = 1;
        while (cap < total * 4u) cap <<= 1;
        if (cap < 1024) cap = 1024;
        Obj **seen = (Obj **)calloc(cap, sizeof(Obj *));
        if (seen != NULL) {
            for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
                size_t h = ((uintptr_t)o >> 4) & (cap - 1);
                while (seen[h] != NULL) h = (h + 1) & (cap - 1);
                seen[h] = o;
            }
#define LIVE(p) ({                                                            \
        Obj *_q = (Obj *)(p);                                                 \
        bool _ok = true;                                                      \
        if (_q != NULL) {                                                     \
            size_t _h = ((uintptr_t)_q >> 4) & (cap - 1);                     \
            _ok = false;                                                      \
            while (seen[_h] != NULL) {                                        \
                if (seen[_h] == _q) { _ok = true; break; }                    \
                _h = (_h + 1) & (cap - 1);                                    \
            }                                                                 \
        }                                                                     \
        _ok; })
            unsigned long long checked = 0, missed = 0;
            unsigned long long missByType[OBJ_TYPE_COUNT];
            for (int i = 0; i < OBJ_TYPE_COUNT; i++) missByType[i] = 0;
#define CHECK(owner, p) do {                                                  \
        checked++;                                                            \
        if (!LIVE(p)) { missed++; missByType[(owner)->type]++; }              \
    } while (0)
            for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
                switch (o->type) {
                case OBJ_STRING:
                    CHECK(o, ((ObjString *)o)->owner);
                    break;
                case OBJ_FUNCTION: {
                    ObjFunction *f = (ObjFunction *)o;
                    CHECK(o, f->name);
                    CHECK(o, f->qualifiedName);
                    CHECK(o, f->module);
                    CHECK(o, f->jitBlockedOn);
                    break;
                }
                case OBJ_CLOSURE:
                    CHECK(o, ((ObjClosure *)o)->fn);
                    break;
                case OBJ_INSTANCE:
                    CHECK(o, ((ObjInstance *)o)->klass);
                    break;
                case OBJ_MODULE: {
                    ObjModule *m = (ObjModule *)o;
                    CHECK(o, m->name);
                    CHECK(o, m->path);
                    CHECK(o, m->body);
                    break;
                }
                case OBJ_CLASS: {
                    ObjClass *c = (ObjClass *)o;
                    CHECK(o, c->name);
                    CHECK(o, c->superclass);
                    break;
                }
                case OBJ_NATIVE:
                    CHECK(o, ((ObjNative *)o)->name);
                    break;
                default:
                    break;
                }
            }
#undef CHECK
#undef LIVE
            fprintf(stderr,
                    "[snapshot] field closure: %llu direct pointers checked, "
                    "%llu land outside the live set\n", checked, missed);
            for (int i = 0; i < OBJ_TYPE_COUNT; i++) {
                if (missByType[i] != 0)
                    fprintf(stderr, "[snapshot]   MISS in %s: %llu\n",
                            kindName[i] != NULL ? kindName[i] : "?",
                            missByType[i]);
            }
            free(seen);
        }
    }

    {
        unsigned long long hashed = 0, unhashed = 0, wrong = 0;
        for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
            if (o->type != OBJ_STRING) continue;
            ObjString *str = (ObjString *)o;
            if (str->hash == 0) { unhashed++; continue; }
            hashed++;
            if (str->hash != jaiHashBytes(str->chars, str->length)) wrong++;
        }
        fprintf(stderr,
                "[snapshot] string hashes: %llu cached, %llu never hashed, "
                "%llu DISAGREE with a recompute\n", hashed, unhashed, wrong);
    }

    {
        unsigned long long arrayBytes = 0;
        unsigned long long chunkCode = 0, chunkConsts = 0, chunkLines = 0;
        unsigned long long chunkCaches = 0, tableBytes = 0, listBytes = 0;
        unsigned long long upvalBytes = 0, unaccounted = 0;
#define TBL(t) (unsigned long long)((size_t)(t)->capacity * sizeof(JaiEntry) + \
                                    (size_t)(t)->capacity * sizeof(int32_t))
        for (Obj *o = vm.gc->objects; o != NULL; o = o->next) {
            if (jaiObjSoleBlock(o) != 0) continue;
            switch (o->type) {
            case OBJ_LIST: {
                ObjList *l = (ObjList *)o;
                size_t w = l->stg == LIST_STORE_BOXED ? sizeof(Value)
                         : l->stg == LIST_STORE_U8    ? 1u : 8u;
                listBytes += (unsigned long long)l->capacity * w;
                break;
            }
            case OBJ_DICT: tableBytes += TBL(&((ObjDict *)o)->table); break;
            case OBJ_SET:  tableBytes += TBL(&((ObjSet *)o)->table);  break;
            case OBJ_MODULE: {
                ObjModule *m = (ObjModule *)o;
                tableBytes += TBL(&m->globals) + TBL(&m->exports);
                break;
            }
            case OBJ_CLOSURE:
                upvalBytes += (unsigned long long)
                    ((ObjClosure *)o)->upvalueCount * sizeof(ObjUpvalue *);
                break;
            case OBJ_FUNCTION: {
                ObjFunction *f = (ObjFunction *)o;
                chunkCode   += (unsigned long long)f->chunk.capacity;
                chunkConsts += (unsigned long long)f->chunk.constants.capacity
                             * sizeof(Value);
                chunkLines  += (unsigned long long)f->chunk.lineStreamCap;
                chunkCaches += (unsigned long long)f->chunk.cacheCapacity
                             * sizeof(InlineCache);
                break;
            }
            default:
                unaccounted++;
                break;
            }
        }
#undef TBL
        arrayBytes = chunkCode + chunkConsts + chunkLines + chunkCaches
                   + tableBytes + listBytes + upvalBytes;
        fprintf(stderr,
                "[snapshot] image size: %llu bytes of headers + %llu of arrays "
                "= %llu total (%llu objects not yet sized)\n",
                soleBytes + (total - soleCount) * 64ull, arrayBytes,
                soleBytes + (total - soleCount) * 64ull + arrayBytes,
                unaccounted);
        fprintf(stderr,
                "[snapshot]   chunk code %llu, constants %llu, lines %llu, "
                "caches %llu\n", chunkCode, chunkConsts, chunkLines,
                chunkCaches);
        fprintf(stderr,
                "[snapshot]   tables %llu, list items %llu, upvalue arrays %llu\n",
                tableBytes, listBytes, upvalBytes);
    }

    if (getenv("JAITHON_SNAPSHOT_WRITE") != NULL) {
        jaiSnapshotWriteTrial(total);
    }

    fprintf(stderr, "[snapshot] verdict: %s\n",
            (openFiles == 0 && jitCode == 0 && jitLoops == 0 &&
             osrForms == 0 && constIndex == 0 && openUpvalues == 0 &&
             namelessNatives == 0)
                ? "writable -- no unserialisable pointer is reachable"
                : "NOT writable as-is; the counts above say what must be "
                  "reset or refused");
}
