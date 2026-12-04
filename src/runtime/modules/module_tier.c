// The `@compile` module hook: swaps in the typed tier's rewritten source before a module compiles and binds its
// compiled entries after the module body runs. Results are cached beside the bytecode (`__jaicache__/<name>.tier`).
#include <dirent.h>
#include <stdlib.h>
#include <unistd.h>

#include "runtime/runtime.h"
#include "runtime/modules/frontend.h"
#include "runtime/modules/module_internal.h"
#include "vm/bytecode/serialize.h"
#include "vm/gc.h"
#include "vm/tier/tier.h"

#define TIER_CACHE_VERSION 6u
#define TIER_MAX_PENDING 64

typedef struct {
    char   *name;
    char   *sig;
    char   *rets;
    char   *written;
    int64_t offset;
    int64_t handle;
    int64_t slow;
} PendingEntry;

typedef struct {
    ObjModule    *module;
    int           handle;
    int           count;
    PendingEntry *entries;
} Pending;

static _Thread_local Pending sPending[TIER_MAX_PENDING];
static _Thread_local int sPendingCount;
static _Thread_local bool sPreparing;

static bool tierDisabled(void) {
    const char *s = getenv("JAITHON_TIER");
    return s != NULL && strcmp(s, "0") == 0;
}

static bool tierReport(void) {
    const char *s = getenv("JAITHON_TIER_REPORT");
    return s != NULL && s[0] != '\0' && strcmp(s, "0") != 0;
}

static bool markAt(const char *text, size_t length, size_t i, const char *mark, size_t n) {
    return i + n <= length && memcmp(text + i, mark, n) == 0 &&
           (i + n == length || text[i + n] == '\n' || text[i + n] == ' ' || text[i + n] == '\r');
}

// A line starting with `@compile` or `@ieee`: the module has compiled code or IEEE float semantics.
static bool wantsTier(const char *text, size_t length) {
    const char *at = text;
    const char *end = text + length;
    while ((at = memchr(at, '@', (size_t)(end - at))) != NULL) {
        size_t i = (size_t)(at - text);
        if ((i == 0 || text[i - 1] == '\n') &&
            (markAt(text, length, i, "@compile", 8) || markAt(text, length, i, "@ieee", 5)))
            return true;
        at++;
    }
    return false;
}

static char *readAll(const char *path, size_t *outLen) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    for (;;) {
        if (len == cap) {
            cap *= 2;
            buf = realloc(buf, cap);
        }
        size_t got = fread(buf + len, 1, cap - len, f);
        if (got == 0) break;
        len += got;
    }
    fclose(f);
    *outLen = len;
    return buf;
}

static uint64_t mix(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static uint64_t tierFingerprint(void) {
    static uint64_t cached;
    if (cached != 0) return cached;
    uint64_t h = mix(1469598103934665603ull, "tier", 4);
    char path[JAI_MAX_PATH];
    if (jaiResolveModulePath("jaithon.tier.mod", NULL, path, sizeof path)) {
        char dir[JAI_MAX_PATH];
        jaiPathDirname(dir, sizeof dir, path);
        DIR *d = opendir(dir);
        if (d != NULL) {
            char *names[64];
            int count = 0;
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL && count < 64) {
                size_t len = strlen(ent->d_name);
                if (len > 4 && strcmp(ent->d_name + len - 4, ".jai") == 0)
                    names[count++] = strdup(ent->d_name);
            }
            closedir(d);
            for (int i = 1; i < count; i++) {
                for (int j = i; j > 0 && strcmp(names[j - 1], names[j]) > 0; j--) {
                    char *t = names[j];
                    names[j] = names[j - 1];
                    names[j - 1] = t;
                }
            }
            for (int i = 0; i < count; i++) {
                char file[JAI_MAX_PATH];
                jaiPathJoin(file, sizeof file, dir, names[i]);
                size_t length = 0;
                char *text = readAll(file, &length);
                if (text != NULL) {
                    h = mix(h, names[i], strlen(names[i]));
                    h = mix(h, text, length);
                    free(text);
                }
                free(names[i]);
            }
        }
    }
    h = mix(h, jaiTierHasSme() ? "sme" : "neon", 4);
    const char *inl = getenv("JAITHON_TIER_INLINE");
    if (inl != NULL) {
        h = mix(h, "inline=", 7);
        h = mix(h, inl, strlen(inl));
    }
    cached = h == 0 ? 1 : h;
    return cached;
}

static void tierCachePath(const char *path, char *out, size_t size) {
    jaiCachePathFor(path, out, size);
    size_t len = strlen(out);
    if (len > 5 && strcmp(out + len - 5, ".jaic") == 0) {
        memcpy(out + len - 5, ".tier", 6);
    } else {
        out[0] = '\0';
    }
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} Buf;

static void put(Buf *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 4096;
        while (cap < b->len + n) cap *= 2;
        b->data = realloc(b->data, cap);
        b->cap = cap;
    }
    memcpy(b->data + b->len, p, n);
    b->len += n;
}

static void put32(Buf *b, uint32_t v) { put(b, &v, 4); }
static void put64(Buf *b, uint64_t v) { put(b, &v, 8); }

static void putStr(Buf *b, const char *s, size_t n) {
    put32(b, (uint32_t)n);
    put(b, s, n);
}

typedef struct {
    const uint8_t *p;
    size_t         left;
    bool           ok;
} Reader;

static bool take(Reader *r, void *out, size_t n) {
    if (!r->ok || r->left < n) return r->ok = false;
    memcpy(out, r->p, n);
    r->p += n;
    r->left -= n;
    return true;
}

static uint32_t get32(Reader *r) {
    uint32_t v = 0;
    take(r, &v, 4);
    return v;
}

static uint64_t get64(Reader *r) {
    uint64_t v = 0;
    take(r, &v, 8);
    return v;
}

static char *getStr(Reader *r, size_t *outLen) {
    uint32_t n = get32(r);
    if (!r->ok || r->left < n) {
        r->ok = false;
        return NULL;
    }
    char *s = malloc((size_t)n + 1);
    memcpy(s, r->p, n);
    s[n] = '\0';
    r->p += n;
    r->left -= n;
    if (outLen != NULL) *outLen = n;
    return s;
}

static void freePending(Pending *p) {
    for (int i = 0; i < p->count; i++) {
        free(p->entries[i].name);
        free(p->entries[i].sig);
        free(p->entries[i].rets);
        free(p->entries[i].written);
    }
    free(p->entries);
    memset(p, 0, sizeof *p);
}

// Parses a cache image; on success returns the rewritten text and fills `pending`.
static char *readImage(const uint8_t *data, size_t size, uint64_t srcHash, Pending *pending,
                       size_t *outLen) {
    Reader r = {data, size, true};
    char magic[4];
    take(&r, magic, 4);
    if (!r.ok || memcmp(magic, "JTIR", 4) != 0) return NULL;
    if (get32(&r) != TIER_CACHE_VERSION) return NULL;
    if (get64(&r) != srcHash) return NULL;
    if (get64(&r) != tierFingerprint()) return NULL;
    uint32_t ndeps = get32(&r);
    if (!r.ok || ndeps > 4096) return NULL;
    for (uint32_t i = 0; i < ndeps; i++) {
        char *dep = getStr(&r, NULL);
        uint64_t want = get64(&r);
        if (!r.ok) {
            free(dep);
            return NULL;
        }
        size_t depLen = 0;
        char *depText = readAll(dep, &depLen);
        free(dep);
        if (depText == NULL) return NULL;
        uint64_t have = jaiSourceHash(depText, depLen);
        free(depText);
        if (have != want) return NULL;
    }
    size_t textLen = 0;
    char *text = getStr(&r, &textLen);
    uint32_t nwords = get32(&r);
    if (!r.ok || nwords > (1u << 24) || r.left < (size_t)nwords * 4) {
        free(text);
        return NULL;
    }
    const uint8_t *words = r.p;
    r.p += (size_t)nwords * 4;
    r.left -= (size_t)nwords * 4;
    uint32_t npairs = get32(&r);
    if (!r.ok || npairs > (1u << 20) || r.left < (size_t)npairs * 16) {
        free(text);
        return NULL;
    }
    int64_t *relocs = malloc((npairs ? npairs : 1) * 2 * sizeof *relocs);
    for (uint32_t k = 0; k < npairs * 2; k++) relocs[k] = (int64_t)get64(&r);
    uint32_t count = get32(&r);
    if (!r.ok || count > 4096) {
        free(text);
        free(relocs);
        return NULL;
    }
    pending->count = (int)count;
    pending->entries = calloc(count ? count : 1, sizeof(PendingEntry));
    for (uint32_t i = 0; i < count; i++) {
        PendingEntry *e = &pending->entries[i];
        e->offset = (int64_t)get64(&r);
        e->handle = (int64_t)get64(&r);
        e->slow = (int64_t)get64(&r);
        e->name = getStr(&r, NULL);
        e->sig = getStr(&r, NULL);
        e->rets = getStr(&r, NULL);
        e->written = getStr(&r, NULL);
    }
    if (!r.ok) {
        free(text);
        free(relocs);
        freePending(pending);
        return NULL;
    }
    pending->handle = -1;
    if (nwords > 0) {
        uint32_t *copy = malloc((size_t)nwords * 4);
        memcpy(copy, words, (size_t)nwords * 4);
        bool loaded = jaiTierInstallWords(copy, nwords, relocs, npairs, &pending->handle);
        free(copy);
        if (!loaded) {
            free(text);
            free(relocs);
            freePending(pending);
            return NULL;
        }
    }
    free(relocs);
    *outLen = textLen;
    return text;
}

static bool listOfStrings(Value v, int count) {
    if (!IS_LIST(v) || AS_LIST(v)->count != count) return false;
    for (int i = 0; i < count; i++) {
        if (!IS_STRING(jaiListGet(AS_LIST(v), i))) return false;
    }
    return true;
}

static const char *strAt(Value list, int i) { return AS_STRING(jaiListGet(AS_LIST(list), i))->chars; }

// Runs `jaithon.tier.prepare(path, text)` and serialises what it returns as a cache image.
static bool runPrepare(const char *path, const char *text, size_t length, uint64_t srcHash, Buf *out,
                       bool *outLive) {
    ObjModule *tier = jaiImportModule("jaithon.tier", NULL);
    if (tier == NULL) return false;
    jaiPushRoot(OBJ_VAL(tier));
    Value entry;
    bool found = jaiModuleGet(tier, jaiStringInternC("prepare"), &entry);
    jaiPopRoot();
    if (!found) return false;
    Value args[2];
    args[0] = OBJ_VAL(jaiStringNew(path, strlen(path)));
    jaiPushRoot(args[0]);
    args[1] = OBJ_VAL(jaiStringNew(text, length));
    jaiPushRoot(args[1]);
    Value result = NULL_VAL;
    bool ok = jaiCallValue(entry, 2, args, &result);
    jaiPopRoots(2);
    if (!ok) return false;
    jaiPushRoot(result);
    Value vtext, words, names, offsets, sigs, rets, written, report, handles, slow, relocs, deps;
    bool shaped = jaiFrontEndField(result, "text", &vtext) && IS_STRING(vtext) &&
                  jaiFrontEndField(result, "words", &words) && IS_LIST(words) &&
                  jaiFrontEndField(result, "names", &names) && IS_LIST(names) &&
                  jaiFrontEndField(result, "offsets", &offsets) && IS_LIST(offsets) &&
                  jaiFrontEndField(result, "sigs", &sigs) && jaiFrontEndField(result, "rets", &rets) &&
                  jaiFrontEndField(result, "written", &written) &&
                  jaiFrontEndField(result, "report", &report) &&
                  jaiFrontEndField(result, "handles", &handles) && IS_LIST(handles) &&
                  jaiFrontEndField(result, "slow", &slow) && IS_LIST(slow) &&
                  jaiFrontEndField(result, "relocs", &relocs) && IS_LIST(relocs) &&
                  jaiFrontEndField(result, "deps", &deps) && IS_LIST(deps);
    if (!shaped) {
        jaiPopRoot();
        return false;
    }
    int n = AS_LIST(names)->count;
    if (!listOfStrings(names, n) || !listOfStrings(sigs, n) || !listOfStrings(rets, n) ||
        !listOfStrings(written, n) || AS_LIST(offsets)->count != n || AS_LIST(slow)->count != n ||
        (AS_LIST(handles)->count != 0 && AS_LIST(handles)->count != n)) {
        jaiPopRoot();
        return false;
    }
    if (tierReport() && IS_LIST(report)) {
        for (int i = 0; i < AS_LIST(report)->count; i++) {
            Value line = jaiListGet(AS_LIST(report), i);
            if (IS_STRING(line)) fprintf(stderr, "tier: %s: %s\n", path, AS_STRING(line)->chars);
        }
    }
    put(out, "JTIR", 4);
    put32(out, TIER_CACHE_VERSION);
    put64(out, srcHash);
    put64(out, tierFingerprint());
    ObjList *dl = AS_LIST(deps);
    put32(out, (uint32_t)dl->count);
    for (int i = 0; i < dl->count; i++) {
        Value d = jaiListGet(dl, i);
        const char *dp = IS_STRING(d) ? AS_STRING(d)->chars : "";
        putStr(out, dp, strlen(dp));
        size_t depLen = 0;
        char *depText = readAll(dp, &depLen);
        put64(out, depText != NULL ? jaiSourceHash(depText, depLen) : 0);
        if (depText == NULL) *outLive = true;
        free(depText);
    }
    ObjString *t = AS_STRING(vtext);
    putStr(out, t->chars, t->length);
    ObjList *w = AS_LIST(words);
    put32(out, (uint32_t)w->count);
    for (int i = 0; i < w->count; i++) {
        Value x = jaiListGet(w, i);
        put32(out, IS_INT(x) ? (uint32_t)AS_INT(x) : 0);
    }
    ObjList *rl = AS_LIST(relocs);
    put32(out, (uint32_t)(rl->count / 2));
    for (int i = 0; i < rl->count / 2 * 2; i++) {
        Value x = jaiListGet(rl, i);
        put64(out, IS_INT(x) ? (uint64_t)AS_INT(x) : (uint64_t)-1);
    }
    put32(out, (uint32_t)n);
    for (int i = 0; i < n; i++) {
        Value off = jaiListGet(AS_LIST(offsets), i);
        put64(out, IS_INT(off) ? (uint64_t)AS_INT(off) : 0);
        Value h = AS_LIST(handles)->count == n ? jaiListGet(AS_LIST(handles), i) : INT_VAL(-1);
        put64(out, IS_INT(h) ? (uint64_t)AS_INT(h) : (uint64_t)-1);
        if (IS_INT(h) && AS_INT(h) >= 0) *outLive = true;
        Value sl = jaiListGet(AS_LIST(slow), i);
        put64(out, IS_INT(sl) ? (uint64_t)AS_INT(sl) : (uint64_t)-1);
        const char *fields[4] = {strAt(names, i), strAt(sigs, i), strAt(rets, i), strAt(written, i)};
        for (int k = 0; k < 4; k++) putStr(out, fields[k], strlen(fields[k]));
    }
    jaiPopRoot();
    return true;
}

bool jaiTierRewrite(ObjModule *module, const char *path, char **text, size_t *length) {
    if (sPreparing || !wantsTier(*text, *length)) return false;
    if (sPendingCount >= TIER_MAX_PENDING) return false;
    uint64_t srcHash = jaiSourceHash(*text, *length);
    char cachePath[JAI_MAX_PATH];
    tierCachePath(path, cachePath, sizeof cachePath);
    Pending pending;
    memset(&pending, 0, sizeof pending);
    size_t newLen = 0;
    char *swapped = NULL;
    const char *backend = getenv("JAITHON_TIER_BACKEND");
    if (backend != NULL && strcmp(backend, "c") == 0) cachePath[0] = '\0';
    size_t cacheLen = strlen(cachePath);
    if (tierDisabled() && cacheLen > 5) memcpy(cachePath + cacheLen - 5, ".tsem", 6);
    if (cachePath[0] != '\0') {
        size_t size = 0;
        uint8_t *data = (uint8_t *)readAll(cachePath, &size);
        if (data != NULL) {
            swapped = readImage(data, size, srcHash, &pending, &newLen);
            free(data);
        }
    }
    if (swapped == NULL) {
        Buf image = {NULL, 0, 0};
        bool live = false;
        sPreparing = true;
        bool made = runPrepare(path, *text, *length, srcHash, &image, &live);
        sPreparing = false;
        if (!made) {
            if (vm.hasException) {
                if (tierReport()) jaiReportUncaught(vm.pendingException);
                jaiClearException();
            }
            free(image.data);
            return false;
        }
        swapped = readImage(image.data, image.len, srcHash, &pending, &newLen);
        if (swapped != NULL && cachePath[0] != '\0' && !live) {
            char dir[JAI_MAX_PATH];
            jaiPathDirname(dir, sizeof dir, cachePath);
            if (jaiMakeDirs(dir)) {
                char tmp[JAI_MAX_PATH + 16];
                snprintf(tmp, sizeof tmp, "%s.%d", cachePath, (int)getpid());
                if (jaiWriteFile(tmp, image.data, image.len)) rename(tmp, cachePath);
            }
        }
        free(image.data);
        if (swapped == NULL) return false;
    }
    if (pending.count > 0) {
        pending.module = module;
        sPending[sPendingCount++] = pending;
    } else {
        freePending(&pending);
    }
    *text = jaiMemdup(swapped, newLen);
    *length = newLen;
    free(swapped);
    return true;
}

void jaiTierInstallPending(ObjModule *module) {
    for (int i = 0; i < sPendingCount; i++) {
        if (sPending[i].module != module) continue;
        Pending *p = &sPending[i];
        for (int k = 0; k < p->count; k++) {
            PendingEntry *e = &p->entries[k];
            if (strncmp(e->name, "#class:", 7) == 0) {
                Value cls;
                if (jaiModuleGet(module, jaiStringInternC(e->name + 7), &cls) && IS_CLASS(cls) &&
                    !jaiTierTagClass(AS_CLASS(cls), (uint32_t)e->offset, e->sig) && tierReport())
                    fprintf(stderr, "tier: class %s does not have the layout compiled code expects\n",
                            e->name + 7);
                continue;
            }
            ObjString *name = jaiStringInternC(e->name);
            Value fallback;
            if (!jaiModuleGet(module, name, &fallback)) continue;
            ObjString *sig = jaiStringNew(e->sig, strlen(e->sig));
            jaiPushRoot(OBJ_VAL(sig));
            ObjString *rets = jaiStringNew(e->rets, strlen(e->rets));
            jaiPushRoot(OBJ_VAL(rets));
            ObjString *written = jaiStringNew(e->written, strlen(e->written));
            jaiPushRoot(OBJ_VAL(written));
            Value native;
            int handle = e->handle >= 0 ? (int)e->handle : p->handle;
            if (jaiTierMakeEntry(handle, e->offset, sig, rets, written, fallback, &native)) {
                if (e->slow >= 0) {
                    if (e->handle >= 0) jaiTierSetSlow(native, (int)e->slow, 0);
                    else jaiTierSetSlow(native, p->handle, e->slow);
                }
                jaiPushRoot(native);
                jaiModuleSet(module, name, native);
                jaiPopRoot();
            } else if (vm.hasException) {
                jaiClearException();
            }
            jaiPopRoots(3);
        }
        freePending(p);
        sPending[i] = sPending[--sPendingCount];
        return;
    }
}
