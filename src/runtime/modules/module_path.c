// Turns dotted module names into files and owns the module search path (spec §8).

#include <stdlib.h>
#include <sys/stat.h>
#ifdef __APPLE__
#include <sys/attr.h>
#include <sys/vnode.h>
#include <unistd.h>
#endif

#include "runtime/runtime.h"
#include "runtime/modules/module_internal.h"
#include "native/native.h"

#define JAI_PROJECT_MANIFEST "jaithon.package.json"

#define JAI_MAX_SEARCH_REPORTED 8

typedef JAI_VEC(char *) DirList;

static _Thread_local DirList sUserDirs;
static _Thread_local DirList sLibDirs;
static _Thread_local bool    sPathReady;

static _Thread_local bool    sPathComplete = true;
static _Thread_local char    sDeferredExecDir[JAI_MAX_PATH];
static _Thread_local bool    sDeferredDefaults;

static bool dirListHas(const DirList *list, const char *dir) {
    for (int i = 0; i < list->count; i++) {
        if (strcmp(list->data[i], dir) == 0) return true;
    }
    return false;
}

static void noteCanonicalDir(const char *dir);

static void dirListAdd(DirList *list, const char *dir) {
    if (dir == NULL || dir[0] == '\0') return;

    char absolute[JAI_MAX_PATH];
    bool canonical = jaiPathAbsolute(absolute, sizeof absolute, dir);
    const char *entry = canonical ? absolute : dir;
    if (canonical) noteCanonicalDir(absolute);
    if (dirListHas(list, entry)) return;

    char *copy = jaiStrdup(entry);
    if (copy == NULL) return;
    JAI_VEC_PUSH(char *, list, copy);
}

static void dirListClear(DirList *list) {
    for (int i = 0; i < list->count; i++) {
        char *s = list->data[i];
        if (s != NULL) (void)jaiRealloc(s, strlen(s) + 1, 0);
    }
    list->count = 0;
}

static void syncModulePathMirror(void) {
    if (vm.gc == NULL) return;

    vm.modulePath.count = 0;
    for (int i = 0; i < sUserDirs.count; i++) {
        JAI_VEC_PUSH(ObjString *, &vm.modulePath,
                     jaiStringInternC(sUserDirs.data[i]));
    }
    for (int i = 0; i < sLibDirs.count; i++) {
        JAI_VEC_PUSH(ObjString *, &vm.modulePath,
                     jaiStringInternC(sLibDirs.data[i]));
    }
}

static void addLibDir(const char *dir) {
    if (dir == NULL || dir[0] == '\0' || !jaiPathIsDir(dir)) return;
    dirListAdd(&sLibDirs, dir);
}

static void addLibDirRelative(const char *base, const char *suffix) {
    char candidate[JAI_MAX_PATH];
    jaiPathJoin(candidate, sizeof candidate, base, suffix);
    addLibDir(candidate);
}

static void freePackageNames(char **names, int count) {
    if (names == NULL) return;
    for (int i = 0; i < count; i++) {
        if (names[i] != NULL)
            JAI_FREE_ARRAY(char, names[i], strlen(names[i]) + 1);
    }
    JAI_FREE_ARRAY(char *, names, count + 1);
}

static int comparePackageNames(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void addPackageSourceDirs(const char *packagesDir) {
    if (packagesDir == NULL || !jaiPathIsDir(packagesDir)) return;

    int count = 0;
    char **names = jaiListDir(packagesDir, &count);
    if (names == NULL) return;
    if (count > 1)
        qsort(names, (size_t)count, sizeof(char *), comparePackageNames);

    for (int i = 0; i < count; i++) {
        const char *name = names[i];
        if (name == NULL || name[0] == '.') continue;

        char package[JAI_MAX_PATH];
        char manifest[JAI_MAX_PATH];
        char source[JAI_MAX_PATH];
        jaiPathJoin(package, sizeof package, packagesDir, name);
        jaiPathJoin(manifest, sizeof manifest, package, JAI_PROJECT_MANIFEST);
        jaiPathJoin(source, sizeof source, package, "src");
        if (isRegularFile(manifest)) addLibDir(source);
    }
    freePackageNames(names, count);
}

static void addPackageDirsRelative(const char *base, const char *suffix) {
    char candidate[JAI_MAX_PATH];
    jaiPathJoin(candidate, sizeof candidate, base, suffix);
    addPackageSourceDirs(candidate);
}

typedef struct {
    char    *key;
    size_t   keyLen;
    char    *path;
    uint32_t hash;
} MemoEntry;

typedef struct {
    MemoEntry *slots;
    size_t     cap;
    size_t     count;
} Memo;

static _Thread_local Memo sResolved;
static _Thread_local Memo sCanonical;

static bool memoEnabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_RESOLVE_MEMO");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached == 1;
}

static uint32_t memoHash(const char *key, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)key[i];
        h *= 16777619u;
    }
    return h;
}

static size_t memoKey(char *buf, size_t size, const char *fromDir,
                      const char *dottedName) {
    const char *dir = fromDir != NULL ? fromDir : "";
    size_t a = strlen(dir);
    size_t b = strlen(dottedName);
    if (a + b + 2 > size) return 0;
    memcpy(buf, dir, a);
    buf[a] = '\0';
    memcpy(buf + a + 1, dottedName, b);
    buf[a + 1 + b] = '\0';
    return a + b + 2;
}

static MemoEntry *memoSlot(MemoEntry *table, size_t cap, const char *key,
                           size_t len, uint32_t hash) {
    for (size_t i = hash & (cap - 1);; i = (i + 1) & (cap - 1)) {
        MemoEntry *e = &table[i];
        if (e->key == NULL) return e;
        if (e->hash == hash && e->keyLen == len && memcmp(e->key, key, len) == 0)
            return e;
    }
}

static const char *memoFind(const Memo *m, const char *key, size_t len,
                            uint32_t hash) {
    if (m->cap == 0) return NULL;
    const MemoEntry *e = memoSlot(m->slots, m->cap, key, len, hash);
    return e->key != NULL ? e->path : NULL;
}

static void memoInsert(Memo *m, const char *key, size_t len, uint32_t hash,
                       const char *path) {
    if ((m->count + 1) * 2 > m->cap) {
        size_t cap = m->cap == 0 ? 64 : m->cap * 2;
        MemoEntry *table = JAI_ALLOC_ZEROED(MemoEntry, cap);
        for (size_t i = 0; i < m->cap; i++) {
            MemoEntry *old = &m->slots[i];
            if (old->key != NULL) *memoSlot(table, cap, old->key, old->keyLen, old->hash) = *old;
        }
        if (m->slots != NULL) JAI_FREE_ARRAY(MemoEntry, m->slots, m->cap);
        m->slots = table;
        m->cap = cap;
    }
    MemoEntry *e = memoSlot(m->slots, m->cap, key, len, hash);
    if (e->key != NULL) return;
    e->key = jaiMemdup(key, len);
    e->keyLen = len;
    e->path = jaiStrdup(path);
    e->hash = hash;
    m->count++;
}

static void memoClear(Memo *m) {
    for (size_t i = 0; i < m->cap; i++) {
        MemoEntry *e = &m->slots[i];
        if (e->key == NULL) continue;
        JAI_FREE_ARRAY(char, e->key, e->keyLen + 1);
        JAI_FREE_ARRAY(char, e->path, strlen(e->path) + 1);
        e->key = NULL;
        e->path = NULL;
    }
    m->count = 0;
}

static _Thread_local Memo sCanonicalDirs;

static void noteCanonicalDir(const char *dir) {
    if (dir[0] == '\0') return;
    size_t len = strlen(dir);
    uint32_t hash = memoHash(dir, len);
    if (memoFind(&sCanonicalDirs, dir, len, hash) == NULL)
        memoInsert(&sCanonicalDirs, dir, len, hash, "");
}

static void noteCanonicalFile(const char *path) {
    char dir[JAI_MAX_PATH];
    jaiPathDirname(dir, sizeof dir, path);
    noteCanonicalDir(dir);
}

static bool isCanonicalDir(const char *dir) {
    size_t len = strlen(dir);
    return memoFind(&sCanonicalDirs, dir, len, memoHash(dir, len)) != NULL;
}

static bool envOn(const char *name, bool fallback) {
    const char *v = getenv(name);
    if (v == NULL || v[0] == '\0') return fallback;
    return strcmp(v, "0") != 0;
}

#ifdef __APPLE__
static bool canonicalUnder(const char *dir, const char *rest, char *out,
                           size_t outSize) {
    size_t at = strlen(dir);
    if (at == 0 || dir[at - 1] == '/' || at + 1 >= outSize) return false;
    memcpy(out, dir, at + 1);

    const char *p = rest;
    while (*p != '\0') {
        const char *slash = strchr(p, '/');
        size_t n = slash != NULL ? (size_t)(slash - p) : strlen(p);
        if (n == 0 || (n == 1 && p[0] == '.') || (n == 2 && p[0] == '.' && p[1] == '.'))
            return false;
        if (at + 1 + n + 1 > outSize) return false;
        out[at] = '/';
        memcpy(out + at + 1, p, n);
        out[at + 1 + n] = '\0';

        struct attrlist request;
        memset(&request, 0, sizeof request);
        request.bitmapcount = ATTR_BIT_MAP_COUNT;
        request.commonattr = ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;
        struct {
            uint32_t        length;
            attrreference_t name;
            fsobj_type_t    type;
            char            bytes[3 * 255 + 1];
        } __attribute__((aligned(4), packed)) reply;
        if (getattrlist(out, &request, &reply, sizeof reply, FSOPT_NOFOLLOW) != 0)
            return false;
        if (reply.type == VLNK) return false;
        const char *name = (const char *)&reply.name + reply.name.attr_dataoffset;
        const char *end = (const char *)&reply + sizeof reply;
        if (reply.name.attr_length == 0 || name < (const char *)&reply ||
            name + reply.name.attr_length > end)
            return false;
        size_t got = strnlen(name, reply.name.attr_length);
        if (got != n || strncasecmp(name, p, n) != 0) return false;
        for (size_t i = 0; i < n; i++)
            if ((unsigned char)name[i] >= 0x80 && name[i] != p[i]) return false;
        memcpy(out + at + 1, name, n);
        at += 1 + n;
        p = slash != NULL ? slash + 1 : p + n;
    }
    return true;
}
#endif

static bool storeResolvedUnder(const char *dir, const char *leaf,
                               const char *candidate, char *out, size_t outSize) {
#ifdef __APPLE__
    static int fast = -1;
    static int verify = -1;
    if (fast < 0) {
        fast = memoEnabled() && envOn("JAITHON_CANONICAL_SUFFIX", true);
        verify = envOn("JAITHON_RESOLVE_VERIFY", false);
    }
    if (fast && isCanonicalDir(dir) && canonicalUnder(dir, leaf, out, outSize)) {
        if (verify) {
            char check[JAI_MAX_PATH];
            if (!jaiPathAbsolute(check, sizeof check, candidate) || strcmp(check, out) != 0) {
                fprintf(stderr, "jaithon: resolve-verify: %s gave %s, realpath %s\n",
                        candidate, out, check);
                return storeResolved(out, outSize, candidate);
            }
        }
        noteCanonicalFile(out);
        return true;
    }
#else
    (void)dir;
    (void)leaf;
#endif
    return storeResolved(out, outSize, candidate);
}

static bool lazyModulePath(void);
static void completePath(void);

void jaiModulePathInit(const char *execDir) {
    memoClear(&sResolved);
    memoClear(&sCanonical);
    dirListClear(&sLibDirs);
    sPathReady = true;

    const char *env = getenv("JAITHON_PATH");
    if (env != NULL) {
        const char *p = env;
        for (;;) {
            const char *sep = strchr(p, ':');
            size_t n = sep != NULL ? (size_t)(sep - p) : strlen(p);
            if (n > 0 && n < JAI_MAX_PATH) {
                char entry[JAI_MAX_PATH];
                memcpy(entry, p, n);
                entry[n] = '\0';
                dirListAdd(&sUserDirs, entry);
            }
            if (sep == NULL) break;
            p = sep + 1;
        }
    }

    char derived[JAI_MAX_PATH];
    if (execDir == NULL || execDir[0] == '\0') {
        const char *exe = jaiExecutablePath();
        if (exe != NULL && exe[0] != '\0') {
            jaiPathDirname(derived, sizeof derived, exe);
            execDir = derived;
        }
    }
    sDeferredExecDir[0] = '\0';
    if (execDir != NULL && execDir[0] != '\0') {
        addLibDirRelative(execDir, "lib");
        addLibDirRelative(execDir, "../lib");
        addLibDirRelative(execDir, "../share/jaithon/lib");
        addLibDirRelative(execDir, "../share/jaithon");
        snprintf(sDeferredExecDir, sizeof sDeferredExecDir, "%s", execDir);
    }
    sDeferredDefaults = getenv("JAITHON_NO_DEFAULT_PATH") == NULL;
    sPathComplete = false;

    if (!lazyModulePath()) completePath();
    else syncModulePathMirror();
}

static bool lazyModulePath(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_LAZY_MODULE_PATH");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached == 1;
}

static void completePath(void) {
    if (sPathComplete) return;
    sPathComplete = true;

    if (sDeferredExecDir[0] != '\0') {
        addPackageDirsRelative(sDeferredExecDir, "packages");
        addPackageDirsRelative(sDeferredExecDir, "../packages");
        addPackageDirsRelative(sDeferredExecDir, "../share/jaithon/packages");
    }

    if (sDeferredDefaults) {
        addLibDir("/usr/local/share/jaithon/lib");
        addLibDir("/usr/local/share/jaithon");
        addLibDir("/opt/homebrew/share/jaithon/lib");
        addLibDir("/opt/homebrew/share/jaithon");
        addPackageSourceDirs("/usr/local/share/jaithon/packages");
        addPackageSourceDirs("/opt/homebrew/share/jaithon/packages");
    }

    syncModulePathMirror();
}

void jaiModulePathComplete(void) {
    ensurePathReady();
    completePath();
}

void resolveMemoForgetAll(void) {
    memoClear(&sResolved);
}

void jaiModulePathAdd(const char *dir) {
    if (dir == NULL || dir[0] == '\0') return;
    memoClear(&sResolved);
    dirListAdd(&sUserDirs, dir);
    syncModulePathMirror();
}

char **jaiModulePathUserDirs(int *count) {
    *count = sUserDirs.count;
    char **dirs = (char **)malloc(sizeof(char *) * (size_t)(sUserDirs.count + 1));
    if (dirs == NULL) {
        *count = 0;
        return NULL;
    }
    for (int i = 0; i < sUserDirs.count; i++) dirs[i] = strdup(sUserDirs.data[i]);
    dirs[sUserDirs.count] = NULL;
    return dirs;
}

void jaiModulePathRelease(void) {
    dirListClear(&sUserDirs);
    dirListClear(&sLibDirs);
    JAI_VEC_FREE(char *, &sUserDirs);
    JAI_VEC_FREE(char *, &sLibDirs);
    memoClear(&sResolved);
    memoClear(&sCanonical);
    memoClear(&sCanonicalDirs);
    JAI_FREE_ARRAY(MemoEntry, sResolved.slots, sResolved.cap);
    JAI_FREE_ARRAY(MemoEntry, sCanonical.slots, sCanonical.cap);
    JAI_FREE_ARRAY(MemoEntry, sCanonicalDirs.slots, sCanonicalDirs.cap);
    memset(&sResolved, 0, sizeof sResolved);
    memset(&sCanonical, 0, sizeof sCanonical);
    memset(&sCanonicalDirs, 0, sizeof sCanonicalDirs);
    sPathReady = false;
    sPathComplete = true;
}

void ensurePathReady(void) {
    if (!sPathReady) jaiModulePathInit(NULL);
}

static bool isNameByte(char c) {
    unsigned char u = (unsigned char)c;
    if (u >= 0x80) return true;
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || u == '_';
}

static bool splitModuleName(const char *dotted, int *outDots, char *relative,
                            size_t relSize) {
    *outDots = 0;
    if (relSize > 0) relative[0] = '\0';

    if (dotted == NULL || dotted[0] == '\0') {
        return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                             "empty module path");
    }

    const char *p = dotted;
    while (*p == '.') { (*outDots)++; p++; }
    if (*p == '\0') {
        return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                             "module path '%s' names no module", dotted);
    }

    size_t pos = 0;
    while (*p != '\0') {
        size_t start = pos;
        while (*p != '\0' && *p != '.') {
            if (!isNameByte(*p)) {
                return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                                     "module path '%s' is not a dotted name",
                                     dotted);
            }
            if (pos + 1 >= relSize) {
                return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                                     "module path '%s' is too long", dotted);
            }
            relative[pos++] = *p++;
        }
        if (pos == start) {
            return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                                 "module path '%s' has an empty component",
                                 dotted);
        }
        if (*p == '.') {
            p++;
            if (pos + 1 >= relSize) {
                return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                                     "module path '%s' is too long", dotted);
            }
            relative[pos++] = '/';
        }
    }
    relative[pos] = '\0';
    return true;
}

const char *displayName(const char *dotted) {
    const char *p = dotted;
    while (*p == '.') p++;
    return *p != '\0' ? p : dotted;
}

bool isRegularFile(const char *path) {
    struct stat st;
    return path[0] != '\0' && stat(path, &st) == 0 && !S_ISDIR(st.st_mode);
}

bool storeResolved(char *out, size_t outSize, const char *candidate) {
    if (memoEnabled() && candidate[0] == '/') {
        size_t len = strlen(candidate);
        uint32_t hash = memoHash(candidate, len);
        const char *hit = memoFind(&sCanonical, candidate, len, hash);
        if (hit != NULL && strlen(hit) + 1 <= outSize) {
            memcpy(out, hit, strlen(hit) + 1);
            return true;
        }
        if (jaiPathAbsolute(out, outSize, candidate)) {
            memoInsert(&sCanonical, candidate, len, hash, out);
            noteCanonicalFile(out);
            return true;
        }
    } else if (jaiPathAbsolute(out, outSize, candidate)) {
        return true;
    }
    size_t len = strlen(candidate);
    if (len + 1 > outSize) {
        out[0] = '\0';
        return false;
    }
    memcpy(out, candidate, len + 1);
    return true;
}

static _Thread_local bool sSawRelativeDir;

static bool tryDirectory(const char *dir, const char *relative, char *out,
                         size_t outSize) {
    char leaf[JAI_MAX_PATH];
    char candidate[JAI_MAX_PATH];

    if (dir[0] != '/') sSawRelativeDir = true;

    int n = snprintf(leaf, sizeof leaf, "%s%s", relative, JAI_MODULE_EXT);
    if (n > 0 && (size_t)n < sizeof leaf) {
        jaiPathJoin(candidate, sizeof candidate, dir, leaf);
        if (isRegularFile(candidate))
            return storeResolvedUnder(dir, leaf, candidate, out, outSize);
    }

    n = snprintf(leaf, sizeof leaf, "%s/%s", relative, JAI_PACKAGE_FILE);
    if (n > 0 && (size_t)n < sizeof leaf) {
        jaiPathJoin(candidate, sizeof candidate, dir, leaf);
        if (isRegularFile(candidate))
            return storeResolvedUnder(dir, leaf, candidate, out, outSize);
    }
    return false;
}

static void noteSearched(JaiBuf *searched, int *count, const char *dir) {
    (*count)++;
    if (*count > JAI_MAX_SEARCH_REPORTED) return;
    if (searched->count > 0) jaiBufAppendStr(searched, ", ");
    jaiBufAppendStr(searched, dir);
}

static bool relativeBase(const char *fromDir, int dots, char *out,
                         size_t outSize) {
    const char *start = (fromDir != NULL && fromDir[0] != '\0') ? fromDir : ".";
    if (start[0] != '/') sSawRelativeDir = true;
    if (!storeResolved(out, outSize, start)) return false;

    for (int i = 1; i < dots; i++) {
        char parent[JAI_MAX_PATH];
        jaiPathDirname(parent, sizeof parent, out);
        if (parent[0] == '\0' || strcmp(parent, out) == 0) return false;
        if (!storeResolved(out, outSize, parent)) return false;
    }
    return true;
}

static bool resolveUncached(const char *dottedName, const char *fromDir,
                            char *out, size_t outSize);

bool jaiResolveModulePath(const char *dottedName, const char *fromDir,
                          char *out, size_t outSize) {
    if (out == NULL || outSize == 0) return false;
    out[0] = '\0';
    if (dottedName == NULL || !memoEnabled())
        return resolveUncached(dottedName, fromDir, out, outSize);

    ensurePathReady();
    char key[2 * JAI_MAX_PATH];
    size_t len = memoKey(key, sizeof key, fromDir, dottedName);
    if (len == 0) return resolveUncached(dottedName, fromDir, out, outSize);
    uint32_t hash = memoHash(key, len);
    const char *hit = memoFind(&sResolved, key, len, hash);
    if (hit != NULL) {
        size_t n = strlen(hit);
        if (n + 1 <= outSize) {
            memcpy(out, hit, n + 1);
            return true;
        }
    }
    sSawRelativeDir = false;
    if (!resolveUncached(dottedName, fromDir, out, outSize)) return false;
    if (out[0] != '\0' && !sSawRelativeDir)
        memoInsert(&sResolved, key, len, hash, out);
    return true;
}

static bool resolveUncached(const char *dottedName, const char *fromDir,
                            char *out, size_t outSize) {
    if (out == NULL || outSize == 0) return false;
    out[0] = '\0';
    ensurePathReady();

    int dots = 0;
    char relative[JAI_MAX_PATH];
    if (!splitModuleName(dottedName, &dots, relative, sizeof relative)) return false;

    JaiBuf searched;
    jaiBufInit(&searched);
    int searchedCount = 0;
    bool found = false;

    if (dots > 0) {
        char base[JAI_MAX_PATH];
        if (!relativeBase(fromDir, dots, base, sizeof base)) {
            jaiBufFree(&searched);
            return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                                 "relative import '%s' climbs past the root",
                                 dottedName);
        }
        found = tryDirectory(base, relative, out, outSize);
        if (!found) noteSearched(&searched, &searchedCount, base);
    } else {
        if (fromDir != NULL && fromDir[0] != '\0') {
            found = tryDirectory(fromDir, relative, out, outSize);
            if (!found) noteSearched(&searched, &searchedCount, fromDir);
        }
        for (int i = 0; !found && i < sUserDirs.count; i++) {
            found = tryDirectory(sUserDirs.data[i], relative, out, outSize);
            if (!found) noteSearched(&searched, &searchedCount, sUserDirs.data[i]);
        }
        for (int i = 0; !found; i++) {
            if (i == sLibDirs.count) {
                if (sPathComplete) break;
                completePath();
                if (i == sLibDirs.count) break;
            }
            found = tryDirectory(sLibDirs.data[i], relative, out, outSize);
            if (!found) noteSearched(&searched, &searchedCount, sLibDirs.data[i]);
        }
    }

    if (found && out[0] != '\0') {
        jaiBufFree(&searched);
        return true;
    }
    if (found) {
        jaiBufFree(&searched);
        return importFailure(E0804_INVALID_MODULE_PATH, vm.cImportError,
                             "path of module '%s' is too long", dottedName);
    }

    if (searchedCount > JAI_MAX_SEARCH_REPORTED) {
        jaiBufPrintf(&searched, " and %d more",
                     searchedCount - JAI_MAX_SEARCH_REPORTED);
    }
    jaiBufPush(&searched, '\0');
    const char *dirs = (searchedCount > 0 && searched.data != NULL)
                           ? (const char *)searched.data
                           : "no directories";

    if (vm.frameCount > 0) {
        (void)jaiThrow(vm.cImportError, "%s: cannot find module '%s'; searched %s",
                       jaiDiagCodeString(E0800_MODULE_NOT_FOUND), dottedName, dirs);
    } else {
        JaiDiag *d = jaiDiagError(E0800_MODULE_NOT_FOUND, JAI_SPAN_NONE,
                                  "cannot find module `%s`", dottedName);
        jaiDiagAddNote(d, "searched %s", dirs);
        if (sLibDirs.count == 0) {
            jaiDiagAddHelp(d, "no installed library was found; set JAITHON_PATH "
                              "to the directory holding `std`");
        }
    }
    jaiBufFree(&searched);
    return false;
}

bool jaiResolveModulePathQuiet(const char *dottedName, const char *fromDir,
                               char *out, size_t outSize) {
    JaiDiagBag live = gDiags;
    jaiDiagInit(&gDiags);
    bool hadException = vm.hasException;

    bool found = jaiResolveModulePath(dottedName, fromDir, out, outSize);

    jaiDiagFree(&gDiags);
    gDiags = live;
    if (!hadException && vm.hasException) jaiClearException();
    return found;
}
