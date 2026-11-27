// The .jaic container: cache file paths, cache store and read, and the .jaid debug sidecar.

#include "vm/bytecode/serialize_internal.h"

uint64_t jaiSourceHash(const char *source, size_t length) {
    return jaiHashBytes(source, source != NULL ? length : 0);
}

uint32_t jaiBuildId(void) { return JAI_BUILD_ID; }

void jaiCachePathFor(const char *sourcePath, char *out, size_t outSize) {
    if (out == NULL || outSize == 0) return;
    out[0] = '\0';
    if (sourcePath == NULL || sourcePath[0] == '\0') return;

    char dir[JAI_MAX_PATH];
    char base[JAI_MAX_PATH];
    jaiPathDirname(dir, sizeof dir, sourcePath);
    jaiPathBasename(base, sizeof base, sourcePath);
    if (dir[0] == '\0' || base[0] == '\0') return;
    if (strcmp(base, ".") == 0 || strcmp(base, "..") == 0 ||
        strcmp(base, "/") == 0) {
        return;
    }

    size_t len = strlen(base);
    size_t extLen = strlen(JAIC_SOURCE_EXT);
    if (len > extLen && memcmp(base + len - extLen, JAIC_SOURCE_EXT, extLen) == 0) {
        len -= extLen;
        base[len] = '\0';
    }
    if (len == 0) return;

    char cacheDir[JAI_MAX_PATH];
    jaiPathJoin(cacheDir, sizeof cacheDir, dir, JAIC_CACHE_DIR);
    if (cacheDir[0] == '\0') return;

    char file[JAI_MAX_PATH];
    int written = snprintf(file, sizeof file, "%s%s", base, JAIC_SUFFIX);
    if (written < 0 || (size_t)written >= sizeof file) return;

    jaiPathJoin(out, outSize, cacheDir, file);
}

static bool sidecarPathFor(const char *cachePath, char *out, size_t outSize) {
    size_t len = strlen(cachePath);
    size_t extLen = strlen(JAIC_SUFFIX);
    if (len <= extLen || len + 1 > outSize) return false;
    if (memcmp(cachePath + len - extLen, JAIC_SUFFIX, extLen) != 0) return false;
    memcpy(out, cachePath, len);
    memcpy(out + len - extLen, JAID_SUFFIX, extLen);
    out[len] = '\0';
    return true;
}

bool jaiCacheStore(const char *sourcePath, ObjModule *module,
                   ObjFunction *body, uint64_t sourceHash, uint32_t flags) {
    char path[JAI_MAX_PATH];
    jaiCachePathFor(sourcePath, path, sizeof path);
    if (path[0] == '\0') return false;

    char dir[JAI_MAX_PATH];
    jaiPathDirname(dir, sizeof dir, path);
    if (dir[0] == '\0' || !jaiMakeDirs(dir)) return false;

    size_t size = 0, sidecarSize = 0;
    uint8_t *sidecar = NULL;
    uint8_t *data = jaiSerializeModule(module, body, sourceHash, flags, &size,
                                       &sidecar, &sidecarSize);
    if (data == NULL) return false;

    if (sidecar != NULL) {
        char sidecarPath[JAI_MAX_PATH];
        if (sidecarPathFor(path, sidecarPath, sizeof sidecarPath)) {
            (void)jaiWriteFile(sidecarPath, sidecar, sidecarSize);
        }
        (void)jaiRealloc(sidecar, sidecarSize, 0);
    } else {
        char sidecarPath[JAI_MAX_PATH];
        if (sidecarPathFor(path, sidecarPath, sizeof sidecarPath)) {
            (void)unlink(sidecarPath);
        }
    }

    char tmp[JAI_MAX_PATH];
    int written = snprintf(tmp, sizeof tmp, "%s.tmp%ld", path, (long)getpid());
    if (written < 0 || (size_t)written >= sizeof tmp) {
        (void)jaiRealloc(data, size, 0);
        return false;
    }

    bool ok = jaiWriteFile(tmp, data, size);
    (void)jaiRealloc(data, size, 0);
    if (!ok) {
        (void)unlink(tmp);
        return false;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return false;
    }
    return true;
}

uint8_t *jaiCacheRead(const char *sourcePath, size_t *outLength) {
    char path[JAI_MAX_PATH];
    jaiCachePathFor(sourcePath, path, sizeof path);
    if (path[0] == '\0') return NULL;

    size_t length = 0;
    char *data = jaiReadFile(path, &length);
    if (data == NULL) return NULL;

    *outLength = length;
    return (uint8_t *)data;
}

void jaiCacheReadFree(uint8_t *data, size_t length) {
    if (data != NULL) (void)jaiRealloc(data, length + 1, 0);
}

static uint8_t *jaiSidecarRead(const char *sourcePath, uint64_t sourceHash,
                        size_t *outLength, size_t *outOffset) {
    char path[JAI_MAX_PATH];
    char sidecarPath[JAI_MAX_PATH];
    jaiCachePathFor(sourcePath, path, sizeof path);
    if (path[0] == '\0') return NULL;
    if (!sidecarPathFor(path, sidecarPath, sizeof sidecarPath)) return NULL;

    size_t length = 0;
    char *data = jaiReadFile(sidecarPath, &length);
    if (data == NULL) return NULL;

    const uint8_t *p = (const uint8_t *)data;
    bool ok = length >= JAID_HEADER + 4 &&
              memcmp(p, JAID_MAGIC, 4) == 0 &&
              ((uint16_t)p[4] | (uint16_t)(p[5] << 8)) == JAID_VERSION &&
              jaiCrc32(p, length - 4) == readU32At(p + length - 4);
    if (ok) {
        uint64_t recorded = 0;
        for (int i = 0; i < 8; i++) recorded |= (uint64_t)p[8 + i] << (8 * i);
        ok = recorded == sourceHash;
    }
    if (!ok) {
        (void)jaiRealloc(data, length + 1, 0);
        return NULL;
    }

    *outLength = length - 4;
    *outOffset = JAID_HEADER;
    return (uint8_t *)data;
}

ObjFunction *jaiDeserializeCached(const uint8_t *data, size_t size,
                                  ObjModule *module, uint64_t sourceHash,
                                  const char *sourcePath) {
    size_t sidecarLen = 0, sidecarOffset = 0;
    uint8_t *sidecar = jaiSidecarRead(sourcePath, sourceHash, &sidecarLen,
                                      &sidecarOffset);

    ObjFunction *fn = deserializeWithSidecar(data, size, module, sourceHash,
                                             false, sidecar, sidecarLen,
                                             sidecarOffset);
    if (sidecar != NULL) {
        (void)jaiRealloc(sidecar, sidecarLen + 5, 0);
    }
    return fn;
}
