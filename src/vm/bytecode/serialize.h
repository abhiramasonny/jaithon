// The .jaic container format, its cache validity rules, and the public read/write API.
#ifndef JAI_SERIALIZE_H
#define JAI_SERIALIZE_H

#include "vm/object/object.h"

#define JAIC_MAGIC       "JAIC"
#define JAIC_VERSION     14

#define JAIC_VERSION_FNFLAGS16 14

// Lower this before raising JAIC_VERSION, or the seed images stop loading.
#define JAIC_VERSION_MIN 13

#define JAIC_VERSION_LTV1 12

#define JAIC_VERSION_STRTAB 13

typedef enum {
    JAIC_FLAG_DEBUG   = 1 << 0,
    JAIC_FLAG_RELEASE = 1 << 1,
    JAIC_FLAG_SELFHOSTED = 1 << 2,

    JAIC_FLAG_OPT_SHIFT = 3,
    JAIC_FLAG_OPT_MASK  = 3u << 3,
} JaicFlags;

uint8_t *jaiSerializeModule(ObjModule *module, ObjFunction *body,
                            uint64_t sourceHash, uint32_t flags,
                            size_t *outSize, uint8_t **outSidecar,
                            size_t *outSidecarSize);

ObjFunction *jaiDeserializeSeed(const uint8_t *data, size_t size,
                                ObjModule *module, uint64_t expectedHash);

ObjFunction *jaiDeserializeModule(const uint8_t *data, size_t size,
                                  ObjModule *module, uint64_t expectedHash);

void  jaiCachePathFor(const char *sourcePath, char *out, size_t outSize);
bool  jaiCacheStore(const char *sourcePath, ObjModule *module,
                    ObjFunction *body, uint64_t sourceHash, uint32_t flags);
uint8_t *jaiCacheRead(const char *sourcePath, size_t *outLength);
void     jaiCacheReadFree(uint8_t *data, size_t length);

ObjFunction *jaiDeserializeCached(const uint8_t *data, size_t size,
                                  ObjModule *module, uint64_t sourceHash,
                                  const char *sourcePath);

uint64_t jaiSourceHash(const char *source, size_t length);

uint32_t jaiBuildId(void);


#endif
