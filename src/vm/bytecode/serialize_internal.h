// Feature macros, includes and on-disk constants of the .jaic container, shared by the writer, reader and cache layer.
// The container format is documented at the top of serialize.c.
#ifndef JAI_SERIALIZE_INTERNAL_H
#define JAI_SERIALIZE_INTERNAL_H

// Must precede every include: the POSIX calls below need these macros.
#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include "vm/bytecode/serialize.h"

#include "vm/bytecode/verify.h"

#include <dirent.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "vm/bytecode/chunk.h"
#include "vm/gc.h"
#include "vm/object/object.h"

#include "jai_build_id.h"
#include "vm/table.h"

typedef enum {
    K_NULL  = 0,
    K_BOOL  = 1,
    K_INT   = 2,
    K_FLOAT = 3,
    K_STR   = 4,
    K_BYTES = 5,
    K_FUNC  = 6,
    K_TUPLE = 8,
    K_STRREF = 10,
} ConstTag;

#define JAIC_CACHE_DIR   "__jaicache__"
#define JAIC_SUFFIX      ".jaic"
#define JAIC_SOURCE_EXT  ".jai"

#define JAID_MAGIC       "JAID"
#define JAID_VERSION     1u
#define JAID_SUFFIX      ".jaid"
#define JAID_HEADER      16u

#define JAIC_NO_NAME     UINT32_MAX

#define JAIC_MAX_DEPTH   64

#define JAIC_CONST_MAX   (1u << 24)

#define JAIC_LINE_ENTRY   12u
#define JAIC_EXC_ENTRY    16u
#define JAIC_U32_ENTRY     4u

#define JAIC_KNOWN_FN_FLAGS ((uint32_t)0xFFu | (uint32_t)FN_INIT | (uint32_t)FN_TRACE | (uint32_t)FN_GPU_KERNEL)

uint32_t readU32At(const uint8_t *p);

ObjFunction *deserializeWithSidecar(const uint8_t *data, size_t size,
                                    ObjModule *module,
                                    uint64_t expectedHash, bool fromSeed,
                                    const uint8_t *sidecar,
                                    size_t sidecarSize,
                                    size_t sidecarOffset);

#endif
