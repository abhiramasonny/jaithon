// Allocator chokepoint, byte buffers, hashing, UTF-8, and file, path and clock helpers.

// Feature macros for fstat, fileno and realpath, which -std=c11 hides.
#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include "common/common.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#  define PATH_MAX 4096
#endif

JAI_NORETURN void jaiPanic(const char *file, int line, const char *fmt, ...) {
    va_list args;

    fflush(stdout);
    fputs("jaithon: internal error: ", stderr);
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fprintf(stderr, "\n  at %s:%d\n", file != NULL ? file : "<unknown>", line);
    fflush(stderr);
    abort();
}


static inline void accountDelta(size_t oldSize, size_t newSize) {
    if (newSize >= oldSize) {
        jaiHeapBytes += newSize - oldSize;
    } else {
        size_t delta = oldSize - newSize;
        jaiHeapBytes = delta > jaiHeapBytes ? 0 : jaiHeapBytes - delta;
    }
}


static inline unsigned smallClass(size_t n) {
    if (n == 0 || n > JAI_SMALL_MAX) return 0u;
    return (unsigned)((n + (JAI_SMALL_GRAIN - 1u)) >> 4);
}

static inline void smallFree(void *p, unsigned cls) {
    *(void **)p = jaiSmallBin[cls];
    jaiSmallBin[cls] = p;
}

#define JAI_SLAB_BYTES (64u * 1024u)


void jaiSlabRefill(size_t need) {
    if (JAI_UNLIKELY(jaiNoAlloc)) jaiNoAlloc |= 2u;
    // Hand the unused tail to the bin it exactly fits rather than leaking it.
    unsigned tail = (unsigned)(jaiSlabLeft / JAI_SMALL_GRAIN);
    if (tail != 0) smallFree(jaiSlabNext, tail);

    char *slab = (char *)malloc(JAI_SLAB_BYTES);
    if (JAI_UNLIKELY(slab == NULL)) {
        JAI_PANIC("out of memory: cannot allocate %u bytes (%zu live)",
                  JAI_SLAB_BYTES, jaiHeapBytes);
    }
    *(char **)(void *)slab = jaiIsoCore()->slabChain;
    jaiIsoCore()->slabChain = slab;
    jaiSlabNext = slab + JAI_SMALL_GRAIN;
    jaiSlabLeft = JAI_SLAB_BYTES - JAI_SMALL_GRAIN;
    (void)need;
}

void jaiSlabReleaseAll(void) {
    char *slab = jaiIsoCore()->slabChain;
    while (slab != NULL) {
        char *next = *(char **)(void *)slab;
        free(slab);
        slab = next;
    }
    jaiIsoCore()->slabChain = NULL;
    jaiSlabNext = NULL;
    jaiSlabLeft = 0;
    memset(jaiSmallBin, 0, sizeof jaiSmallBin);
}

static void *slabCarve(size_t need) {
    if (JAI_UNLIKELY(jaiSlabLeft < need)) jaiSlabRefill(need);

    void *p = jaiSlabNext;
    jaiSlabNext += need;
    jaiSlabLeft -= need;
    return p;
}

static inline void *smallAlloc(unsigned cls) {
    void *p = jaiSmallBin[cls];

    if (p != NULL) {
        jaiSmallBin[cls] = *(void **)p;
        return p;
    }

    return slabCarve((size_t)cls * JAI_SMALL_GRAIN);
}

void *jaiRealloc(void *ptr, size_t oldSize, size_t newSize) {
    const unsigned oldCls = ptr != NULL ? smallClass(oldSize) : 0u;

    if (JAI_UNLIKELY(newSize == 0)) {
        accountDelta(oldSize, 0);

        if (oldCls != 0)
            smallFree(ptr, oldCls);
        else
            free(ptr);

        return NULL;
    }

    if (JAI_UNLIKELY(ptr != NULL && oldSize == newSize))
        return ptr;

    accountDelta(oldSize, newSize);

    const unsigned newCls = smallClass(newSize);

    if (ptr == NULL) {
        if (newCls != 0)
            return smallAlloc(newCls);

        if (JAI_UNLIKELY(jaiNoAlloc)) jaiNoAlloc |= 2u;
        void *result = malloc(newSize);
        if (JAI_UNLIKELY(result == NULL)) {
            JAI_PANIC("out of memory: cannot allocate %zu bytes (%zu live)",
                      newSize, jaiHeapBytes);
        }
        return result;
    }

    if (newCls != 0 && newCls == oldCls)
        return ptr;

    if (newCls != 0) {
        void *result = smallAlloc(newCls);
        memcpy(result, ptr, oldSize < newSize ? oldSize : newSize);

        if (oldCls != 0)
            smallFree(ptr, oldCls);
        else
            free(ptr);

        return result;
    }

    // Recycled bin blocks cannot be handed to realloc().
    if (oldCls != 0) {
        void *result = malloc(newSize);
        if (JAI_UNLIKELY(result == NULL)) {
            JAI_PANIC("out of memory: cannot allocate %zu bytes (%zu live)",
                      newSize, jaiHeapBytes);
        }

        memcpy(result, ptr, oldSize < newSize ? oldSize : newSize);
        smallFree(ptr, oldCls);
        return result;
    }

    if (JAI_UNLIKELY(jaiNoAlloc) && newSize > oldSize) jaiNoAlloc |= 2u;
    void *result = realloc(ptr, newSize);
    if (JAI_UNLIKELY(result == NULL)) {
        JAI_PANIC("out of memory: cannot allocate %zu bytes (%zu live)",
                  newSize, jaiHeapBytes);
    }

    return result;
}

void *jaiCalloc(size_t elemSize, size_t count) {
    if (elemSize == 0 || count == 0) return NULL;
    if (count > SIZE_MAX / elemSize) {
        JAI_PANIC("allocation size overflow: %zu * %zu", elemSize, count);
    }

    size_t total = elemSize * count;
    void *p = jaiRealloc(NULL, 0, total);
    memset(p, 0, total);
    return p;
}

char *jaiStrdup(const char *s) {
    if (s == NULL) return NULL;
    return jaiMemdup(s, strlen(s));
}

char *jaiMemdup(const char *s, size_t n) {
    if (s == NULL) return NULL;

    char *copy = JAI_ALLOC(char, n + 1);
    if (n > 0) memcpy(copy, s, n);
    copy[n] = '\0';
    return copy;
}

#define JAI_BUF_MIN_CAP 16u

void jaiBufInit(JaiBuf *b) {
    if (b == NULL) return;
    b->data     = NULL;
    b->count    = 0;
    b->capacity = 0;
}

void jaiBufFree(JaiBuf *b) {
    if (b == NULL) return;
    JAI_FREE_ARRAY(uint8_t, b->data, b->capacity);
    jaiBufInit(b);
}

void jaiBufReserve(JaiBuf *b, size_t extra) {
    if (b == NULL || extra == 0) return;

    const size_t count = b->count;
    const size_t capacity = b->capacity;

    if (capacity - count >= extra)
        return;

    if (JAI_UNLIKELY(extra > SIZE_MAX - count))
        JAI_PANIC("buffer size overflow");

    const size_t needed = count + extra;
    size_t cap = capacity < JAI_BUF_MIN_CAP ? JAI_BUF_MIN_CAP : capacity;

    if (cap < needed) {
        if (cap <= SIZE_MAX / 2)
            cap *= 2;

        if (cap < needed) {
            while (cap < needed) {
                if (cap > SIZE_MAX / 2) {
                    cap = needed;
                    break;
                }
                cap *= 2;
            }
        }
    }

    b->data = JAI_GROW_ARRAY(uint8_t, b->data, capacity, cap);
    b->capacity = cap;
}

void jaiBufPush(JaiBuf *b, uint8_t byte) {
    if (b == NULL) return;

    if (JAI_UNLIKELY(b->count == b->capacity))
        jaiBufReserve(b, 1);

    b->data[b->count++] = byte;
}

void jaiBufAppend(JaiBuf *b, const void *bytes, size_t n) {
    if (b == NULL || bytes == NULL || n == 0) return;

    const size_t count = b->count;

    if (JAI_UNLIKELY(b->capacity - count < n))
        jaiBufReserve(b, n);

    memcpy(b->data + count, bytes, n);
    b->count = count + n;
}

void jaiBufAppendStr(JaiBuf *b, const char *s) {
    if (s == NULL) return;
    jaiBufAppend(b, s, strlen(s));
}

void jaiBufPrintf(JaiBuf *b, const char *fmt, ...) {
    if (b == NULL || fmt == NULL) return;

    va_list args, sizing;
    va_start(args, fmt);
    va_copy(sizing, args);

    int need = vsnprintf(NULL, 0, fmt, sizing);
    va_end(sizing);
    if (need < 0) {
        va_end(args);
        JAI_PANIC("vsnprintf failed for format \"%s\"", fmt);
    }

    jaiBufReserve(b, (size_t)need + 1);
    vsnprintf((char *)b->data + b->count, (size_t)need + 1, fmt, args);
    va_end(args);
    b->count += (size_t)need;
}

void jaiBufWriteU16(JaiBuf *b, uint16_t v) {
    if (b == NULL) return;

    const size_t count = b->count;
    if (JAI_UNLIKELY(b->capacity - count < 2))
        jaiBufReserve(b, 2);

    uint8_t *p = b->data + count;
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    b->count = count + 2;
}

void jaiBufWriteU32(JaiBuf *b, uint32_t v) {
    if (b == NULL) return;

    const size_t count = b->count;
    if (JAI_UNLIKELY(b->capacity - count < 4))
        jaiBufReserve(b, 4);

    uint8_t *p = b->data + count;
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    b->count = count + 4;
}

void jaiBufWriteU64(JaiBuf *b, uint64_t v) {
    if (b == NULL) return;

    const size_t count = b->count;
    if (JAI_UNLIKELY(b->capacity - count < 8))
        jaiBufReserve(b, 8);

    uint8_t *p = b->data + count;
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
    b->count = count + 8;
}

void jaiBufWriteF64(JaiBuf *b, double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof bits);
    jaiBufWriteU64(b, bits);
}

char *jaiBufTakeCString(JaiBuf *b, size_t *outLen) {
    if (b == NULL) {
        if (outLen != NULL) *outLen = 0;
        return NULL;
    }

    jaiBufReserve(b, 1);
    b->data[b->count] = '\0';
    size_t len = b->count;

    char *s = (char *)jaiRealloc(b->data, b->capacity, len + 1);
    jaiBufInit(b);

    if (outLen != NULL) *outLen = len;
    return s;
}

uint64_t jaiHashBytes(const void *data, size_t len) {
    return jaiHashBytesInline(data, len);
}

uint64_t jaiHashU64(uint64_t x) {
    return jaiHashU64Inline(x);
}

static uint32_t gCrcTable[256];
static bool     gCrcTableReady = false;

static void crcBuildTable(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        gCrcTable[i] = c;
    }
    gCrcTableReady = true;
}

uint32_t jaiCrc32Table(const void *data, size_t len) {
    if (!gCrcTableReady) crcBuildTable();

    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;

    if (p == NULL) return 0u;
    for (size_t i = 0; i < len; i++) {
        crc = gCrcTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>

uint32_t jaiCrc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    if (p == NULL) return 0u;

    uint32_t crc = 0xFFFFFFFFu;
    while (len >= 8) {
        uint64_t chunk;
        memcpy(&chunk, p, sizeof chunk);
        crc = __crc32d(crc, chunk);
        p += 8;
        len -= 8;
    }
    while (len-- > 0) crc = __crc32b(crc, *p++);
    return crc ^ 0xFFFFFFFFu;
}
#else
uint32_t jaiCrc32(const void *data, size_t len) {
    return jaiCrc32Table(data, len);
}
#endif

static bool memFindSimd(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_MEMFIND_SIMD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static const char *memFindScalar(const char *hay, size_t hayLen,
                                 const char *needle, size_t needleLen) {
    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[needleLen - 1];
    const char *p = hay;
    size_t remaining = hayLen - needleLen + 1;

    while (remaining) {
        const char *hit = (const char *)memchr(p, first, remaining);
        if (hit == NULL) return NULL;

        if ((unsigned char)hit[needleLen - 1] == last &&
            (needleLen == 2 ||
             memcmp(hit + 1, needle + 1, needleLen - 2) == 0))
            return hit;

        const size_t consumed = (size_t)(hit - p) + 1;
        p += consumed;
        remaining -= consumed;
    }
    return NULL;
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>

static const char *memFindNeon(const char *hay, size_t hayLen,
                               const char *needle, size_t needleLen) {
    const uint8x16_t first = vdupq_n_u8((uint8_t)needle[0]);
    const uint8x16_t last = vdupq_n_u8((uint8_t)needle[needleLen - 1]);
    const uint8_t *h = (const uint8_t *)hay;
    size_t i = 0;

    while (i + needleLen - 1 + 16 <= hayLen) {
        uint8x16_t a = vld1q_u8(h + i);
        uint8x16_t b = vld1q_u8(h + i + needleLen - 1);
        uint8x16_t eq = vandq_u8(vceqq_u8(a, first), vceqq_u8(b, last));
        uint64_t mask = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        while (mask != 0) {
            unsigned lane = (unsigned)__builtin_ctzll(mask) >> 2;
            const char *cand = hay + i + lane;
            if (needleLen <= 2 ||
                memcmp(cand + 1, needle + 1, needleLen - 2) == 0)
                return cand;
            mask &= ~((uint64_t)0xF << (lane * 4u));
        }
        i += 16;
    }
    if (i + needleLen > hayLen) return NULL;
    return memFindScalar(hay + i, hayLen - i, needle, needleLen);
}
#endif

const char *jaiMemFind(const char *hay, size_t hayLen,
                       const char *needle, size_t needleLen) {
    if (needleLen == 0) return hay;
    if (needleLen > hayLen) return NULL;
    if (needleLen == 1)
        return (const char *)memchr(hay, (unsigned char)needle[0], hayLen);
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (memFindSimd()) return memFindNeon(hay, hayLen, needle, needleLen);
#endif
    return memFindScalar(hay, hayLen, needle, needleLen);
}

#define UTF8_CONT(b) (((b) & 0xC0u) == 0x80u)

int32_t jaiUtf8Decode(const char *s, const char *end, int *outLen) {
    if (s == NULL || end == NULL || s >= end) {
        if (outLen != NULL) *outLen = 1;
        return -1;
    }

    const uint8_t *p = (const uint8_t *)s;
    const uint8_t b0 = p[0];

    if (b0 < 0x80u) {
        if (outLen != NULL) *outLen = 1;
        return (int32_t)b0;
    }

    const size_t avail = (size_t)(end - s);
    int len = 1;
    int32_t cp = -1;

    if (b0 < 0xC2u) {
    } else if (b0 < 0xE0u) {
        if (avail >= 2 && UTF8_CONT(p[1])) {
            cp = (int32_t)(((uint32_t)(b0 & 0x1Fu) << 6) |
                           (uint32_t)(p[1] & 0x3Fu));
            len = 2;
        }
    } else if (b0 < 0xF0u) {
        const uint8_t lo = b0 == 0xE0u ? 0xA0u : 0x80u;
        const uint8_t hi = b0 == 0xEDu ? 0x9Fu : 0xBFu;

        if (avail >= 3 && p[1] >= lo && p[1] <= hi &&
            UTF8_CONT(p[2])) {
            cp = (int32_t)(((uint32_t)(b0 & 0x0Fu) << 12) |
                           ((uint32_t)(p[1] & 0x3Fu) << 6) |
                           (uint32_t)(p[2] & 0x3Fu));
            len = 3;
        }
    } else if (b0 < 0xF5u) {
        const uint8_t lo = b0 == 0xF0u ? 0x90u : 0x80u;
        const uint8_t hi = b0 == 0xF4u ? 0x8Fu : 0xBFu;

        if (avail >= 4 && p[1] >= lo && p[1] <= hi &&
            UTF8_CONT(p[2]) && UTF8_CONT(p[3])) {
            cp = (int32_t)(((uint32_t)(b0 & 0x07u) << 18) |
                           ((uint32_t)(p[1] & 0x3Fu) << 12) |
                           ((uint32_t)(p[2] & 0x3Fu) << 6) |
                           (uint32_t)(p[3] & 0x3Fu));
            len = 4;
        }
    }

    if (outLen != NULL) *outLen = len;
    return cp;
}

int jaiUtf8Encode(int32_t cp, char *out) {
    if (out == NULL) return 0;
    if (cp < 0 || cp > 0x10FFFF) return 0;
    if (cp >= 0xD800 && cp <= 0xDFFF) return 0;

    uint32_t c = (uint32_t)cp;
    uint8_t *o = (uint8_t *)out;

    if (c < 0x80u) {
        o[0] = (uint8_t)c;
        return 1;
    }
    if (c < 0x800u) {
        o[0] = (uint8_t)(0xC0u | (c >> 6));
        o[1] = (uint8_t)(0x80u | (c & 0x3Fu));
        return 2;
    }
    if (c < 0x10000u) {
        o[0] = (uint8_t)(0xE0u | (c >> 12));
        o[1] = (uint8_t)(0x80u | ((c >> 6) & 0x3Fu));
        o[2] = (uint8_t)(0x80u | (c & 0x3Fu));
        return 3;
    }
    o[0] = (uint8_t)(0xF0u | (c >> 18));
    o[1] = (uint8_t)(0x80u | ((c >> 12) & 0x3Fu));
    o[2] = (uint8_t)(0x80u | ((c >> 6) & 0x3Fu));
    o[3] = (uint8_t)(0x80u | (c & 0x3Fu));
    return 4;
}

size_t jaiUtf8Length(const char *s, size_t len) {
    if (s == NULL) return 0;

    const char *p = s;
    const char *const end = s + len;
    size_t count = 0;

    while (p < end) {
        while ((size_t)(end - p) >= 16u) {
            uint64_t a, b;
            memcpy(&a, p, sizeof a);
            memcpy(&b, p + 8, sizeof b);

            if ((a | b) & UINT64_C(0x8080808080808080))
                break;

            p += 16;
            count += 16;
        }

        while ((size_t)(end - p) >= 8u) {
            uint64_t word;
            memcpy(&word, p, sizeof word);

            if (word & UINT64_C(0x8080808080808080))
                break;

            p += 8;
            count += 8;
        }

        while (p < end && (unsigned char)*p < 0x80u) {
            ++p;
            ++count;
        }

        if (p >= end)
            break;

        int step = 1;
        (void)jaiUtf8Decode(p, end, &step);
        p += step;
        ++count;
    }

    return count;
}

size_t jaiUtf8Offset(const char *s, size_t len, size_t i) {
    if (s == NULL) return 0;

    const char *p = s;
    const char *const end = s + len;
    size_t seen = 0;

    while (p < end && seen < i) {
        size_t remaining = i - seen;

        while (remaining >= 8u && (size_t)(end - p) >= 8u) {
            uint64_t word;
            memcpy(&word, p, sizeof word);

            if (word & UINT64_C(0x8080808080808080))
                break;

            p += 8;
            seen += 8;
            remaining -= 8;
        }

        while (p < end && seen < i && (unsigned char)*p < 0x80u) {
            ++p;
            ++seen;
        }

        if (p >= end || seen >= i)
            break;

        int step = 1;
        (void)jaiUtf8Decode(p, end, &step);
        p += step;
        ++seen;
    }

    return seen == i ? (size_t)(p - s) : len;
}

bool jaiUtf8Validate(const char *s, size_t len) {
    if (len == 0) return true;
    if (s == NULL) return false;

    const char *p = s;
    const char *const end = s + len;

    while (p < end) {
        while ((size_t)(end - p) >= 8u) {
            uint64_t word;
            memcpy(&word, p, sizeof word);

            if (word & UINT64_C(0x8080808080808080))
                break;

            p += 8;
        }

        while (p < end && (unsigned char)*p < 0x80u)
            ++p;

        if (p >= end)
            break;

        int step = 1;
        if (jaiUtf8Decode(p, end, &step) < 0)
            return false;

        p += step;
    }

    return true;
}

char *jaiReadFile(const char *path, size_t *outLen) {
    if (outLen != NULL) *outLen = 0;
    if (path == NULL) return NULL;

    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;

    struct stat st;
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode)) {
        fclose(f);
        return NULL;
    }
    if ((uintmax_t)st.st_size > (uintmax_t)(SIZE_MAX - 64)) {
        fclose(f);
        return NULL;
    }

    size_t cap = (size_t)st.st_size + 2;
    if (cap < 64) cap = 64;
    char *buf = JAI_ALLOC(char, cap);
    size_t total = 0;

    for (;;) {
        if (total + 1 >= cap) {
            size_t newCap = cap > SIZE_MAX / 2 ? SIZE_MAX : cap * 2;
            if (newCap == cap) {
                JAI_FREE_ARRAY(char, buf, cap);
                fclose(f);
                return NULL;
            }
            buf = JAI_GROW_ARRAY(char, buf, cap, newCap);
            cap = newCap;
        }
        size_t got = fread(buf + total, 1, cap - 1 - total, f);
        total += got;
        if (got == 0) break;
    }

    if (ferror(f)) {
        JAI_FREE_ARRAY(char, buf, cap);
        fclose(f);
        return NULL;
    }
    fclose(f);

    buf[total] = '\0';
    if (cap != total + 1) {
        buf = JAI_GROW_ARRAY(char, buf, cap, total + 1);
    }
    if (outLen != NULL) *outLen = total;
    return buf;
}

bool jaiWriteFile(const char *path, const void *data, size_t len) {
    if (path == NULL) return false;
    if (data == NULL && len > 0) return false;

    FILE *f = fopen(path, "wb");
    if (f == NULL) return false;

    bool ok = (len == 0) || (fwrite(data, 1, len, f) == len);
    if (fclose(f) != 0) ok = false;
    return ok;
}

bool jaiPathReadable(const char *path) {
    return path != NULL && access(path, R_OK) == 0;
}

bool jaiPathIsDir(const char *path) {
    struct stat st;
    if (path == NULL) return false;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool makeOneDir(const char *path) {
    if (mkdir(path, 0777) == 0) return true;
    if (errno == EEXIST) return jaiPathIsDir(path);
    return false;
}

bool jaiMakeDirs(const char *path) {
    if (path == NULL || path[0] == '\0') return false;

    size_t len = strlen(path);
    if (len + 1 > JAI_MAX_PATH) return false;

    char buf[JAI_MAX_PATH];
    memcpy(buf, path, len + 1);

    for (size_t i = 1; i <= len; i++) {
        if (buf[i] != '/' && buf[i] != '\0') continue;
        char saved = buf[i];
        buf[i] = '\0';
        if (!makeOneDir(buf)) {
            buf[i] = saved;
            return false;
        }
        buf[i] = saved;
    }
    return jaiPathIsDir(path);
}

static bool pathStore(char *out, size_t outSize, const char *src, size_t len) {
    if (out == NULL || outSize == 0) return false;
    if (len + 1 > outSize) {
        out[0] = '\0';
        return false;
    }
    if (len > 0) memmove(out, src, len);
    out[len] = '\0';
    return true;
}

static bool pathPushNorm(char *dst, size_t dstSize, size_t *pos, const char *s) {
    for (const char *c = s; *c != '\0'; c++) {
        if (*c == '/' && *pos > 0 && dst[*pos - 1] == '/') continue;
        if (*pos + 1 >= dstSize) return false;
        dst[(*pos)++] = *c;
    }
    return true;
}

void jaiPathJoin(char *out, size_t outSize, const char *a, const char *b) {
    if (out == NULL || outSize == 0) return;

    char tmp[JAI_MAX_PATH];
    size_t pos = 0;

    if (b != NULL && b[0] == '/') a = NULL;

    bool haveA = a != NULL && a[0] != '\0';
    bool haveB = b != NULL && b[0] != '\0';

    if (haveA && !pathPushNorm(tmp, sizeof tmp, &pos, a)) { out[0] = '\0'; return; }
    if (haveA && haveB && tmp[pos - 1] != '/') {
        if (pos + 1 >= sizeof tmp) { out[0] = '\0'; return; }
        tmp[pos++] = '/';
    }
    if (haveB && !pathPushNorm(tmp, sizeof tmp, &pos, b)) { out[0] = '\0'; return; }

    while (pos > 1 && tmp[pos - 1] == '/') pos--;
    pathStore(out, outSize, tmp, pos);
}

void jaiPathDirname(char *out, size_t outSize, const char *path) {
    if (out == NULL || outSize == 0) return;
    if (path == NULL) { pathStore(out, outSize, ".", 1); return; }

    size_t len = strlen(path);
    size_t original = len;

    while (len > 0 && path[len - 1] == '/') len--;
    if (len == 0) {
        pathStore(out, outSize, original > 0 ? "/" : ".", 1);
        return;
    }
    while (len > 0 && path[len - 1] != '/') len--;
    if (len == 0) { pathStore(out, outSize, ".", 1); return; }
    while (len > 1 && path[len - 1] == '/') len--;

    pathStore(out, outSize, path, len);
}

void jaiPathBasename(char *out, size_t outSize, const char *path) {
    if (out == NULL || outSize == 0) return;
    if (path == NULL || path[0] == '\0') { pathStore(out, outSize, ".", 1); return; }

    size_t len = strlen(path);
    while (len > 0 && path[len - 1] == '/') len--;
    if (len == 0) { pathStore(out, outSize, "/", 1); return; }

    size_t start = len;
    while (start > 0 && path[start - 1] != '/') start--;

    pathStore(out, outSize, path + start, len - start);
}

bool jaiPathAbsolute(char *out, size_t outSize, const char *path) {
    if (out == NULL || outSize == 0) return false;
    out[0] = '\0';
    if (path == NULL) return false;

    char resolved[PATH_MAX];
    if (realpath(path, resolved) == NULL) return false;
    return pathStore(out, outSize, resolved, strlen(resolved));
}

double jaiClockMonotonic(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#if defined(__APPLE__) && defined(__aarch64__)
#include <pthread.h>
unsigned long jaiIsoKey;

void jaiIsoBindThread(JaiIsoCore *core) { pthread_setspecific((pthread_key_t)jaiIsoKey, core); }

__attribute__((constructor(101))) static void createIsolateKey(void) {
    pthread_key_t key;
    if (pthread_key_create(&key, NULL) != 0) abort();
    jaiIsoKey = (unsigned long)key;
}
#else
__thread JaiIsoCore *jaiIsoCur __attribute__((tls_model("initial-exec")));

void jaiIsoBindThread(JaiIsoCore *core) { jaiIsoCur = core; }
#endif
