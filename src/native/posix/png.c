// 8-bit PNG encode/decode for platforms without ImageIO: Up-filtered rows deflated in parallel strips, by
// libdeflate (dlopen) with the strips' bits joined into one stream when present, else zlib with sync flushes.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool jaiPosixPngEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int level,
                       uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixPngSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixPngDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);

#if !defined(__APPLE__) || defined(JAI_POSIX_CODECS)

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#include <zlib.h>

static struct {
    bool tried, ok;
    void *(*alloc_compressor)(int);
    size_t (*zlib_compress)(void *, const void *, size_t, void *, size_t);
    void (*free_compressor)(void *);
    void *(*alloc_decompressor)(void);
    int (*zlib_decompress)(void *, const void *, size_t, void *, size_t, size_t *);
    void (*free_decompressor)(void *);
    size_t (*deflate_compress)(void *, const void *, size_t, void *, size_t);
    uint32_t (*adler32)(uint32_t, const void *, size_t);
} D;

static bool loadDeflate(void) {
    if (D.tried) return D.ok;
    D.tried = true;
    void *h = dlopen("libdeflate.so.0", RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) h = dlopen("libdeflate.so", RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) return false;
#define SYM(field, name) *(void **)(&D.field) = dlsym(h, name)
    SYM(alloc_compressor, "libdeflate_alloc_compressor");
    SYM(zlib_compress, "libdeflate_zlib_compress");
    SYM(free_compressor, "libdeflate_free_compressor");
    SYM(alloc_decompressor, "libdeflate_alloc_decompressor");
    SYM(zlib_decompress, "libdeflate_zlib_decompress");
    SYM(free_decompressor, "libdeflate_free_decompressor");
    SYM(deflate_compress, "libdeflate_deflate_compress");
    SYM(adler32, "libdeflate_adler32");
#undef SYM
    D.ok = D.alloc_compressor && D.zlib_compress && D.free_compressor && D.alloc_decompressor &&
           D.zlib_decompress && D.free_decompressor;
    return D.ok;
}

static _Thread_local void *tCompressor;
static _Thread_local int tCompressorLevel = -1;
static _Thread_local void *tDecompressor;

static size_t compressZlib(const uint8_t *in, size_t n, uint8_t *out, size_t room, int level) {
    if (loadDeflate()) {
        if (tCompressorLevel != level) {
            if (tCompressor != NULL) D.free_compressor(tCompressor);
            tCompressor = D.alloc_compressor(level);
            tCompressorLevel = tCompressor != NULL ? level : -1;
        }
        if (tCompressor != NULL) return D.zlib_compress(tCompressor, in, n, out, room);
    }
    uLongf got = (uLongf)room;
    return compress2(out, &got, in, (uLong)n, level > 9 ? 9 : level) == Z_OK ? (size_t)got : 0;
}

static bool decompressZlib(const uint8_t *in, size_t n, uint8_t *out, size_t want) {
    if (loadDeflate()) {
        if (tDecompressor == NULL) tDecompressor = D.alloc_decompressor();
        size_t got = 0;
        if (tDecompressor != NULL) return D.zlib_decompress(tDecompressor, in, n, out, want, &got) == 0 && got == want;
    }
    uLongf got = (uLongf)want;
    return uncompress(out, &got, in, (uLong)n) == Z_OK && got == want;
}

static const uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | (uint32_t)p[3];
}

static size_t chunk(uint8_t *out, const char *type, const uint8_t *data, size_t n) {
    put32(out, (uint32_t)n);
    memcpy(out + 4, type, 4);
    if (n > 0 && data != out + 8) memmove(out + 8, data, n);
    put32(out + 8 + n, (uint32_t)crc32(0L, out + 4, (uInt)(n + 4)));
    return n + 12;
}

typedef struct {
    const uint8_t *in;
    size_t length;
    size_t bit;
    bool bad;
} Bits;

static int need(Bits *b, int n) {
    if (n == 0) return 0;
    if (b->bit + (size_t)n > b->length * 8) {
        b->bad = true;
        return 0;
    }
    size_t at = b->bit >> 3;
    uint32_t word = b->in[at];
    if (at + 1 < b->length) word |= (uint32_t)b->in[at + 1] << 8;
    if (at + 2 < b->length) word |= (uint32_t)b->in[at + 2] << 16;
    b->bit += (size_t)n;
    return (int)((word >> (b->bit - (size_t)n - at * 8)) & ((1u << n) - 1));
}

typedef struct {
    short count[16];
    short symbol[288];
} Huffman;

static bool construct(Huffman *h, const short *lengths, int n) {
    short offs[16];
    for (int len = 0; len < 16; len++) h->count[len] = 0;
    for (int s = 0; s < n; s++) h->count[lengths[s]]++;
    if (h->count[0] == n) return true;
    int left = 1;
    for (int len = 1; len < 16; len++) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return false;
    }
    offs[1] = 0;
    for (int len = 1; len < 15; len++) offs[len + 1] = (short)(offs[len] + h->count[len]);
    for (int s = 0; s < n; s++) {
        if (lengths[s] != 0) h->symbol[offs[lengths[s]]++] = (short)s;
    }
    return true;
}

static int decodeSymbol(Bits *b, const Huffman *h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
        code |= need(b, 1);
        if (b->bad) return -1;
        int count = h->count[len];
        if (code - count < first) return h->symbol[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    b->bad = true;
    return -1;
}

static const short kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                                       3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const short kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                     7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

static bool walkCodes(Bits *b, const Huffman *lit, const Huffman *dist) {
    for (;;) {
        int s = decodeSymbol(b, lit);
        if (s < 0 || b->bad) return false;
        if (s < 256) continue;
        if (s == 256) return true;
        s -= 257;
        if (s >= 29) return false;
        need(b, kLengthExtra[s]);
        int d = decodeSymbol(b, dist);
        if (d < 0 || d >= 30 || b->bad) return false;
        need(b, kDistExtra[d]);
        if (b->bad) return false;
    }
}

// Walk a raw deflate stream without inflating it: the bit where its final block's header starts and the
// bit just past its end-of-block code, so streams can be joined into one.
static bool deflateWalk(const uint8_t *in, size_t length, size_t *finalHeader, size_t *end) {
    static const short order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    Bits b = {in, length, 0, false};
    for (;;) {
        size_t header = b.bit;
        int last = need(&b, 1);
        int type = need(&b, 2);
        if (b.bad) return false;
        if (type == 0) {
            b.bit = (b.bit + 7) & ~(size_t)7;
            int len = need(&b, 16);
            int nlen = need(&b, 16);
            if (b.bad || (len ^ 0xFFFF) != nlen) return false;
            b.bit += (size_t)len * 8;
            if (b.bit > length * 8) return false;
        } else if (type == 1) {
            Huffman lit, dist;
            short l[288], dl[30];
            for (int s = 0; s < 288; s++) l[s] = (short)(s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8);
            for (int s = 0; s < 30; s++) dl[s] = 5;
            construct(&lit, l, 288);
            construct(&dist, dl, 30);
            if (!walkCodes(&b, &lit, &dist)) return false;
        } else if (type == 2) {
            int nlen = need(&b, 5) + 257, ndist = need(&b, 5) + 1, ncode = need(&b, 4) + 4;
            if (b.bad || nlen > 286 || ndist > 30) return false;
            short lengths[320];
            for (int i = 0; i < 19; i++) lengths[order[i]] = (short)(i < ncode ? need(&b, 3) : 0);
            Huffman code, lit, dist;
            if (b.bad || !construct(&code, lengths, 19)) return false;
            int at = 0;
            while (at < nlen + ndist) {
                int sym = decodeSymbol(&b, &code);
                if (sym < 0) return false;
                if (sym < 16) {
                    lengths[at++] = (short)sym;
                    continue;
                }
                short value = 0;
                int repeat;
                if (sym == 16) {
                    if (at == 0) return false;
                    value = lengths[at - 1];
                    repeat = 3 + need(&b, 2);
                } else if (sym == 17) {
                    repeat = 3 + need(&b, 3);
                } else {
                    repeat = 11 + need(&b, 7);
                }
                if (b.bad || at + repeat > nlen + ndist) return false;
                while (repeat-- > 0) lengths[at++] = value;
            }
            if (lengths[256] == 0) return false;
            if (!construct(&lit, lengths, nlen) || !construct(&dist, lengths + nlen, ndist)) return false;
            if (!walkCodes(&b, &lit, &dist)) return false;
        } else {
            return false;
        }
        if (last) {
            *finalHeader = header;
            *end = b.bit;
            return true;
        }
    }
}

// Append `nbits` bits of `src` (LSB first) at bit `*at` of `dst`, clearing bit `clear` of the source.
static void appendBits(uint8_t *dst, size_t *at, const uint8_t *src, size_t nbits, size_t clear) {
    size_t shift = *at & 7, base = *at >> 3;
    size_t bytes = (nbits + 7) >> 3;
    if (shift == 0) {
        memcpy(dst + base, src, bytes);
    } else {
        for (size_t i = 0; i < bytes; i++) {
            dst[base + i] |= (uint8_t)(src[i] << shift);
            dst[base + i + 1] = (uint8_t)(src[i] >> (8 - shift));
        }
    }
    if (clear != (size_t)-1) {
        size_t bit = *at + clear;
        dst[bit >> 3] &= (uint8_t)~(1u << (bit & 7));
    }
    *at += nbits;
    size_t tail = *at;
    if (tail & 7) dst[tail >> 3] &= (uint8_t)((1u << (tail & 7)) - 1);
}

static void filterRows(const uint8_t *pixels, int width, int channels, int bgr, int y0, int y1, uint8_t *raw) {
    size_t stride = (size_t)width * (size_t)channels, cn = (size_t)channels;
    bool swap = bgr && channels >= 3;
    for (int y = y0; y < y1; y++) {
        const uint8_t *src = pixels + (size_t)y * stride;
        const uint8_t *up = y > 0 ? src - stride : NULL;
        uint8_t *dst = raw + (size_t)(y - y0) * (stride + 1);
        dst[0] = up != NULL ? 2 : 0;
        if (!swap) {
            if (up == NULL) {
                memcpy(dst + 1, src, stride);
            } else {
                for (size_t x = 0; x < stride; x++) dst[1 + x] = (uint8_t)(src[x] - up[x]);
            }
            continue;
        }
        for (size_t x = 0; x < stride; x += cn) {
            for (size_t c = 0; c < cn; c++) {
                size_t from = c < 3 ? 2 - c : c;
                dst[1 + x + c] = (uint8_t)(src[x + from] - (up != NULL ? up[x + from] : 0));
            }
        }
    }
}

static pthread_mutex_t gPoolLock = PTHREAD_MUTEX_INITIALIZER;
static void *gPool[16];
static int gPoolLevel[16];
static int gPoolCount;

static void *takeCompressor(int level) {
    pthread_mutex_lock(&gPoolLock);
    for (int i = 0; i < gPoolCount; i++) {
        if (gPoolLevel[i] == level) {
            void *c = gPool[i];
            gPool[i] = gPool[gPoolCount - 1];
            gPoolLevel[i] = gPoolLevel[gPoolCount - 1];
            gPoolCount--;
            pthread_mutex_unlock(&gPoolLock);
            return c;
        }
    }
    pthread_mutex_unlock(&gPoolLock);
    return D.alloc_compressor(level);
}

static void giveCompressor(void *c, int level) {
    if (c == NULL) return;
    pthread_mutex_lock(&gPoolLock);
    if (gPoolCount < 16) {
        gPool[gPoolCount] = c;
        gPoolLevel[gPoolCount] = level;
        gPoolCount++;
        c = NULL;
    }
    pthread_mutex_unlock(&gPoolLock);
    if (c != NULL) D.free_compressor(c);
}

typedef struct {
    const uint8_t *pixels;
    int width, channels, bgr, level, y0, y1;
    bool last, ok, fast;
    uint8_t *packed;
    size_t packedLength;
    size_t rawLength;
    size_t finalHeader, endBit;
    uLong adler;
} Strip;

static void *runStrip(void *arg) {
    Strip *s = arg;
    s->ok = false;
    s->rawLength = ((size_t)s->width * (size_t)s->channels + 1) * (size_t)(s->y1 - s->y0);
    uint8_t *raw = malloc(s->rawLength);
    if (raw == NULL) return NULL;
    filterRows(s->pixels, s->width, s->channels, s->bgr, s->y0, s->y1, raw);
    s->adler = D.adler32 != NULL ? D.adler32(1, raw, s->rawLength)
                                 : adler32(adler32(0L, Z_NULL, 0), raw, (uInt)s->rawLength);
    if (s->fast) {
        size_t room = s->rawLength + s->rawLength / 8 + 1024;
        s->packed = malloc(room + 1);
        void *c = takeCompressor(s->level);
        if (s->packed != NULL && c != NULL) {
            s->packedLength = D.deflate_compress(c, raw, s->rawLength, s->packed, room);
            s->ok = s->packedLength > 0 &&
                    deflateWalk(s->packed, s->packedLength, &s->finalHeader, &s->endBit);
        }
        giveCompressor(c, s->level);
        free(raw);
        return NULL;
    }
    z_stream zs;
    memset(&zs, 0, sizeof zs);
    if (deflateInit2(&zs, s->level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        free(raw);
        return NULL;
    }
    size_t room = deflateBound(&zs, (uLong)s->rawLength) + 64;
    s->packed = malloc(room);
    if (s->packed != NULL) {
        zs.next_in = raw;
        zs.avail_in = (uInt)s->rawLength;
        zs.next_out = s->packed;
        zs.avail_out = (uInt)room;
        int rc = deflate(&zs, s->last ? Z_FINISH : Z_SYNC_FLUSH);
        s->ok = s->last ? rc == Z_STREAM_END : rc == Z_OK && zs.avail_in == 0;
        s->packedLength = room - zs.avail_out;
    }
    deflateEnd(&zs);
    free(raw);
    return NULL;
}

static size_t compressStrips(const uint8_t *pixels, int width, int height, int channels, int bgr, int level,
                             uint8_t *out, size_t room) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int count = (int)(cpus < 1 ? 1 : cpus > 8 ? 8 : cpus);
    if (count > height / 32) count = height / 32;
    if (count < 1) count = 1;
    bool fast = loadDeflate() && D.deflate_compress != NULL;
    static const int kLibdeflateLevel[10] = {0, 1, 1, 1, 2, 5, 6, 7, 10, 10};
    if (fast) level = kLibdeflateLevel[level < 0 ? 0 : level > 9 ? 9 : level];
    if (!fast && count < 2) {
        size_t rawSize = ((size_t)width * (size_t)channels + 1) * (size_t)height;
        uint8_t *raw = malloc(rawSize);
        if (raw == NULL) return 0;
        filterRows(pixels, width, channels, bgr, 0, height, raw);
        size_t n = compressZlib(raw, rawSize, out, room, level);
        free(raw);
        return n;
    }
    Strip strips[8];
    pthread_t threads[8];
    bool started[8] = {false};
    for (int i = 0; i < count; i++) {
        strips[i] = (Strip){pixels, width, channels, bgr, level, height * i / count, height * (i + 1) / count,
                            i == count - 1, false, fast, NULL, 0, 0, 0, 0, 0};
        if (i > 0) started[i] = pthread_create(&threads[i], NULL, runStrip, &strips[i]) == 0;
    }
    runStrip(&strips[0]);
    for (int i = 1; i < count; i++) {
        if (started[i]) {
            pthread_join(threads[i], NULL);
        } else {
            runStrip(&strips[i]);
        }
    }
    bool ok = room >= 6;
    size_t total = 0;
    for (int i = 0; i < count; i++) {
        ok = ok && strips[i].ok;
        total += strips[i].packedLength + 1;
    }
    ok = ok && total + 8 <= room;
    size_t at = 2;
    uLong adler = adler32(0L, Z_NULL, 0);
    if (ok) {
        out[0] = 0x78;
        out[1] = 0x01;
        size_t bit = 16;
        for (int i = 0; i < count; i++) {
            Strip *s = &strips[i];
            if (fast) {
                appendBits(out, &bit, s->packed, s->endBit, s->last ? (size_t)-1 : s->finalHeader);
            } else {
                appendBits(out, &bit, s->packed, s->packedLength * 8, (size_t)-1);
            }
            adler = adler32_combine(adler, s->adler, (z_off_t)s->rawLength);
        }
        at = (bit + 7) >> 3;
    }
    for (int i = 0; i < count; i++) free(strips[i].packed);
    if (!ok) return 0;
    put32(out + at, (uint32_t)adler);
    return at + 4;
}

bool jaiPosixPngEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int level,
                       uint8_t *out, size_t capacity, size_t *written) {
    if (width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) return false;
    size_t head = 8 + 25 + 12;
    if (capacity < head + 12 + 64) return false;
    int z = level < 0 ? 3 : level > 9 ? 9 : level;
    size_t packed = compressStrips(pixels, width, height, channels, bgr, z, out + head - 4, capacity - head - 12 - 4);
    if (packed == 0) return false;
    memcpy(out, kSignature, 8);
    uint8_t ihdr[13];
    put32(ihdr, (uint32_t)width);
    put32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8;
    ihdr[9] = channels == 1 ? 0 : channels == 3 ? 2 : 6;
    ihdr[10] = ihdr[11] = ihdr[12] = 0;
    chunk(out + 8, "IHDR", ihdr, 13);
    size_t idat = chunk(out + 33, "IDAT", out + head - 4, packed);
    chunk(out + 33 + idat, "IEND", NULL, 0);
    chunk(out + 33 + idat, "IEND", NULL, 0);
    *written = 33 + idat + 12;
    return true;
}

typedef struct {
    int width, height, channels;
    const uint8_t *idat;
    size_t idatLength;
    uint8_t *joined;
} PngInfo;

#define PNG_MAX_SIDE (1u << 24)
#define PNG_MAX_PIXELS ((uint64_t)1 << 28)

static bool readInfo(const uint8_t *data, size_t length, PngInfo *info, bool gather) {
    info->idat = NULL;
    info->idatLength = 0;
    info->joined = NULL;
    if (data == NULL || length < 33 || memcmp(data, kSignature, 8) != 0) return false;
    if (get32(data + 8) != 13 || memcmp(data + 12, "IHDR", 4) != 0) return false;
    const uint8_t *h = data + 16;
    uint32_t width = get32(h), height = get32(h + 4);
    if (width == 0 || height == 0 || width > PNG_MAX_SIDE || height > PNG_MAX_SIDE) return false;
    if ((uint64_t)width * (uint64_t)height > PNG_MAX_PIXELS) return false;
    if (h[8] != 8 || h[10] != 0 || h[11] != 0 || h[12] != 0) return false;
    int colour = h[9];
    info->channels = colour == 0 ? 1 : colour == 2 ? 3 : colour == 6 ? 4 : 0;
    if (info->channels == 0) return false;
    info->width = (int)width;
    info->height = (int)height;
    if (!gather) return true;
    size_t pos = 8, total = 0, parts = 0;
    while (length - pos >= 12) {
        size_t n = get32(data + pos);
        if (n > length - pos - 12) return false;
        if (memcmp(data + pos + 4, "IDAT", 4) == 0) {
            if (__builtin_add_overflow(total, n, &total)) return false;
            parts++;
            if (info->idat == NULL) info->idat = data + pos + 8;
        }
        pos += 12 + n;
        if (memcmp(data + pos - 12 - n + 4, "IEND", 4) == 0) break;
    }
    if (parts == 0 || total == 0) return false;
    if (parts == 1) {
        info->idatLength = total;
        return true;
    }
    info->joined = malloc(total);
    if (info->joined == NULL) return false;
    size_t at = 0;
    pos = 8;
    while (length - pos >= 12 && at < total) {
        size_t n = get32(data + pos);
        if (n > length - pos - 12) break;
        if (memcmp(data + pos + 4, "IDAT", 4) == 0) {
            if (n > total - at) break;
            memcpy(info->joined + at, data + pos + 8, n);
            at += n;
        }
        pos += 12 + n;
    }
    if (at != total) {
        free(info->joined);
        info->joined = NULL;
        return false;
    }
    info->idat = info->joined;
    info->idatLength = total;
    return true;
}

bool jaiPosixPngSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    PngInfo info;
    if (!readInfo(data, length, &info, false)) return false;
    *width = info.width;
    *height = info.height;
    *channels = info.channels;
    return true;
}

static uint8_t paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

bool jaiPosixPngDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    if (out == NULL || (channels != 1 && channels != 3 && channels != 4)) return false;
    PngInfo info;
    if (!readInfo(data, length, &info, true)) return false;
    size_t bpp = (size_t)info.channels, stride, rowBytes, rawSize, pixels, need, rowsSize;
    bool sized = !__builtin_mul_overflow((size_t)info.width, bpp, &stride) &&
                 !__builtin_add_overflow(stride, (size_t)1, &rowBytes) &&
                 !__builtin_mul_overflow(rowBytes, (size_t)info.height, &rawSize) &&
                 !__builtin_mul_overflow((size_t)info.width, (size_t)info.height, &pixels) &&
                 !__builtin_mul_overflow(pixels, (size_t)channels, &need) &&
                 !__builtin_mul_overflow(stride, (size_t)info.height, &rowsSize);
    if (!sized || stride < bpp || need > capacity) {
        free(info.joined);
        return false;
    }
    bool direct = (size_t)channels == bpp;
    uint8_t *raw = malloc(rawSize);
    uint8_t *rows = direct ? out : malloc(rowsSize);
    bool ok = raw != NULL && rows != NULL && decompressZlib(info.idat, info.idatLength, raw, rawSize);
    free(info.joined);
    for (int y = 0; ok && y < info.height; y++) {
        const uint8_t *src = raw + (size_t)y * (stride + 1);
        uint8_t *cur = rows + (size_t)y * stride;
        const uint8_t *up = y > 0 ? cur - stride : NULL;
        uint8_t filter = src[0];
        src++;
        switch (filter) {
        case 0: memcpy(cur, src, stride); break;
        case 1:
            memcpy(cur, src, bpp);
            for (size_t x = bpp; x < stride; x++) cur[x] = (uint8_t)(src[x] + cur[x - bpp]);
            break;
        case 2:
            if (up == NULL) {
                memcpy(cur, src, stride);
            } else {
                for (size_t x = 0; x < stride; x++) cur[x] = (uint8_t)(src[x] + up[x]);
            }
            break;
        case 3:
            for (size_t x = 0; x < stride; x++) {
                int a = x >= bpp ? cur[x - bpp] : 0, b = up ? up[x] : 0;
                cur[x] = (uint8_t)(src[x] + ((a + b) >> 1));
            }
            break;
        case 4:
            for (size_t x = 0; x < stride; x++) {
                int a = x >= bpp ? cur[x - bpp] : 0, b = up ? up[x] : 0, c = up && x >= bpp ? up[x - bpp] : 0;
                cur[x] = (uint8_t)(src[x] + paeth(a, b, c));
            }
            break;
        default: ok = false;
        }
    }
    free(raw);
    if (direct) {
        for (size_t i = 0; ok && bgr && bpp >= 3 && i < pixels; i++) {
            uint8_t *p = out + i * bpp, t = p[0];
            p[0] = p[2];
            p[2] = t;
        }
        return ok;
    }
    for (size_t i = 0; ok && i < pixels; i++) {
        const uint8_t *p = rows + i * bpp;
        uint8_t *q = out + i * (size_t)channels;
        uint8_t r = p[0], g = bpp >= 3 ? p[1] : p[0], b = bpp >= 3 ? p[2] : p[0];
        uint8_t a = bpp == 4 ? p[3] : 255;
        if (channels == 1) {
            q[0] = bpp == 1 ? p[0] : (uint8_t)((299 * r + 587 * g + 114 * b + 500) / 1000);
            continue;
        }
        q[0] = bgr ? b : r;
        q[1] = g;
        q[2] = bgr ? r : b;
        if (channels == 4) q[3] = a;
    }
    free(rows);
    return ok;
}

#else

typedef int JaiPosixPngUnit;

#endif
