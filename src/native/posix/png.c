// 8-bit PNG encode/decode for platforms without ImageIO: filtering in C, deflate through libdeflate
// (opened with dlopen) when the system has it, zlib otherwise; large images deflate in parallel strips.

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

static void filterRows(const uint8_t *pixels, int width, int channels, int bgr, int y0, int y1, uint8_t *raw) {
    size_t stride = (size_t)width * (size_t)channels, cn = (size_t)channels;
    for (int y = y0; y < y1; y++) {
        const uint8_t *src = pixels + (size_t)y * stride;
        uint8_t *dst = raw + (size_t)(y - y0) * (stride + 1);
        dst[0] = 1;
        if (bgr && channels >= 3) {
            uint8_t pr = 0, pg = 0, pb = 0, pa = 0;
            for (size_t x = 0; x < stride; x += cn) {
                uint8_t r = src[x + 2], g = src[x + 1], b = src[x];
                dst[1 + x] = (uint8_t)(r - pr);
                dst[2 + x] = (uint8_t)(g - pg);
                dst[3 + x] = (uint8_t)(b - pb);
                pr = r;
                pg = g;
                pb = b;
                if (cn == 4) {
                    dst[4 + x] = (uint8_t)(src[x + 3] - pa);
                    pa = src[x + 3];
                }
            }
        } else {
            memcpy(dst + 1, src, cn);
            for (size_t x = cn; x < stride; x++) dst[1 + x] = (uint8_t)(src[x] - src[x - cn]);
        }
    }
}

typedef struct {
    const uint8_t *pixels;
    int width, channels, bgr, level, y0, y1;
    bool last, ok;
    uint8_t *packed;
    size_t packedLength;
    size_t rawLength;
    uLong adler;
} Strip;

static void *runStrip(void *arg) {
    Strip *s = arg;
    s->ok = false;
    s->rawLength = ((size_t)s->width * (size_t)s->channels + 1) * (size_t)(s->y1 - s->y0);
    uint8_t *raw = malloc(s->rawLength);
    if (raw == NULL) return NULL;
    filterRows(s->pixels, s->width, s->channels, s->bgr, s->y0, s->y1, raw);
    s->adler = adler32(adler32(0L, Z_NULL, 0), raw, (uInt)s->rawLength);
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
    if (count < 2) {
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
                            i == count - 1, false, NULL, 0, 0, 0};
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
    size_t at = 0;
    bool ok = room >= 6;
    if (ok) {
        out[0] = 0x78;
        out[1] = 0x01;
        at = 2;
    }
    uLong adler = adler32(0L, Z_NULL, 0);
    for (int i = 0; i < count; i++) {
        ok = ok && strips[i].ok && at + strips[i].packedLength + 4 <= room;
        if (ok) {
            memcpy(out + at, strips[i].packed, strips[i].packedLength);
            at += strips[i].packedLength;
            adler = adler32_combine(adler, strips[i].adler, (z_off_t)strips[i].rawLength);
        }
        free(strips[i].packed);
    }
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
