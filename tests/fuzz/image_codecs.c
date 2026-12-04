// Mutation fuzzer for the posix PNG and JPEG decoders (src/native/posix): build it with ASan and UBSan
// (`make image-fuzz`) and every mutated file must decode or be refused without a sanitizer report.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zlib.h>

bool jaiPosixPngEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int level,
                       uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixPngSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixPngDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);
bool jaiPosixJpegEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, double quality,
                        uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixJpegSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixJpegDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);

static uint64_t state = 0x9E3779B97F4A7C15u;

static uint32_t next(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint32_t)state;
}

static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static size_t rawPng(uint8_t *out, size_t room, int width, int height, int colour) {
    int cn = colour == 0 ? 1 : colour == 2 ? 3 : 4;
    size_t rawSize = ((size_t)width * (size_t)cn + 1) * (size_t)height;
    uint8_t *raw = malloc(rawSize);
    for (size_t i = 0; i < rawSize; i++) raw[i] = (uint8_t)next();
    for (int y = 0; y < height; y++) raw[(size_t)y * ((size_t)width * (size_t)cn + 1)] = (uint8_t)(next() % 6);
    uLongf packed = (uLongf)(room - 64);
    compress2(out + 41, &packed, raw, (uLong)rawSize, 1);
    free(raw);
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    memcpy(out, sig, 8);
    put32(out + 8, 13);
    memcpy(out + 12, "IHDR", 4);
    put32(out + 16, (uint32_t)width);
    put32(out + 20, (uint32_t)height);
    out[24] = 8;
    out[25] = (uint8_t)colour;
    out[26] = out[27] = out[28] = 0;
    put32(out + 29, (uint32_t)crc32(0, out + 12, 17));
    put32(out + 33, (uint32_t)packed);
    memcpy(out + 37, "IDAT", 4);
    put32(out + 41 + packed, 0);
    size_t at = 45 + packed;
    put32(out + at, 0);
    memcpy(out + at + 4, "IEND", 4);
    put32(out + at + 8, 0);
    return at + 12;
}

static void mutate(uint8_t *data, size_t *length, size_t room) {
    int edits = 1 + (int)(next() % 4);
    for (int e = 0; e < edits && *length > 0; e++) {
        size_t at = next() % *length;
        switch (next() % 7) {
        case 0: data[at] ^= (uint8_t)(1u << (next() % 8)); break;
        case 1: data[at] = (uint8_t)next(); break;
        case 2: *length = at; break;
        case 3:
            if (at + 4 <= *length) put32(data + at, next() % 2 ? next() : next() % 4096);
            break;
        case 4:
            if (*length > 24) put32(data + 16 + 4 * (next() % 2), next() % 3 ? next() % 70000 : next());
            break;
        case 5:
            if (*length > 26) data[24 + next() % 2] = (uint8_t)(next() % 20);
            break;
        default:
            if (*length + 16 < room) {
                memmove(data + at + 16, data + at, *length - at);
                for (int k = 0; k < 16; k++) data[at + k] = (uint8_t)next();
                *length += 16;
            }
        }
    }
}

int main(int argc, char **argv) {
    long rounds = argc > 1 ? atol(argv[1]) : 100000;
    size_t room = 1 << 20;
    uint8_t *seed = malloc(room), *work = malloc(room), *out = malloc((size_t)1 << 22);
    long decoded = 0, refused = 0;
    for (long i = 0; i < rounds; i++) {
        size_t length;
        int width = 1 + (int)(next() % 40), height = 1 + (int)(next() % 30);
        int kind = (int)(next() % 4);
        if (kind == 3) {
            uint8_t px[40 * 30 * 3];
            for (size_t k = 0; k < sizeof px; k++) px[k] = (uint8_t)next();
            if (!jaiPosixJpegEncode(px, width, height, 3, 0, 0.8, seed, room, &length)) length = 0;
        } else if (kind == 2) {
            uint8_t px[40 * 30 * 4];
            for (size_t k = 0; k < sizeof px; k++) px[k] = (uint8_t)next();
            int cn = (int)(next() % 3);
            cn = cn == 0 ? 1 : cn == 1 ? 3 : 4;
            if (!jaiPosixPngEncode(px, width, height, cn, 0, 1, seed, room, &length)) length = 0;
        } else {
            int colour = (int)(next() % 3);
            length = rawPng(seed, room, width, height, colour == 0 ? 0 : colour == 1 ? 2 : 6);
        }
        memcpy(work, seed, length);
        int mode = (int)(next() % 4);
        if (mode == 1 && length > 33) {
            size_t head = 33;
            mutate(work, &head, 33);
            if (head < 33) length = head;
        } else if (mode >= 2) {
            mutate(work, &length, room);
        }
        uint8_t *copy = malloc(length ? length : 1);
        memcpy(copy, work, length);
        int w = 0, h = 0, c = 0;
        bool png = jaiPosixPngSize(copy, length, &w, &h, &c);
        bool jpeg = !png && jaiPosixJpegSize(copy, length, &w, &h, &c);
        int want = (int)(next() % 3);
        want = want == 0 ? 1 : want == 1 ? 3 : 4;
        size_t capacity = (png || jpeg) && (size_t)w * (size_t)h * (size_t)want <= ((size_t)1 << 22)
                              ? (size_t)w * (size_t)h * (size_t)want
                              : (size_t)(next() % 4096);
        bool ok = png ? jaiPosixPngDecode(copy, length, want, (int)(next() % 2), out, capacity)
                      : jaiPosixJpegDecode(copy, length, want, (int)(next() % 2), out, capacity);
        if (ok) {
            decoded++;
        } else {
            refused++;
        }
        free(copy);
    }
    printf("image codec fuzz: %ld files, %ld decoded, %ld refused, no sanitizer reports\n", rounds, decoded, refused);
    free(seed);
    free(work);
    free(out);
    return 0;
}
