// JPEG encode/decode for platforms without ImageIO: the system libjpeg (libjpeg-turbo), opened with dlopen.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool jaiPosixJpegEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, double quality,
                        uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixJpegSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixJpegDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);

#if (!defined(__APPLE__) || defined(JAI_POSIX_CODECS)) && defined(__has_include)
#if __has_include(<jpeglib.h>)
#define JAI_HAVE_JPEGLIB 1
#endif
#endif

#ifdef JAI_HAVE_JPEGLIB

#include <dlfcn.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

typedef struct {
    struct jpeg_error_mgr base;
    jmp_buf jump;
} JpegError;

static struct {
    bool tried, ok;
    struct jpeg_error_mgr *(*std_error)(struct jpeg_error_mgr *);
    void (*create_compress)(j_compress_ptr, int, size_t);
    void (*set_defaults)(j_compress_ptr);
    void (*set_quality)(j_compress_ptr, int, boolean);
    void (*mem_dest)(j_compress_ptr, unsigned char **, unsigned long *);
    void (*start_compress)(j_compress_ptr, boolean);
    JDIMENSION (*write_scanlines)(j_compress_ptr, JSAMPARRAY, JDIMENSION);
    void (*finish_compress)(j_compress_ptr);
    void (*destroy_compress)(j_compress_ptr);
    void (*create_decompress)(j_decompress_ptr, int, size_t);
    void (*mem_src)(j_decompress_ptr, const unsigned char *, unsigned long);
    int (*read_header)(j_decompress_ptr, boolean);
    boolean (*start_decompress)(j_decompress_ptr);
    JDIMENSION (*read_scanlines)(j_decompress_ptr, JSAMPARRAY, JDIMENSION);
    boolean (*finish_decompress)(j_decompress_ptr);
    void (*destroy_decompress)(j_decompress_ptr);
} J;

static bool loadJpeg(void) {
    if (J.tried) return J.ok;
    J.tried = true;
    const char *names[] = {"libjpeg.so.8", "libjpeg.so", "libjpeg.so.62"};
    void *h = NULL;
    for (size_t i = 0; i < sizeof names / sizeof names[0] && h == NULL; i++) h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) return false;
#define SYM(field, name) *(void **)(&J.field) = dlsym(h, name)
    SYM(std_error, "jpeg_std_error");
    SYM(create_compress, "jpeg_CreateCompress");
    SYM(set_defaults, "jpeg_set_defaults");
    SYM(set_quality, "jpeg_set_quality");
    SYM(mem_dest, "jpeg_mem_dest");
    SYM(start_compress, "jpeg_start_compress");
    SYM(write_scanlines, "jpeg_write_scanlines");
    SYM(finish_compress, "jpeg_finish_compress");
    SYM(destroy_compress, "jpeg_destroy_compress");
    SYM(create_decompress, "jpeg_CreateDecompress");
    SYM(mem_src, "jpeg_mem_src");
    SYM(read_header, "jpeg_read_header");
    SYM(start_decompress, "jpeg_start_decompress");
    SYM(read_scanlines, "jpeg_read_scanlines");
    SYM(finish_decompress, "jpeg_finish_decompress");
    SYM(destroy_decompress, "jpeg_destroy_decompress");
#undef SYM
    J.ok = J.std_error && J.create_compress && J.set_defaults && J.set_quality && J.mem_dest && J.start_compress &&
           J.write_scanlines && J.finish_compress && J.destroy_compress && J.create_decompress && J.mem_src &&
           J.read_header && J.start_decompress && J.read_scanlines && J.finish_decompress && J.destroy_decompress;
    return J.ok;
}

static void onError(j_common_ptr info) {
    JpegError *e = (JpegError *)info->err;
    longjmp(e->jump, 1);
}

static void quiet(j_common_ptr info) { (void)info; }

static J_COLOR_SPACE spaceFor(int channels, int bgr) {
    if (channels == 1) return JCS_GRAYSCALE;
#ifdef JCS_EXTENSIONS
    if (channels == 4) return bgr ? JCS_EXT_BGRA : JCS_EXT_RGBA;
    return bgr ? JCS_EXT_BGR : JCS_RGB;
#else
    return channels == 3 && !bgr ? JCS_RGB : JCS_UNKNOWN;
#endif
}

bool jaiPosixJpegEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, double quality,
                        uint8_t *out, size_t capacity, size_t *written) {
    J_COLOR_SPACE space = spaceFor(channels, bgr);
    if (!loadJpeg() || space == JCS_UNKNOWN) return false;
    struct jpeg_compress_struct c;
    JpegError err;
    unsigned char *mem = NULL;
    unsigned long memLength = 0;
    c.err = J.std_error(&err.base);
    err.base.error_exit = onError;
    err.base.output_message = quiet;
    if (setjmp(err.jump)) {
        J.destroy_compress(&c);
        free(mem);
        return false;
    }
    J.create_compress(&c, JPEG_LIB_VERSION, sizeof c);
    J.mem_dest(&c, &mem, &memLength);
    c.image_width = (JDIMENSION)width;
    c.image_height = (JDIMENSION)height;
    c.input_components = channels;
    c.in_color_space = space;
    J.set_defaults(&c);
    J.set_quality(&c, (int)(quality * 100.0 + 0.5), TRUE);
    J.start_compress(&c, TRUE);
    size_t stride = (size_t)width * (size_t)channels;
    while (c.next_scanline < c.image_height) {
        JSAMPROW row = (JSAMPROW)(pixels + (size_t)c.next_scanline * stride);
        J.write_scanlines(&c, &row, 1);
    }
    J.finish_compress(&c);
    J.destroy_compress(&c);
    bool ok = memLength <= capacity;
    if (ok) memcpy(out, mem, memLength);
    *written = memLength;
    free(mem);
    return ok;
}

bool jaiPosixJpegSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    if (!loadJpeg() || length < 3 || data[0] != 0xFF || data[1] != 0xD8) return false;
    struct jpeg_decompress_struct d;
    JpegError err;
    d.err = J.std_error(&err.base);
    err.base.error_exit = onError;
    err.base.output_message = quiet;
    if (setjmp(err.jump)) {
        J.destroy_decompress(&d);
        return false;
    }
    J.create_decompress(&d, JPEG_LIB_VERSION, sizeof d);
    J.mem_src(&d, data, (unsigned long)length);
    J.read_header(&d, TRUE);
    if (d.image_width == 0 || d.image_height == 0 || (uint64_t)d.image_width * d.image_height > ((uint64_t)1 << 28)) {
        J.destroy_decompress(&d);
        return false;
    }
    *width = (int)d.image_width;
    *height = (int)d.image_height;
    *channels = d.num_components == 1 ? 1 : 3;
    J.destroy_decompress(&d);
    return true;
}

bool jaiPosixJpegDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    J_COLOR_SPACE space = spaceFor(channels, bgr);
    if (!loadJpeg() || space == JCS_UNKNOWN || length < 3 || data[0] != 0xFF || data[1] != 0xD8) return false;
    struct jpeg_decompress_struct d;
    JpegError err;
    d.err = J.std_error(&err.base);
    err.base.error_exit = onError;
    err.base.output_message = quiet;
    if (setjmp(err.jump)) {
        J.destroy_decompress(&d);
        return false;
    }
    J.create_decompress(&d, JPEG_LIB_VERSION, sizeof d);
    J.mem_src(&d, data, (unsigned long)length);
    J.read_header(&d, TRUE);
    if (out == NULL || d.image_width == 0 || d.image_height == 0 ||
        (uint64_t)d.image_width * d.image_height * (uint64_t)channels > capacity) {
        J.destroy_decompress(&d);
        return false;
    }
    d.out_color_space = space;
    J.start_decompress(&d);
    size_t stride = (size_t)d.output_width * (size_t)channels;
    if (stride * d.output_height > capacity || d.output_components != channels) {
        J.destroy_decompress(&d);
        return false;
    }
    while (d.output_scanline < d.output_height) {
        JSAMPROW row = (JSAMPROW)(out + (size_t)d.output_scanline * stride);
        J.read_scanlines(&d, &row, 1);
    }
    J.finish_decompress(&d);
    J.destroy_decompress(&d);
    return true;
}

#elif !defined(__APPLE__) || defined(JAI_POSIX_CODECS)

bool jaiPosixJpegEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, double quality,
                        uint8_t *out, size_t capacity, size_t *written) {
    (void)pixels; (void)width; (void)height; (void)channels; (void)bgr; (void)quality;
    (void)out; (void)capacity; (void)written;
    return false;
}

bool jaiPosixJpegSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    (void)data; (void)length; (void)width; (void)height; (void)channels;
    return false;
}

bool jaiPosixJpegDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    (void)data; (void)length; (void)channels; (void)bgr; (void)out; (void)capacity;
    return false;
}

#else

typedef int JaiPosixJpegUnit;

#endif
