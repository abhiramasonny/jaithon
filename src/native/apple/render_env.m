// HDR environment images for std.render (Radiance .hdr parsed here, OpenEXR through ImageIO) with the sun
// split out into an analytic light, and GPU-generated procedural PBR surface textures.

#include "render_internal.h"

#import <ImageIO/ImageIO.h>

static bool readLine(const uint8_t *p, size_t n, size_t *at, char *out, size_t cap) {
    size_t k = 0;
    while (*at < n && p[*at] != '\n') {
        if (k + 1 < cap) out[k++] = (char)p[*at];
        (*at)++;
    }
    if (*at >= n) return false;
    (*at)++;
    out[k] = '\0';
    return true;
}

static void rgbeToFloat(const uint8_t *e, float *o) {
    if (e[3] == 0) {
        o[0] = o[1] = o[2] = 0;
        return;
    }
    float f = ldexpf(1.0f, (int)e[3] - (128 + 8));
    o[0] = ((float)e[0] + 0.5f) * f;
    o[1] = ((float)e[1] + 0.5f) * f;
    o[2] = ((float)e[2] + 0.5f) * f;
}

static float *decodeRgbe(const uint8_t *p, size_t n, int *w, int *h) {
    size_t at = 0;
    char line[256];
    if (!readLine(p, n, &at, line, sizeof line) || strncmp(line, "#?", 2) != 0) return NULL;
    for (;;) {
        if (!readLine(p, n, &at, line, sizeof line)) return NULL;
        if (line[0] == '\0') break;
    }
    if (!readLine(p, n, &at, line, sizeof line)) return NULL;
    int W = 0, H = 0;
    if (sscanf(line, "-Y %d +X %d", &H, &W) != 2 || W <= 0 || H <= 0 || W > 32768 || H > 32768) return NULL;
    float *out = malloc((size_t)W * (size_t)H * 4 * sizeof(float));
    uint8_t *scan = malloc((size_t)W * 4);
    if (out == NULL || scan == NULL) {
        free(out);
        free(scan);
        return NULL;
    }
    for (int y = 0; y < H; y++) {
        if (at + 4 > n) goto fail;
        if (W >= 8 && W < 32768 && p[at] == 2 && p[at + 1] == 2 && (p[at + 2] & 0x80) == 0) {
            at += 4;
            for (int c = 0; c < 4; c++) {
                int x = 0;
                while (x < W) {
                    if (at >= n) goto fail;
                    int count = p[at++];
                    if (count > 128) {
                        count -= 128;
                        if (at >= n || x + count > W) goto fail;
                        uint8_t v = p[at++];
                        for (int i = 0; i < count; i++) scan[(x++) * 4 + c] = v;
                    } else {
                        if (count == 0 || at + (size_t)count > n || x + count > W) goto fail;
                        for (int i = 0; i < count; i++) scan[(x++) * 4 + c] = p[at++];
                    }
                }
            }
        } else {
            if (at + (size_t)W * 4 > n) goto fail;
            memcpy(scan, p + at, (size_t)W * 4);
            at += (size_t)W * 4;
        }
        for (int x = 0; x < W; x++) {
            float *o = out + ((size_t)y * W + x) * 4;
            rgbeToFloat(scan + x * 4, o);
            o[3] = 1.0f;
        }
    }
    free(scan);
    *w = W;
    *h = H;
    return out;
fail:
    free(scan);
    free(out);
    return NULL;
}

static float *decodeImageIOFloat(const void *data, size_t length, int *w, int *h) {
    CFDataRef bytes = CFDataCreate(NULL, data, (CFIndex)length);
    CGImageSourceRef src = bytes != NULL ? CGImageSourceCreateWithData(bytes, NULL) : NULL;
    NSDictionary *opts = @{(id)kCGImageSourceShouldAllowFloat : @YES};
    CGImageRef img = src != NULL ? CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)opts) : NULL;
    if (src != NULL) CFRelease(src);
    if (bytes != NULL) CFRelease(bytes);
    if (img == NULL) return NULL;
    size_t W = CGImageGetWidth(img), H = CGImageGetHeight(img);
    float *out = calloc(W * H * 4, sizeof(float));
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
    CGContextRef ctx = out != NULL ? CGBitmapContextCreate(out, W, H, 32, W * 16, cs,
                                                           kCGImageAlphaPremultipliedLast | kCGBitmapFloatComponents |
                                                               kCGBitmapByteOrder32Little)
                                   : NULL;
    if (ctx != NULL) {
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)W, (CGFloat)H), img);
        CGContextRelease(ctx);
    }
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    if (ctx == NULL) {
        free(out);
        return NULL;
    }
    *w = (int)W;
    *h = (int)H;
    return out;
}

static void extractSun(float *px, int W, int H, float clip, float *info) {
    double best = 0;
    int bx = 0, by = 0;
    for (int y = 0; y < H / 2; y++)
        for (int x = 0; x < W; x++) {
            float *p = px + ((size_t)y * W + x) * 4;
            double l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if (l > best) {
                best = l;
                bx = x;
                by = y;
            }
        }
    info[0] = (float)W;
    info[1] = (float)H;
    if (clip <= 0 || best < clip) return;
    double sum[3] = {0, 0, 0}, dir[3] = {0, 0, 0};
    int r = W / 32 + 2;
    for (int dy = -r; dy <= r; dy++) {
        int y = by + dy;
        if (y < 0 || y >= H) continue;
        double theta = ((double)y + 0.5) / H * M_PI;
        double solid = (2.0 * M_PI / W) * (M_PI / H) * sin(theta);
        for (int dx = -r; dx <= r; dx++) {
            int x = ((bx + dx) % W + W) % W;
            float *p = px + ((size_t)y * W + x) * 4;
            double l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if (l <= clip) continue;
            double k = (l - clip) / l;
            double phi = (0.5 - ((double)x + 0.5) / W) * 2.0 * M_PI;
            double d[3] = {sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)};
            for (int c = 0; c < 3; c++) {
                double e = p[c] * k * solid;
                sum[c] += e;
                p[c] = (float)(p[c] * (1.0 - k));
            }
            for (int c = 0; c < 3; c++) dir[c] += d[c] * l * solid;
        }
    }
    double len = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (len <= 0) return;
    for (int c = 0; c < 3; c++) {
        info[2 + c] = (float)(-dir[c] / len);
        info[5 + c] = (float)sum[c];
    }
}

void *jaiRenderTextureHdr(const void *data, size_t length, float clipSun, float *info) {
    if (!jrEnsure()) return NULL;
    @autoreleasepool {
        int W = 0, H = 0;
        float *px = decodeRgbe(data, length, &W, &H);
        if (px == NULL) px = decodeImageIOFloat(data, length, &W, &H);
        if (px == NULL) {
            jrFail("the image did not decode as Radiance .hdr or OpenEXR");
            return NULL;
        }
        for (int i = 0; i < 9; i++) info[i] = 0;
        extractSun(px, W, H, clipSun, info);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                     width:(NSUInteger)W
                                                                                    height:(NSUInteger)H
                                                                                 mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> t = [gDevice newTextureWithDescriptor:d];
        if (t == nil) {
            free(px);
            jrFail("no room for a %dx%d HDR image", W, H);
            return NULL;
        }
        [t replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)W, (NSUInteger)H)
             mipmapLevel:0
               withBytes:px
             bytesPerRow:(NSUInteger)W * 16];
        free(px);
        return (__bridge_retained void *)t;
    }
}

bool jaiRenderTextureProcedural(int kind, int size, uint32_t seed, const float *params, void **out) {
    if (!jrEnsure()) return false;
    @autoreleasepool {
        id<MTLLibrary> lib = jrHqLibrary();
        if (lib == nil) return false;
        id<MTLComputePipelineState> k = jrComputePipe(lib, @"texGen");
        if (k == nil) return false;
        id<MTLTexture> tex[3];
        for (int i = 0; i < 3; i++) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:(NSUInteger)size
                                                                                        height:(NSUInteger)size
                                                                                     mipmapped:YES];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
            tex[i] = [gDevice newTextureWithDescriptor:d];
            if (tex[i] == nil) return jrFail("no room for a %d texture", size);
        }
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> c = [cmd computeCommandEncoder];
        [c setComputePipelineState:k];
        for (int i = 0; i < 3; i++) [c setTexture:tex[i] atIndex:(NSUInteger)i];
        simd_uint4 u = simd_make_uint4((uint32_t)size, (uint32_t)kind, seed, 0);
        simd_float4 p = simd_make_float4(params[0], params[1], params[2], params[3]);
        [c setBytes:&u length:sizeof u atIndex:0];
        [c setBytes:&p length:sizeof p atIndex:1];
        [c dispatchThreads:MTLSizeMake((NSUInteger)size, (NSUInteger)size, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [c endEncoding];
        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
        for (int i = 0; i < 3; i++) [b generateMipmapsForTexture:tex[i]];
        [b endEncoding];
        [cmd commit];
        id<MTLTexture> albedo = [tex[0] newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
        out[0] = (__bridge_retained void *)albedo;
        out[1] = (__bridge_retained void *)tex[1];
        out[2] = (__bridge_retained void *)tex[2];
        return true;
    }
}
