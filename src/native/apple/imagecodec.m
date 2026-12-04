// JPEG and PNG encode/decode of raw 8-bit pixel buffers through ImageIO, for image_transport and cv_bridge.

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "native/native.h"

#include <stdlib.h>
#include <string.h>

static CFStringRef typeFor(int format) { return format == 1 ? CFSTR("public.png") : CFSTR("public.jpeg"); }

bool jaiImageEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int format,
                    double quality, uint8_t *out, size_t capacity, size_t *written) {
    if (pixels == NULL || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) return false;
    @autoreleasepool {
        size_t n = (size_t)width * (size_t)height;
        const uint8_t *src = pixels;
        uint8_t *swapped = NULL;
        if (bgr && channels >= 3) {
            swapped = malloc(n * (size_t)channels);
            if (swapped == NULL) return false;
            for (size_t i = 0; i < n; i++) {
                const uint8_t *s = pixels + i * (size_t)channels;
                uint8_t *d = swapped + i * (size_t)channels;
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                if (channels == 4) d[3] = s[3];
            }
            src = swapped;
        }
        CGColorSpaceRef space = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB();
        CGBitmapInfo info = channels == 4 ? (CGBitmapInfo)kCGImageAlphaLast : (CGBitmapInfo)kCGImageAlphaNone;
        CFDataRef data = CFDataCreateWithBytesNoCopy(NULL, src, (CFIndex)(n * (size_t)channels), kCFAllocatorNull);
        CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
        CGImageRef image = CGImageCreate((size_t)width, (size_t)height, 8, (size_t)channels * 8,
                                         (size_t)width * (size_t)channels, space, info, provider, NULL, false,
                                         kCGRenderingIntentDefault);
        CFMutableDataRef encoded = CFDataCreateMutable(NULL, 0);
        CGImageDestinationRef dest = CGImageDestinationCreateWithData(encoded, typeFor(format), 1, NULL);
        bool ok = image != NULL && dest != NULL;
        if (ok) {
            NSDictionary *props = format == 1 ? @{} : @{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality : @(quality)};
            CGImageDestinationAddImage(dest, image, (__bridge CFDictionaryRef)props);
            ok = CGImageDestinationFinalize(dest);
        }
        if (ok) {
            size_t len = (size_t)CFDataGetLength(encoded);
            if (len > capacity) {
                *written = len;
                ok = false;
            } else {
                memcpy(out, CFDataGetBytePtr(encoded), len);
                *written = len;
            }
        }
        if (dest != NULL) CFRelease(dest);
        CFRelease(encoded);
        if (image != NULL) CGImageRelease(image);
        CGDataProviderRelease(provider);
        CFRelease(data);
        CGColorSpaceRelease(space);
        free(swapped);
        return ok;
    }
}

bool jaiImageDecodeSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    @autoreleasepool {
        CFDataRef bytes = CFDataCreateWithBytesNoCopy(NULL, data, (CFIndex)length, kCFAllocatorNull);
        CGImageSourceRef source = CGImageSourceCreateWithData(bytes, NULL);
        CFRelease(bytes);
        if (source == NULL) return false;
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        CFRelease(source);
        if (image == NULL) return false;
        *width = (int)CGImageGetWidth(image);
        *height = (int)CGImageGetHeight(image);
        CGColorSpaceModel model = CGColorSpaceGetModel(CGImageGetColorSpace(image));
        CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
        bool hasAlpha = alpha != kCGImageAlphaNone && alpha != kCGImageAlphaNoneSkipLast && alpha != kCGImageAlphaNoneSkipFirst;
        *channels = model == kCGColorSpaceModelMonochrome ? (hasAlpha ? 2 : 1) : (hasAlpha ? 4 : 3);
        CGImageRelease(image);
        return true;
    }
}

static bool copyStraightRgba(CGImageRef image, int bgr, uint8_t *out) {
    CGBitmapInfo order = CGImageGetBitmapInfo(image) & kCGBitmapByteOrderMask;
    if (CGImageGetBitsPerComponent(image) != 8 || CGImageGetBitsPerPixel(image) != 32 ||
        CGImageGetAlphaInfo(image) != kCGImageAlphaLast ||
        CGColorSpaceGetModel(CGImageGetColorSpace(image)) != kCGColorSpaceModelRGB ||
        (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big))
        return false;
    CFDataRef raw = CGDataProviderCopyData(CGImageGetDataProvider(image));
    if (raw == NULL) return false;
    size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image), stride = CGImageGetBytesPerRow(image);
    bool ok = (size_t)CFDataGetLength(raw) >= stride * (h - 1) + w * 4;
    const uint8_t *base = CFDataGetBytePtr(raw);
    for (size_t y = 0; ok && y < h; y++) {
        const uint8_t *s = base + y * stride;
        uint8_t *d = out + y * w * 4;
        for (size_t x = 0; x < w; x++, s += 4, d += 4) {
            d[0] = bgr ? s[2] : s[0];
            d[1] = s[1];
            d[2] = bgr ? s[0] : s[2];
            d[3] = s[3];
        }
    }
    CFRelease(raw);
    return ok;
}

bool jaiImageDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    if (channels != 1 && channels != 3 && channels != 4) return false;
    @autoreleasepool {
        CFDataRef bytes = CFDataCreateWithBytesNoCopy(NULL, data, (CFIndex)length, kCFAllocatorNull);
        CGImageSourceRef source = CGImageSourceCreateWithData(bytes, NULL);
        CFRelease(bytes);
        if (source == NULL) return false;
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        CFRelease(source);
        if (image == NULL) return false;
        size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image), n = w * h;
        if (capacity < n * (size_t)channels) {
            CGImageRelease(image);
            return false;
        }
        bool ok = true;
        if (channels == 4 && copyStraightRgba(image, bgr, out)) {
            CGImageRelease(image);
            return true;
        }
        if (channels == 1) {
            CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
            CGContextRef ctx = CGBitmapContextCreate(out, w, h, 8, w, gray, (CGBitmapInfo)kCGImageAlphaNone);
            if (ctx != NULL) {
                CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), image);
                CGContextRelease(ctx);
            } else {
                ok = false;
            }
            CGColorSpaceRelease(gray);
        } else {
            uint8_t *rgba = channels == 4 ? out : malloc(n * 4);
            CGColorSpaceRef rgb = CGColorSpaceCreateDeviceRGB();
            CGContextRef ctx = rgba != NULL ? CGBitmapContextCreate(rgba, w, h, 8, w * 4, rgb,
                                                                    (CGBitmapInfo)kCGImageAlphaPremultipliedLast)
                                            : NULL;
            if (ctx != NULL) {
                CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), image);
                CGContextRelease(ctx);
                for (size_t i = 0; i < n; i++) {
                    const uint8_t *s = rgba + i * 4;
                    uint8_t r = s[0], g = s[1], b = s[2], a = s[3];
                    uint8_t *d = out + i * (size_t)channels;
                    d[0] = bgr ? b : r;
                    d[1] = g;
                    d[2] = bgr ? r : b;
                    if (channels == 4) d[3] = a;
                }
            } else {
                ok = false;
            }
            CGColorSpaceRelease(rgb);
            if (channels == 3) free(rgba);
        }
        CGImageRelease(image);
        return ok;
    }
}
