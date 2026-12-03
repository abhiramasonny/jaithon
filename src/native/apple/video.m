// Hardware video encode (AVAssetWriter over VideoToolbox) fed from render targets or RGBA pixels, and frame extraction.

#include "gpu_internal.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <VideoToolbox/VideoToolbox.h>

#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#define V_INFLIGHT 6
#define V_TIMESCALE 90000

static char gVideoErr[512];

static void vfail(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(gVideoErr, sizeof gVideoErr, fmt, args);
    va_end(args);
}

const char *jaiVideoError(void) { return gVideoErr; }

static const char kVideoMsl[] = "#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void videoFromTexture(texture2d<float, access::read> src [[texture(0)]],\n"
    "                             texture2d<float, access::write> dst [[texture(1)]],\n"
    "                             uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
    "    uint2 s = min(gid, uint2(src.get_width() - 1, src.get_height() - 1));\n"
    "    dst.write(src.read(s), gid);\n"
    "}\n";

static id<MTLComputePipelineState> gVideoPipe;

static bool ensureVideoPipe(void) {
    if (gVideoPipe != nil) return true;
    if (!ensureDevice()) {
        vfail("no Metal device is available");
        return false;
    }
    NSError *error = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:@(kVideoMsl) options:nil error:&error];
    id<MTLFunction> fn = [lib newFunctionWithName:@"videoFromTexture"];
    if (fn != nil) gVideoPipe = [gDevice newComputePipelineStateWithFunction:fn error:&error];
    if (gVideoPipe == nil) {
        vfail("the video shader did not compile: %s", error != nil ? [[error localizedDescription] UTF8String] : "unknown");
        return false;
    }
    return true;
}

@interface JaiVideo : NSObject {
  @public
    AVAssetWriter *writer;
    AVAssetWriterInput *input;
    AVAssetWriterInputPixelBufferAdaptor *adaptor;
    dispatch_queue_t queue;
    dispatch_semaphore_t inflight;
    int srcW, srcH, outW, outH;
    double fps;
    double last;
    int64_t count;
    _Atomic bool failed;
    bool closed;
    char error[256];
}
@end
@implementation JaiVideo
@end

static NSString *transferFunction(void) {
    if (@available(macOS 15.0, *)) return AVVideoTransferFunction_IEC_sRGB;
    return AVVideoTransferFunction_ITU_R_709_2;
}

static CFStringRef bufferTransfer(void) {
    if (@available(macOS 15.0, *)) return kCVImageBufferTransferFunction_sRGB;
    return kCVImageBufferTransferFunction_ITU_R_709_2;
}

static NSString *codecType(int codec) { return codec == 1 ? AVVideoCodecTypeH264 : AVVideoCodecTypeHEVC; }

void *jaiVideoOpen(const char *path, int width, int height, double fps, int codec, double quality, int64_t bitrate) {
    @autoreleasepool {
        if (width < 1 || height < 1 || width > 16384 || height > 16384) {
            vfail("video size %dx%d is out of range", width, height);
            return NULL;
        }
        if (!(fps > 0.0) || fps > 1000.0) {
            vfail("fps must be in (0, 1000]");
            return NULL;
        }
        NSString *file = @(path);
        NSString *ext = [[file pathExtension] lowercaseString];
        NSString *fileType = [ext isEqualToString:@"mov"] ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
        [[NSFileManager defaultManager] removeItemAtPath:file error:nil];
        NSError *error = nil;
        AVAssetWriter *w = [AVAssetWriter assetWriterWithURL:[NSURL fileURLWithPath:file] fileType:fileType error:&error];
        if (w == nil) {
            vfail("cannot create %s: %s", path, [[error localizedDescription] UTF8String]);
            return NULL;
        }
        int outW = (width + 1) & ~1, outH = (height + 1) & ~1;
        NSMutableDictionary *props = [NSMutableDictionary dictionary];
        props[AVVideoExpectedSourceFrameRateKey] = @(fps);
        props[AVVideoAllowFrameReorderingKey] = @NO;
        if (bitrate > 0) props[AVVideoAverageBitRateKey] = @(bitrate);
        else props[AVVideoQualityKey] = @(quality < 0.0 ? 0.0 : quality > 1.0 ? 1.0 : quality);
        NSDictionary *color = @{
            AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey : transferFunction(),
            AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
        };
        NSDictionary *settings = @{
            AVVideoCodecKey : codecType(codec),
            AVVideoWidthKey : @(outW),
            AVVideoHeightKey : @(outH),
            AVVideoColorPropertiesKey : color,
            AVVideoCompressionPropertiesKey : props,
            AVVideoEncoderSpecificationKey : @{(__bridge NSString *)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder : @YES},
        };
        if (![w canApplyOutputSettings:settings forMediaType:AVMediaTypeVideo]) {
            vfail("this machine cannot encode %s at %dx%d with those settings", codec == 1 ? "h264" : "hevc", outW, outH);
            return NULL;
        }
        AVAssetWriterInput *in = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
        in.expectsMediaDataInRealTime = NO;
        NSDictionary *pool = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferWidthKey : @(outW),
            (id)kCVPixelBufferHeightKey : @(outH),
            (id)kCVPixelBufferMetalCompatibilityKey : @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        AVAssetWriterInputPixelBufferAdaptor *ad =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:in
                                                                             sourcePixelBufferAttributes:pool];
        if (![w canAddInput:in]) {
            vfail("the writer rejected the video input");
            return NULL;
        }
        [w addInput:in];
        if (![w startWriting]) {
            vfail("cannot start writing %s: %s", path, [[[w error] localizedDescription] UTF8String]);
            return NULL;
        }
        [w startSessionAtSourceTime:kCMTimeZero];
        JaiVideo *v = [[JaiVideo alloc] init];
        v->writer = w;
        v->input = in;
        v->adaptor = ad;
        v->queue = dispatch_queue_create("jaithon.video", DISPATCH_QUEUE_SERIAL);
        v->inflight = dispatch_semaphore_create(V_INFLIGHT);
        v->srcW = width;
        v->srcH = height;
        v->outW = outW;
        v->outH = outH;
        v->fps = fps;
        v->last = -1.0;
        return (__bridge_retained void *)v;
    }
}

static bool checkWriter(JaiVideo *v) {
    if (v->closed) {
        vfail("the video writer is closed");
        return false;
    }
    if (atomic_load(&v->failed)) {
        vfail("%s", v->error);
        return false;
    }
    if (v->writer.status == AVAssetWriterStatusFailed) {
        vfail("encoding failed: %s", [[[v->writer error] localizedDescription] UTF8String]);
        return false;
    }
    return true;
}

static bool nextTime(JaiVideo *v, double seconds, CMTime *out) {
    double t = seconds < 0.0 ? (double)v->count / v->fps : seconds;
    if (t <= v->last) {
        vfail("frame times must increase (%.6f after %.6f)", t, v->last);
        return false;
    }
    v->last = t;
    *out = CMTimeMake((int64_t)llround(t * V_TIMESCALE), V_TIMESCALE);
    return true;
}

static void enqueueAppend(JaiVideo *v, CVPixelBufferRef buffer, CMTime pts, id<MTLCommandBuffer> cmd) {
    v->count++;
    dispatch_async(v->queue, ^{
      if (cmd != nil) [cmd waitUntilCompleted];
      bool ok = cmd == nil || cmd.status == MTLCommandBufferStatusCompleted;
      if (!ok && !atomic_load(&v->failed)) {
          snprintf(v->error, sizeof v->error, "the video blit failed: %s", [[[cmd error] localizedDescription] UTF8String]);
          atomic_store(&v->failed, true);
      }
      while (ok && !v->input.isReadyForMoreMediaData && v->writer.status == AVAssetWriterStatusWriting) usleep(200);
      if (ok && v->writer.status == AVAssetWriterStatusWriting) {
          if (![v->adaptor appendPixelBuffer:buffer withPresentationTime:pts] && !atomic_load(&v->failed)) {
              snprintf(v->error, sizeof v->error, "encoding failed: %s", [[[v->writer error] localizedDescription] UTF8String]);
              atomic_store(&v->failed, true);
          }
      }
      CVPixelBufferRelease(buffer);
      dispatch_semaphore_signal(v->inflight);
    });
}

static CVPixelBufferRef takeBuffer(JaiVideo *v) {
    dispatch_semaphore_wait(v->inflight, DISPATCH_TIME_FOREVER);
    CVPixelBufferRef buffer = NULL;
    CVReturn r = CVPixelBufferPoolCreatePixelBuffer(NULL, v->adaptor.pixelBufferPool, &buffer);
    if (r != kCVReturnSuccess || buffer == NULL) {
        dispatch_semaphore_signal(v->inflight);
        vfail("cannot allocate a video frame (CoreVideo error %d)", r);
        return NULL;
    }
    CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, bufferTransfer(), kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    return buffer;
}

bool jaiVideoWriteTarget(void *writer, void *target, double seconds) {
    JaiVideo *v = (__bridge JaiVideo *)writer;
    @autoreleasepool {
        if (!checkWriter(v) || !ensureVideoPipe()) return false;
        id<MTLTexture> out = renderTargetOutput(target);
        if (out == nil) {
            vfail("only a finished offscreen target can be recorded");
            return false;
        }
        if ((int)out.width != v->srcW || (int)out.height != v->srcH) {
            vfail("the target is %dx%d but the video is %dx%d", (int)out.width, (int)out.height, v->srcW, v->srcH);
            return false;
        }
        CMTime pts;
        if (!nextTime(v, seconds, &pts)) return false;
        CVPixelBufferRef buffer = takeBuffer(v);
        if (buffer == NULL) return false;
        IOSurfaceRef surface = CVPixelBufferGetIOSurface(buffer);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:(NSUInteger)v->outW
                                                                                    height:(NSUInteger)v->outH
                                                                                 mipmapped:NO];
        d.usage = MTLTextureUsageShaderWrite;
        id<MTLTexture> dst = [gDevice newTextureWithDescriptor:d iosurface:surface plane:0];
        id<MTLTexture> src = [out newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
        if (dst == nil || src == nil) {
            CVPixelBufferRelease(buffer);
            dispatch_semaphore_signal(v->inflight);
            vfail("cannot wrap the video frame for the GPU");
            return false;
        }
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        [e setComputePipelineState:gVideoPipe];
        [e setTexture:src atIndex:0];
        [e setTexture:dst atIndex:1];
        [e dispatchThreads:MTLSizeMake((NSUInteger)v->outW, (NSUInteger)v->outH, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [e endEncoding];
        [cmd commit];
        enqueueAppend(v, buffer, pts, cmd);
        return true;
    }
}

bool jaiVideoWritePixels(void *writer, const uint32_t *rgba, int width, int height, double seconds) {
    JaiVideo *v = (__bridge JaiVideo *)writer;
    @autoreleasepool {
        if (!checkWriter(v)) return false;
        if (width != v->srcW || height != v->srcH) {
            vfail("the pixels are %dx%d but the video is %dx%d", width, height, v->srcW, v->srcH);
            return false;
        }
        CMTime pts;
        if (!nextTime(v, seconds, &pts)) return false;
        CVPixelBufferRef buffer = takeBuffer(v);
        if (buffer == NULL) return false;
        CVPixelBufferLockBaseAddress(buffer, 0);
        uint8_t *base = CVPixelBufferGetBaseAddress(buffer);
        size_t pitch = CVPixelBufferGetBytesPerRow(buffer);
        for (int y = 0; y < v->outH; y++) {
            const uint32_t *srow = rgba + (size_t)(y < height ? y : height - 1) * (size_t)width;
            uint32_t *drow = (uint32_t *)(void *)(base + (size_t)y * pitch);
            for (int x = 0; x < width; x++) {
                uint32_t p = srow[x];
                drow[x] = (p & 0xFF00FF00u) | ((p & 0xFFu) << 16) | ((p >> 16) & 0xFFu);
            }
            for (int x = width; x < v->outW; x++) drow[x] = drow[width - 1];
        }
        CVPixelBufferUnlockBaseAddress(buffer, 0);
        enqueueAppend(v, buffer, pts, nil);
        return true;
    }
}

int64_t jaiVideoClose(void *writer) {
    JaiVideo *v = (__bridge JaiVideo *)writer;
    @autoreleasepool {
        if (v->closed) return v->count;
        v->closed = true;
        dispatch_sync(v->queue, ^{
        });
        [v->input markAsFinished];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [v->writer finishWritingWithCompletionHandler:^{
          dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (atomic_load(&v->failed)) {
            vfail("%s", v->error);
            return -1;
        }
        if (v->writer.status != AVAssetWriterStatusCompleted) {
            vfail("finishing the video failed: %s", [[[v->writer error] localizedDescription] UTF8String]);
            return -1;
        }
        return v->count;
    }
}

void jaiVideoDrop(void *writer) {
    if (writer == NULL) return;
    JaiVideo *v = CFBridgingRelease(writer);
    if (!v->closed) {
        v->closed = true;
        dispatch_sync(v->queue, ^{
        });
        [v->input markAsFinished];
        [v->writer cancelWriting];
    }
}

static AVAssetTrack *videoTrack(AVURLAsset *asset) {
    NSArray<AVAssetTrack *> *tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
    return tracks.count > 0 ? tracks[0] : nil;
}

bool jaiVideoInfo(const char *path, double *out) {
    @autoreleasepool {
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path)] options:nil];
        AVAssetTrack *track = videoTrack(asset);
        if (track == nil) {
            vfail("%s has no video track", path);
            return false;
        }
        CGSize size = track.naturalSize;
        out[0] = size.width;
        out[1] = size.height;
        out[2] = CMTimeGetSeconds(asset.duration);
        out[3] = track.nominalFrameRate;
        return true;
    }
}

bool jaiVideoFrame(const char *path, double seconds, int width, int height, uint32_t *dst, int dstWidth, int dstHeight,
                   int x, int y) {
    @autoreleasepool {
        if (x < 0 || y < 0 || x + width > dstWidth || y + height > dstHeight || width < 1 || height < 1) {
            vfail("the %dx%d frame does not fit at (%d, %d) in %dx%d", width, height, x, y, dstWidth, dstHeight);
            return false;
        }
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path)] options:nil];
        AVAssetTrack *track = videoTrack(asset);
        if (track == nil) {
            vfail("%s has no video track", path);
            return false;
        }
        double fps = track.nominalFrameRate > 0 ? track.nominalFrameRate : 30.0;
        double last = CMTimeGetSeconds(asset.duration) - 0.5 / fps;
        if (seconds > last) seconds = last;
        if (seconds < 0.0) seconds = 0.0;
        AVAssetImageGenerator *gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        gen.appliesPreferredTrackTransform = YES;
        gen.requestedTimeToleranceBefore = kCMTimeZero;
        gen.requestedTimeToleranceAfter = kCMTimeZero;
        NSError *error = nil;
        CGImageRef image = [gen copyCGImageAtTime:CMTimeMakeWithSeconds(seconds, V_TIMESCALE) actualTime:NULL error:&error];
        if (image == NULL) {
            vfail("cannot read a frame at %.3f s: %s", seconds, error != nil ? [[error localizedDescription] UTF8String] : "unknown");
            return false;
        }
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(dst + (size_t)y * (size_t)dstWidth + (size_t)x, (size_t)width, (size_t)height, 8,
                                                 (size_t)dstWidth * 4, space,
                                                 (CGBitmapInfo)kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        if (ctx == NULL) {
            CGImageRelease(image);
            vfail("cannot make a bitmap context");
            return false;
        }
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
        CGContextRelease(ctx);
        CGImageRelease(image);
        for (int row = 0; row < height; row++) {
            uint32_t *p = dst + (size_t)(y + row) * (size_t)dstWidth + (size_t)x;
            for (int col = 0; col < width; col++) p[col] |= 0xFF000000u;
        }
        return true;
    }
}
