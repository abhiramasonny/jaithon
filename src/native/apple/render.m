// Metal renderer behind std.render: scenes, metallic-roughness shading, cascaded sun shadows, offscreen sensors
// and ray-traced lidar, on std.gpu's device and queue; work that writes std.gpu arrays becomes a launch slot.

#include "gpu_internal.h"

#import <ImageIO/ImageIO.h>
#import <QuartzCore/CAMetalLayer.h>
#include <simd/simd.h>
#include <sys/stat.h>

#include "render_shaders.h"

#define R_FRAMES 3
#define R_ALIGN 256
#define R_SHADOW_SIZE 2048
#define R_MAX_CASCADES 4
#define R_MAX_LIGHTS 64
#define R_ARENA_BYTES (1u << 20)
#define R_MAX_TARGET 16384

typedef struct {
    simd_float4x4 viewProj, view, invView, cascade[R_MAX_CASCADES];
    simd_float4 camPos, sunDir, sunColor, zenith, horizon, ground, splits, texel, shadow, misc, intr,
        viewport;
} FrameU;

typedef struct {
    simd_float4x4 model, normalM;
    simd_float4 base, emissive, params;
    simd_uint4 ids, counts;
} NodeU;

typedef struct {
    simd_float4 dst, src, k, p;
    simd_uint4 size, flags;
} RemapU;

typedef struct {
    simd_float4x4 pose;
    simd_float4 h, v, r;
    simd_uint4 n;
} LidarU;

typedef struct {
    float fx, fy, cx, cy;
    int w, h;
} Intr;

@interface JaiRMesh : NSObject {
  @public
    id<MTLBuffer> vb, ib;
    uint32_t vcount, icount;
    int prim;
    id<MTLAccelerationStructure> blas;
}
@end
@implementation JaiRMesh
@end

@interface JaiRNode : NSObject {
  @public
    JaiRMesh *mesh;
    id<MTLTexture> tex;
    simd_float4x4 model;
    JaiRenderMaterial mat;
    uint32_t inst, cls;
    bool perInstance, visible, alive;
    id<MTLBuffer> instances, colors, points;
    uint32_t instanceCount, instanceFormat, pointCount, pointStride, colorStride;
}
@end
@implementation JaiRNode
@end

@interface JaiRScene : NSObject {
  @public
    NSMutableArray<JaiRNode *> *nodes;
    NSMutableData *lights;
    int lightCount;
    JaiRenderEnv env;
    id<MTLAccelerationStructure> tlas;
    id<MTLBuffer> scratch;
}
@end
@implementation JaiRScene
@end

@interface JaiRFrame : NSObject {
  @public
    id<MTLCommandBuffer> cmd;
    id<MTLBuffer> arena;
    size_t used;
    int slot;
    NSMutableArray *keep;
    JaiRScene *nodeScene;
    NSMutableData *nodeOffsets;
    id<MTLBuffer> nodeBuffer;
}
@end
@implementation JaiRFrame
@end

@interface JaiRTarget : NSObject {
  @public
    CAMetalLayer *layer;
    id<CAMetalDrawable> drawable;
    id<MTLTexture> out, hdr, msaa, depth, shadow;
    MTLPixelFormat format;
    int w, h, samples;
    JaiRFrame *frame;
    bool shadowed;
    _Atomic double gpuMs;
}
@end
@implementation JaiRTarget
@end

typedef struct {
    id<MTLBuffer> buf;
    size_t off;
    void *ptr;
} Slice;

static char gErr[512];
static id<MTLLibrary> gLib;
static NSMutableDictionary *gPipes;
static id<MTLBinaryArchive> gArchive;
static NSURL *gArchiveUrl;
static bool gArchiveDirty;
static char gCacheDir[1024];
static int64_t gStats[8];
static dispatch_semaphore_t gSem;
static id<MTLBuffer> gArena[R_FRAMES];
static int gRing;
static id<MTLDepthStencilState> gDepthLess, gDepthRead, gDepthOff;
static id<MTLSamplerState> gLinear, gCompare;
static id<MTLTexture> gWhite, gNoShadow;
static id<MTLBuffer> gDummy;
static NSMutableDictionary<NSString *, id<MTLTexture>> *gSensorTex;
static id<MTLTexture> gSensorShadow;

static bool rfail(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(gErr, sizeof gErr, fmt, args);
    va_end(args);
    return false;
}

const char *jaiRenderError(void) { return gErr; }

bool jaiRenderAvailable(void) { return ensureDevice(); }

bool jaiRenderRaytracing(void) { return ensureDevice() && [gDevice supportsRaytracing]; }

void jaiRenderSetCacheDir(const char *dir) {
    snprintf(gCacheDir, sizeof gCacheDir, "%s", dir != NULL ? dir : "");
}

void jaiRenderCacheStats(int64_t *out, int count) {
    for (int i = 0; i < count && i < 8; i++) out[i] = __atomic_load_n(&gStats[i], __ATOMIC_RELAXED);
}

static uint64_t fnv64(const void *data, size_t n, uint64_t h) {
    const uint8_t *p = data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static void mkdirs(const char *path) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        mkdir(buf, 0755);
        *p = '/';
    }
    mkdir(buf, 0755);
}

static void openArchive(void) {
    const char *dir = gCacheDir[0] != '\0' ? gCacheDir : getenv("JAITHON_RENDER_CACHE");
    char fallback[1024];
    if (dir == NULL || dir[0] == '\0') {
        const char *home = getenv("HOME");
        if (home == NULL) return;
        snprintf(fallback, sizeof fallback, "%s/.cache/jaithon/render", home);
        dir = fallback;
    }
    mkdirs(dir);
    const char *name = [[gDevice name] UTF8String];
    NSString *os = [[NSProcessInfo processInfo] operatingSystemVersionString];
    uint64_t h = fnv64(kRenderMsl, sizeof kRenderMsl, 0xcbf29ce484222325ull);
    h = fnv64(name, strlen(name), h);
    h = fnv64([os UTF8String], strlen([os UTF8String]), h);
    NSString *path = [NSString stringWithFormat:@"%s/pipelines-%016llx.bin", dir, (unsigned long long)h];
    gArchiveUrl = [NSURL fileURLWithPath:path];
    MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError *error = nil;
    if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
        desc.url = gArchiveUrl;
        gArchive = [gDevice newBinaryArchiveWithDescriptor:desc error:&error];
        if (gArchive == nil) [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
    }
    if (gArchive == nil) {
        desc.url = nil;
        gArchive = [gDevice newBinaryArchiveWithDescriptor:desc error:&error];
    }
}

static void saveArchive(void) {
    if (!gArchiveDirty || gArchive == nil || gArchiveUrl == nil) return;
    gArchiveDirty = false;
    NSError *error = nil;
    [gArchive serializeToURL:gArchiveUrl error:&error];
}

static id<MTLTexture> makeTexture(MTLPixelFormat format, int w, int h, int samples, MTLStorageMode storage,
                                  MTLTextureUsage usage) {
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    d.pixelFormat = format;
    d.width = (NSUInteger)w;
    d.height = (NSUInteger)h;
    d.sampleCount = (NSUInteger)(samples > 1 ? samples : 1);
    d.storageMode = storage;
    d.usage = usage;
    return [gDevice newTextureWithDescriptor:d];
}

static bool ensureRender(void) {
    if (gLib != nil) return true;
    if (!ensureDevice()) return rfail("no Metal device is available");
    @autoreleasepool {
        double t0 = jaiClockMonotonic();
        NSError *error = nil;
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:@(kRenderMsl) options:options error:&error];
        if (lib == nil)
            return rfail("the render shaders did not compile: %s",
                         error != nil ? [[error localizedDescription] UTF8String] : "unknown error");
        gStats[3] = (int64_t)((jaiClockMonotonic() - t0) * 1e6);
        gPipes = [[NSMutableDictionary alloc] init];
        gSensorTex = [[NSMutableDictionary alloc] init];
        gSem = dispatch_semaphore_create(R_FRAMES);
        for (int i = 0; i < R_FRAMES; i++)
            gArena[i] = [gDevice newBufferWithLength:R_ARENA_BYTES options:MTLResourceStorageModeShared];
        gDummy = [gDevice newBufferWithLength:256 options:MTLResourceStorageModeShared];
        memset([gDummy contents], 0, 256);

        MTLDepthStencilDescriptor *ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        gDepthLess = [gDevice newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = NO;
        gDepthRead = [gDevice newDepthStencilStateWithDescriptor:ds];
        ds.depthCompareFunction = MTLCompareFunctionAlways;
        gDepthOff = [gDevice newDepthStencilStateWithDescriptor:ds];

        MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = MTLSamplerMinMagFilterLinear;
        sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.mipFilter = MTLSamplerMipFilterLinear;
        sd.sAddressMode = MTLSamplerAddressModeRepeat;
        sd.tAddressMode = MTLSamplerAddressModeRepeat;
        sd.maxAnisotropy = 8;
        gLinear = [gDevice newSamplerStateWithDescriptor:sd];
        MTLSamplerDescriptor *cd = [[MTLSamplerDescriptor alloc] init];
        cd.minFilter = MTLSamplerMinMagFilterLinear;
        cd.magFilter = MTLSamplerMinMagFilterLinear;
        cd.sAddressMode = MTLSamplerAddressModeClampToEdge;
        cd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        cd.compareFunction = MTLCompareFunctionLessEqual;
        gCompare = [gDevice newSamplerStateWithDescriptor:cd];

        gWhite = makeTexture(MTLPixelFormatRGBA8Unorm, 1, 1, 1, MTLStorageModeShared, MTLTextureUsageShaderRead);
        uint32_t white = 0xFFFFFFFFu;
        [gWhite replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&white bytesPerRow:4];
        MTLTextureDescriptor *nd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                       width:1
                                                                                      height:1
                                                                                   mipmapped:NO];
        nd.textureType = MTLTextureType2DArray;
        nd.storageMode = MTLStorageModePrivate;
        nd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        gNoShadow = [gDevice newTextureWithDescriptor:nd];
        gLib = lib;
        openArchive();
    }
    return true;
}

static id<MTLRenderPipelineState> renderPipe(NSString *key, void (^fill)(MTLRenderPipelineDescriptor *d)) {
    id<MTLRenderPipelineState> p = gPipes[key];
    if (p != nil) return p;
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    fill(d);
    NSError *error = nil;
    if (gArchive != nil) {
        d.binaryArchives = @[ gArchive ];
        p = [gDevice newRenderPipelineStateWithDescriptor:d
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&error];
        if (p != nil) gStats[1]++;
    }
    if (p == nil) {
        d.binaryArchives = nil;
        p = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
        if (p == nil) {
            rfail("pipeline %s did not build: %s", [key UTF8String],
                  error != nil ? [[error localizedDescription] UTF8String] : "unknown error");
            return nil;
        }
        gStats[0]++;
        gStats[2]++;
        if (gArchive != nil && [gArchive addRenderPipelineFunctionsWithDescriptor:d error:nil])
            gArchiveDirty = true;
    }
    gPipes[key] = p;
    return p;
}

static id<MTLComputePipelineState> computePipe(NSString *name) {
    id<MTLComputePipelineState> p = gPipes[name];
    if (p != nil) return p;
    MTLComputePipelineDescriptor *d = [[MTLComputePipelineDescriptor alloc] init];
    d.computeFunction = [gLib newFunctionWithName:name];
    NSError *error = nil;
    if (gArchive != nil) {
        d.binaryArchives = @[ gArchive ];
        p = [gDevice newComputePipelineStateWithDescriptor:d
                                                   options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                reflection:nil
                                                     error:&error];
        if (p != nil) gStats[1]++;
    }
    if (p == nil) {
        d.binaryArchives = nil;
        p = [gDevice newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
        if (p == nil) {
            rfail("kernel %s did not build: %s", [name UTF8String],
                  error != nil ? [[error localizedDescription] UTF8String] : "unknown error");
            return nil;
        }
        gStats[0]++;
        gStats[2]++;
        if (gArchive != nil && [gArchive addComputePipelineFunctionsWithDescriptor:d error:nil])
            gArchiveDirty = true;
    }
    gPipes[name] = p;
    return p;
}

static void blendOn(MTLRenderPipelineColorAttachmentDescriptor *c) {
    c.blendingEnabled = YES;
    c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    c.sourceAlphaBlendFactor = MTLBlendFactorOne;
    c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
}

static id<MTLRenderPipelineState> scenePipe(const char *kind, int samples) {
    NSString *key = [NSString stringWithFormat:@"%s/%d", kind, samples];
    return renderPipe(key, ^(MTLRenderPipelineDescriptor *d) {
        bool points = strcmp(kind, "points") == 0;
        bool sky = strcmp(kind, "sky") == 0;
        d.vertexFunction = [gLib newFunctionWithName:points ? @"vsPoints" : sky ? @"vsFull" : @"vsMain"];
        d.fragmentFunction = [gLib newFunctionWithName:points ? @"fsPoints" : sky ? @"fsSky" : @"fsPbr"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.rasterSampleCount = (NSUInteger)samples;
        if (strcmp(kind, "blend") == 0) blendOn(d.colorAttachments[0]);
        if (points) d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
    });
}

static id<MTLRenderPipelineState> shadowPipe(void) {
    return renderPipe(@"shadow", ^(MTLRenderPipelineDescriptor *d) {
        d.vertexFunction = [gLib newFunctionWithName:@"vsShadow"];
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    });
}

static id<MTLRenderPipelineState> idsPipe(void) {
    return renderPipe(@"ids", ^(MTLRenderPipelineDescriptor *d) {
        d.vertexFunction = [gLib newFunctionWithName:@"vsMain"];
        d.fragmentFunction = [gLib newFunctionWithName:@"fsIds"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
        d.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
        d.colorAttachments[2].pixelFormat = MTLPixelFormatR32Uint;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    });
}

static id<MTLRenderPipelineState> postPipe(const char *kind, MTLPixelFormat format) {
    NSString *key = [NSString stringWithFormat:@"%s/%lu", kind, (unsigned long)format];
    return renderPipe(key, ^(MTLRenderPipelineDescriptor *d) {
        bool overlay = strcmp(kind, "overlay") == 0;
        d.vertexFunction = [gLib newFunctionWithName:overlay ? @"vsOverlay" : @"vsFull"];
        d.fragmentFunction = [gLib newFunctionWithName:overlay ? @"fsOverlay" : @"fsTonemap"];
        d.colorAttachments[0].pixelFormat = format;
        if (overlay) blendOn(d.colorAttachments[0]);
    });
}

static JaiRFrame *frameNew(void) {
    bool pending = false;
    @synchronized(gQueue) {
        pending = gAsyncCommands != nil;
    }
    if (pending) jaiGpuFlush();
    dispatch_semaphore_wait(gSem, DISPATCH_TIME_FOREVER);
    JaiRFrame *f = [[JaiRFrame alloc] init];
    f->slot = gRing;
    gRing = (gRing + 1) % R_FRAMES;
    f->arena = gArena[f->slot];
    f->used = 0;
    f->keep = [[NSMutableArray alloc] init];
    f->cmd = [gQueue commandBuffer];
    dispatch_semaphore_t sem = gSem;
    [f->cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
      if (done.status != MTLCommandBufferStatusCompleted) __atomic_fetch_add(&gStats[4], 1, __ATOMIC_RELAXED);
      dispatch_semaphore_signal(sem);
    }];
    return f;
}

static Slice arenaAlloc(JaiRFrame *f, size_t bytes) {
    size_t at = (f->used + R_ALIGN - 1) & ~(size_t)(R_ALIGN - 1);
    if (at + bytes > [f->arena length]) {
        size_t size = [f->arena length] * 2;
        while (size < bytes + R_ALIGN) size *= 2;
        [f->keep addObject:f->arena];
        f->arena = [gDevice newBufferWithLength:size options:MTLResourceStorageModeShared];
        gArena[f->slot] = f->arena;
        at = 0;
    }
    f->used = at + bytes;
    Slice s = {f->arena, at, (uint8_t *)[f->arena contents] + at};
    return s;
}

static simd_float4x4 fromRows(const float *m) {
    return simd_matrix_from_rows(simd_make_float4(m[0], m[1], m[2], m[3]), simd_make_float4(m[4], m[5], m[6], m[7]),
                                 simd_make_float4(m[8], m[9], m[10], m[11]),
                                 simd_make_float4(m[12], m[13], m[14], m[15]));
}

static simd_float4x4 normalMatrix(simd_float4x4 m) {
    simd_float3x3 u = simd_matrix(m.columns[0].xyz, m.columns[1].xyz, m.columns[2].xyz);
    simd_float3x3 n = simd_transpose(simd_inverse(u));
    return simd_matrix(simd_make_float4(n.columns[0], 0), simd_make_float4(n.columns[1], 0),
                       simd_make_float4(n.columns[2], 0), simd_make_float4(0, 0, 0, 1));
}

static Intr intrOf(const JaiRenderView *v) {
    Intr i = {v->fx, v->fy, v->cx, v->cy, v->width, v->height};
    return i;
}

static void viewProj(const JaiRenderView *v, Intr in, simd_float4x4 *view, simd_float4x4 *proj) {
    simd_float4x4 optical = simd_matrix_from_rows(simd_make_float4(0, -1, 0, 0), simd_make_float4(0, 0, -1, 0),
                                                  simd_make_float4(1, 0, 0, 0), simd_make_float4(0, 0, 0, 1));
    *view = simd_mul(optical, simd_inverse(fromRows(v->pose)));
    float n = v->nearZ, f = v->farZ, W = (float)in.w, H = (float)in.h;
    if (v->ortho) {
        float hh = v->orthoHeight * 0.5f, hw = hh * W / H;
        *proj = simd_matrix_from_rows(simd_make_float4(1.0f / hw, 0, 0, 0), simd_make_float4(0, -1.0f / hh, 0, 0),
                                      simd_make_float4(0, 0, 1.0f / (f - n), -n / (f - n)),
                                      simd_make_float4(0, 0, 0, 1));
    } else {
        *proj = simd_matrix_from_rows(simd_make_float4(2 * in.fx / W, 0, 2 * (in.cx + 0.5f) / W - 1, 0),
                                      simd_make_float4(0, -2 * in.fy / H, 1 - 2 * (in.cy + 0.5f) / H, 0),
                                      simd_make_float4(0, 0, f / (f - n), -f * n / (f - n)),
                                      simd_make_float4(0, 0, 1, 0));
    }
}

static simd_float3 v3(const float *p) { return simd_make_float3(p[0], p[1], p[2]); }

static void cascades(const JaiRenderView *v, Intr in, simd_float4x4 invView, const JaiRenderEnv *env, FrameU *u,
                     bool enabled) {
    int count = env->cascades < 1 ? 1 : env->cascades > R_MAX_CASCADES ? R_MAX_CASCADES : env->cascades;
    float n = v->nearZ, far = env->shadowDistance > 0 ? env->shadowDistance : 60.0f;
    if (far > v->farZ) far = v->farZ;
    simd_float3 d = simd_normalize(v3(env->sunDir));
    simd_float3 up = fabsf(d.z) < 0.99f ? simd_make_float3(0, 0, 1) : simd_make_float3(1, 0, 0);
    simd_float3 X = simd_normalize(simd_cross(d, up));
    simd_float3 Y = simd_cross(X, d);
    float prev = n;
    for (int c = 0; c < count; c++) {
        float t = (float)(c + 1) / (float)count;
        float split = 0.75f * n * powf(far / n, t) + 0.25f * (n + (far - n) * t);
        simd_float3 pts[8];
        int k = 0;
        for (int s = 0; s < 2; s++) {
            float z = s == 0 ? prev : split;
            for (int j = 0; j < 4; j++) {
                float x, y;
                if (v->ortho) {
                    float hh = v->orthoHeight * 0.5f, hw = hh * (float)in.w / (float)in.h;
                    x = (j & 1) ? hw : -hw;
                    y = (j & 2) ? hh : -hh;
                } else {
                    x = (((j & 1) ? (float)in.w - 0.5f : -0.5f) - in.cx) / in.fx * z;
                    y = (((j & 2) ? (float)in.h - 0.5f : -0.5f) - in.cy) / in.fy * z;
                }
                pts[k++] = simd_mul(invView, simd_make_float4(x, y, z, 1)).xyz;
            }
        }
        simd_float3 center = 0;
        for (int i = 0; i < 8; i++) center += pts[i] / 8.0f;
        float r = 0;
        for (int i = 0; i < 8; i++) r = fmaxf(r, simd_length(pts[i] - center));
        r = ceilf(r * 16.0f) / 16.0f;
        float texel = 2 * r / R_SHADOW_SIZE;
        float lx = floorf(simd_dot(center, X) / texel) * texel;
        float ly = floorf(simd_dot(center, Y) / texel) * texel;
        float back = fmaxf(r, 100.0f);
        float z0 = simd_dot(center, d) - r - back, depth = 2 * r + back;
        u->cascade[c] = simd_matrix_from_rows(simd_make_float4(X / r, -lx / r), simd_make_float4(Y / r, -ly / r),
                                              simd_make_float4(d / depth, -z0 / depth), simd_make_float4(0, 0, 0, 1));
        u->splits[c] = split;
        u->texel[c] = texel;
        prev = split;
    }
    u->shadow = simd_make_float4((float)count, env->shadowBias, 1.0f / R_SHADOW_SIZE, enabled ? 1.0f : 0.0f);
}

static Slice frameUniforms(JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, Intr in, bool shadowed) {
    Slice sl = arenaAlloc(f, sizeof(FrameU));
    FrameU *u = sl.ptr;
    memset(u, 0, sizeof *u);
    simd_float4x4 view, proj;
    viewProj(v, in, &view, &proj);
    u->view = view;
    u->viewProj = simd_mul(proj, view);
    u->invView = simd_inverse(view);
    u->camPos = simd_make_float4(v->pose[3], v->pose[7], v->pose[11], 1);
    const JaiRenderEnv *e = &s->env;
    simd_float3 sun = v3(e->sunDir);
    float sunPower = simd_length(v3(e->sunColor));
    u->sunDir = simd_make_float4(simd_length(sun) > 0 ? simd_normalize(sun) : simd_make_float3(0, 0, -1),
                                 sunPower > 0 ? 1.0f : 0.0f);
    u->sunColor = simd_make_float4(v3(e->sunColor), 0);
    u->zenith = simd_make_float4(v3(e->zenith), e->ambient);
    u->horizon = simd_make_float4(v3(e->horizon), 0);
    u->ground = simd_make_float4(v3(e->ground), 0);
    u->misc = simd_make_float4(v->exposure, (float)s->lightCount, v->nearZ, v->farZ);
    u->intr = simd_make_float4(in.fx, in.fy, in.cx, in.cy);
    u->viewport = simd_make_float4((float)in.w, (float)in.h, v->ortho ? 1.0f : 0.0f, 0);
    cascades(v, in, u->invView, e, u, shadowed && sunPower > 0);
    return sl;
}

static bool drawsTriangles(JaiRNode *n) { return n->mesh != nil && n->mesh->prim == 0; }

static void writeNodes(JaiRFrame *f, JaiRScene *s) {
    if (f->nodeScene == s) return;
    NSUInteger count = s->nodes.count;
    Slice sl = arenaAlloc(f, sizeof(NodeU) * (count ? count : 1));
    f->nodeScene = s;
    f->nodeBuffer = sl.buf;
    f->nodeOffsets = [NSMutableData dataWithLength:sizeof(size_t) * (count ? count : 1)];
    size_t *offs = [f->nodeOffsets mutableBytes];
    NodeU *u = sl.ptr;
    for (NSUInteger i = 0; i < count; i++) {
        JaiRNode *n = s->nodes[i];
        offs[i] = sl.off + i * sizeof(NodeU);
        NodeU *x = &u[i];
        memset(x, 0, sizeof *x);
        if (!n->alive) continue;
        x->model = n->model;
        x->normalM = normalMatrix(n->model);
        x->base = simd_make_float4(n->mat.base[0], n->mat.base[1], n->mat.base[2], n->mat.base[3]);
        x->emissive = simd_make_float4(v3(n->mat.emissive), n->mat.metallic);
        x->params = simd_make_float4(n->mat.roughness, n->tex != nil ? 1.0f : 0.0f, 0, n->mat.pointSize);
        x->ids = simd_make_uint4(n->inst, n->cls, n->perInstance ? 1u : 0u, n->mat.unlit ? 1u : 0u);
        x->counts = simd_make_uint4(n->pointStride, n->colorStride, n->colors != nil ? 1u : 0u,
                                    n->instances != nil ? n->instanceFormat : 0u);
    }
}

static void bindNode(id<MTLRenderCommandEncoder> e, JaiRFrame *f, JaiRNode *n, NSUInteger i) {
    size_t off = ((size_t *)[f->nodeOffsets mutableBytes])[i];
    [e setVertexBuffer:f->nodeBuffer offset:off atIndex:2];
    [e setFragmentBuffer:f->nodeBuffer offset:off atIndex:2];
    [e setVertexBuffer:n->instances != nil ? n->instances : gDummy offset:0 atIndex:3];
    [e setVertexBuffer:n->colors != nil ? n->colors : gDummy offset:0 atIndex:4];
}

static void drawMesh(id<MTLRenderCommandEncoder> e, JaiRNode *n) {
    JaiRMesh *m = n->mesh;
    NSUInteger instances = n->instances != nil ? n->instanceCount : 1;
    if (instances == 0 || m->icount == 0) return;
    [e setVertexBuffer:m->vb offset:0 atIndex:0];
    [e drawIndexedPrimitives:m->prim == 1 ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle
                  indexCount:m->icount
                   indexType:MTLIndexTypeUInt32
                 indexBuffer:m->ib
           indexBufferOffset:0
               instanceCount:instances];
}

enum { DRAW_OPAQUE, DRAW_BLEND, DRAW_SHADOW, DRAW_IDS, DRAW_POINTS };

static void drawNodes(id<MTLRenderCommandEncoder> e, JaiRFrame *f, JaiRScene *s, int mode) {
    NSUInteger count = s->nodes.count;
    for (NSUInteger i = 0; i < count; i++) {
        JaiRNode *n = s->nodes[i];
        if (!n->alive || !n->visible) continue;
        if (mode == DRAW_POINTS) {
            if (n->points == nil || n->pointCount == 0) continue;
            bindNode(e, f, n, i);
            [e setVertexBuffer:n->points offset:0 atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:n->pointCount];
            continue;
        }
        if (n->mesh == nil) continue;
        bool tri = drawsTriangles(n);
        bool translucent = n->mat.base[3] < 0.999f && !n->mat.unlit;
        if (mode == DRAW_OPAQUE && tri && translucent) continue;
        if (mode == DRAW_BLEND && (!tri || !translucent)) continue;
        if ((mode == DRAW_SHADOW || mode == DRAW_IDS) && !tri) continue;
        if (mode == DRAW_SHADOW && !n->mat.castShadows) continue;
        bindNode(e, f, n, i);
        if (mode == DRAW_OPAQUE || mode == DRAW_BLEND)
            [e setFragmentTexture:n->tex != nil ? n->tex : gWhite atIndex:0];
        drawMesh(e, n);
    }
}

static id<MTLTexture> shadowTexture(void) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                 width:R_SHADOW_SIZE
                                                                                height:R_SHADOW_SIZE
                                                                             mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = R_MAX_CASCADES;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [gDevice newTextureWithDescriptor:d];
}

static void encodeShadow(JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, Intr in, id<MTLTexture> map) {
    writeNodes(f, s);
    Slice base = frameUniforms(f, s, v, in, true);
    FrameU *u = base.ptr;
    int count = (int)u->shadow.x;
    id<MTLRenderPipelineState> pipe = shadowPipe();
    for (int c = 0; c < count; c++) {
        Slice sl = arenaAlloc(f, sizeof(FrameU));
        FrameU *cu = sl.ptr;
        *cu = *u;
        cu->viewProj = u->cascade[c];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = map;
        rp.depthAttachment.slice = (NSUInteger)c;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
        [e setLabel:@"shadow"];
        [e setRenderPipelineState:pipe];
        [e setDepthStencilState:gDepthLess];
        [e setCullMode:MTLCullModeNone];
        [e setDepthBias:1.0f slopeScale:2.0f clamp:0.01f];
        [e setVertexBuffer:sl.buf offset:sl.off atIndex:1];
        drawNodes(e, f, s, DRAW_SHADOW);
        [e endEncoding];
    }
}

static void encodeMain(JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, Intr in, int samples,
                       id<MTLTexture> msaa, id<MTLTexture> depth, id<MTLTexture> hdr, id<MTLTexture> shadow) {
    writeNodes(f, s);
    Slice fu = frameUniforms(f, s, v, in, shadow != nil);
    Slice lights = arenaAlloc(f, s->lightCount > 0 ? (size_t)s->lightCount * 64 : 64);
    if (s->lightCount > 0) memcpy(lights.ptr, [s->lights bytes], (size_t)s->lightCount * 64);
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    if (samples > 1) {
        rp.colorAttachments[0].texture = msaa;
        rp.colorAttachments[0].resolveTexture = hdr;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    } else {
        rp.colorAttachments[0].texture = hdr;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    }
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1.0;
    id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
    [e setLabel:@"main"];
    [e setVertexBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentBuffer:lights.buf offset:lights.off atIndex:3];
    [e setFragmentTexture:shadow != nil ? shadow : gNoShadow atIndex:1];
    [e setFragmentSamplerState:gLinear atIndex:0];
    [e setFragmentSamplerState:gCompare atIndex:1];
    [e setRenderPipelineState:scenePipe("sky", samples)];
    [e setDepthStencilState:gDepthOff];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setCullMode:MTLCullModeNone];
    [e setDepthStencilState:gDepthLess];
    [e setRenderPipelineState:scenePipe("opaque", samples)];
    drawNodes(e, f, s, DRAW_OPAQUE);
    [e setRenderPipelineState:scenePipe("points", samples)];
    drawNodes(e, f, s, DRAW_POINTS);
    [e setDepthStencilState:gDepthRead];
    [e setRenderPipelineState:scenePipe("blend", samples)];
    drawNodes(e, f, s, DRAW_BLEND);
    [e endEncoding];
}

static void encodeTonemap(JaiRFrame *f, id<MTLTexture> hdr, id<MTLTexture> out, float exposure) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = out;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
    [e setLabel:@"tonemap"];
    [e setRenderPipelineState:postPipe("tonemap", [out pixelFormat])];
    simd_float4 p = simd_make_float4(exposure > 0 ? exposure : 1.0f, 0, 0, 0);
    [e setFragmentBytes:&p length:sizeof p atIndex:0];
    [e setFragmentTexture:hdr atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
}

static void encodeIds(JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, Intr in, id<MTLTexture> depthOut,
                      id<MTLTexture> instOut, id<MTLTexture> clsOut, id<MTLTexture> zbuf) {
    writeNodes(f, s);
    Slice fu = frameUniforms(f, s, v, in, false);
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    id<MTLTexture> outs[3] = {depthOut, instOut, clsOut};
    for (int i = 0; i < 3; i++) {
        rp.colorAttachments[i].texture = outs[i];
        rp.colorAttachments[i].loadAction = MTLLoadActionClear;
        rp.colorAttachments[i].storeAction = MTLStoreActionStore;
        rp.colorAttachments[i].clearColor = MTLClearColorMake(i == 0 ? INFINITY : 0, 0, 0, 0);
    }
    rp.depthAttachment.texture = zbuf;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;
    id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
    [e setLabel:@"ids"];
    [e setRenderPipelineState:idsPipe()];
    [e setDepthStencilState:gDepthLess];
    [e setCullMode:MTLCullModeNone];
    [e setVertexBuffer:fu.buf offset:fu.off atIndex:1];
    drawNodes(e, f, s, DRAW_IDS);
    [e endEncoding];
}

void *jaiRenderMeshNew(const float *vertices, uint32_t vertexCount, const uint32_t *indices, uint32_t indexCount,
                       int primitive) {
    if (!ensureRender()) return NULL;
    @autoreleasepool {
        JaiRMesh *m = [[JaiRMesh alloc] init];
        size_t vbytes = (size_t)vertexCount * 32, ibytes = (size_t)indexCount * 4;
        m->vb = [gDevice newBufferWithBytes:vertexCount ? (const void *)vertices : (const void *)gErr
                                     length:vbytes ? vbytes : 32
                                    options:MTLResourceStorageModeShared];
        m->ib = [gDevice newBufferWithBytes:indexCount ? (const void *)indices : (const void *)gErr
                                     length:ibytes ? ibytes : 4
                                    options:MTLResourceStorageModeShared];
        if (m->vb == nil || m->ib == nil) {
            rfail("could not allocate %zu bytes of mesh", vbytes + ibytes);
            return NULL;
        }
        m->vcount = vertexCount;
        m->icount = indexCount;
        m->prim = primitive;
        return (__bridge_retained void *)m;
    }
}

void jaiRenderMeshFree(void *mesh) {
    if (mesh != NULL) CFBridgingRelease(mesh);
}

void *jaiRenderTextureNew(const void *data, size_t length) {
    if (!ensureRender()) return NULL;
    @autoreleasepool {
        CFDataRef bytes = CFDataCreate(NULL, data, (CFIndex)length);
        CGImageSourceRef source = bytes != NULL ? CGImageSourceCreateWithData(bytes, NULL) : NULL;
        CGImageRef image = source != NULL ? CGImageSourceCreateImageAtIndex(source, 0, NULL) : NULL;
        if (source != NULL) CFRelease(source);
        if (bytes != NULL) CFRelease(bytes);
        if (image == NULL) {
            rfail("the image did not decode as PNG or JPEG");
            return NULL;
        }
        size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
        uint8_t *pixels = calloc(w * h, 4);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = pixels != NULL ? CGBitmapContextCreate(pixels, w, h, 8, w * 4, space,
                                                                  (CGBitmapInfo)kCGImageAlphaPremultipliedLast)
                                          : NULL;
        if (ctx != NULL) CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), image);
        CGImageRelease(image);
        CGColorSpaceRelease(space);
        if (ctx == NULL) {
            free(pixels);
            rfail("no room to decode a %zux%zu image", w, h);
            return NULL;
        }
        CGContextRelease(ctx);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                     width:w
                                                                                    height:h
                                                                                 mipmapped:YES];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> t = [gDevice newTextureWithDescriptor:d];
        [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:pixels bytesPerRow:w * 4];
        free(pixels);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
        [b generateMipmapsForTexture:t];
        [b endEncoding];
        [cmd commit];
        return (__bridge_retained void *)t;
    }
}

void jaiRenderTextureFree(void *texture) {
    if (texture != NULL) CFBridgingRelease(texture);
}

void *jaiRenderSceneNew(void) {
    if (!ensureRender()) return NULL;
    JaiRScene *s = [[JaiRScene alloc] init];
    s->nodes = [[NSMutableArray alloc] init];
    s->lights = [[NSMutableData alloc] init];
    JaiRenderEnv env = {
        .sunDir = {-0.4f, -0.3f, -0.85f},
        .sunColor = {3.0f, 2.9f, 2.7f},
        .zenith = {0.25f, 0.45f, 0.85f},
        .horizon = {0.75f, 0.82f, 0.9f},
        .ground = {0.25f, 0.23f, 0.2f},
        .ambient = 1.0f,
        .shadowDistance = 60.0f,
        .shadowBias = 0.0005f,
        .cascades = 3,
    };
    s->env = env;
    return (__bridge_retained void *)s;
}

void jaiRenderSceneFree(void *scene) {
    if (scene != NULL) CFBridgingRelease(scene);
}

static JaiRNode *nodeAt(void *scene, int node) {
    JaiRScene *s = (__bridge JaiRScene *)scene;
    if (s == nil || node < 0 || node >= (int)s->nodes.count) {
        rfail("no node %d in this scene", node);
        return nil;
    }
    JaiRNode *n = s->nodes[(NSUInteger)node];
    if (!n->alive) {
        rfail("node %d was removed", node);
        return nil;
    }
    return n;
}

int jaiRenderNodeAdd(void *scene, void *mesh) {
    JaiRScene *s = (__bridge JaiRScene *)scene;
    JaiRNode *n = [[JaiRNode alloc] init];
    n->mesh = (__bridge JaiRMesh *)mesh;
    n->model = matrix_identity_float4x4;
    JaiRenderMaterial m = {{0.8f, 0.8f, 0.8f, 1.0f}, {0, 0, 0}, 0.0f, 0.5f, 4.0f, 1.0f, 0, 1};
    n->mat = m;
    n->visible = true;
    n->alive = true;
    n->inst = (uint32_t)s->nodes.count + 1;
    [s->nodes addObject:n];
    return (int)s->nodes.count - 1;
}

bool jaiRenderNodeMatrix(void *scene, int node, const float *rowMajor16) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->model = fromRows(rowMajor16);
    return true;
}

bool jaiRenderNodeMaterial(void *scene, int node, const JaiRenderMaterial *m, void *texture) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->mat = *m;
    n->tex = (__bridge id<MTLTexture>)texture;
    return true;
}

bool jaiRenderNodeIds(void *scene, int node, uint32_t instanceId, uint32_t classId, bool perInstance) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->inst = instanceId;
    n->cls = classId;
    n->perInstance = perInstance;
    return true;
}

bool jaiRenderNodeVisible(void *scene, int node, bool visible) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->visible = visible;
    return true;
}

bool jaiRenderNodeInstances(void *scene, int node, void *buffer, uint32_t count, int format, void *colors) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->instances = (__bridge id<MTLBuffer>)buffer;
    n->instanceCount = count;
    n->instanceFormat = (uint32_t)format;
    n->colors = (__bridge id<MTLBuffer>)colors;
    return true;
}

bool jaiRenderNodePoints(void *scene, int node, void *buffer, uint32_t count, uint32_t stride, void *colors,
                         uint32_t colorStride) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->points = (__bridge id<MTLBuffer>)buffer;
    n->pointCount = count;
    n->pointStride = stride;
    n->colors = (__bridge id<MTLBuffer>)colors;
    n->colorStride = colorStride;
    return true;
}

bool jaiRenderNodeRemove(void *scene, int node) {
    JaiRNode *n = nodeAt(scene, node);
    if (n == nil) return false;
    n->alive = false;
    n->mesh = nil;
    n->tex = nil;
    n->instances = nil;
    n->colors = nil;
    n->points = nil;
    return true;
}

void jaiRenderSceneLights(void *scene, const float *lights, int count) {
    JaiRScene *s = (__bridge JaiRScene *)scene;
    if (count > R_MAX_LIGHTS) count = R_MAX_LIGHTS;
    [s->lights setLength:(NSUInteger)count * 64];
    if (count > 0) memcpy([s->lights mutableBytes], lights, (size_t)count * 64);
    s->lightCount = count;
}

void jaiRenderSceneEnv(void *scene, const JaiRenderEnv *env) {
    JaiRScene *s = (__bridge JaiRScene *)scene;
    s->env = *env;
}

static void sizeTarget(JaiRTarget *t, int w, int h) {
    if (t->w == w && t->h == h && t->hdr != nil) return;
    t->w = w;
    t->h = h;
    t->hdr = makeTexture(MTLPixelFormatRGBA16Float, w, h, 1, MTLStorageModePrivate,
                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    t->msaa = t->samples > 1 ? makeTexture(MTLPixelFormatRGBA16Float, w, h, t->samples, MTLStorageModeMemoryless,
                                           MTLTextureUsageRenderTarget)
                             : nil;
    t->depth = makeTexture(MTLPixelFormatDepth32Float, w, h, t->samples, MTLStorageModeMemoryless,
                           MTLTextureUsageRenderTarget);
    if (t->layer == nil)
        t->out = makeTexture(MTLPixelFormatRGBA8Unorm_sRGB, w, h, 1, MTLStorageModePrivate,
                             MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                                 MTLTextureUsagePixelFormatView);
}

id<MTLTexture> renderTargetOutput(void *target) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->layer != nil || t->frame != nil) return nil;
    return t->out;
}

void *jaiRenderTargetLayer(void *layer) {
    if (!ensureRender()) return NULL;
    if (layer == NULL) {
        rfail("the window has no Metal layer");
        return NULL;
    }
    JaiRTarget *t = [[JaiRTarget alloc] init];
    t->layer = (__bridge CAMetalLayer *)layer;
    t->layer.device = gDevice;
    t->layer.pixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
    t->layer.framebufferOnly = YES;
    t->layer.maximumDrawableCount = 3;
    t->format = MTLPixelFormatBGRA8Unorm_sRGB;
    t->samples = 4;
    t->shadow = shadowTexture();
    return (__bridge_retained void *)t;
}

void *jaiRenderTargetTexture(int width, int height, int samples) {
    if (!ensureRender()) return NULL;
    if (width <= 0 || height <= 0 || width > R_MAX_TARGET || height > R_MAX_TARGET) {
        rfail("target size %dx%d is out of range", width, height);
        return NULL;
    }
    JaiRTarget *t = [[JaiRTarget alloc] init];
    t->format = MTLPixelFormatRGBA8Unorm_sRGB;
    t->samples = samples > 1 ? 4 : 1;
    t->shadow = shadowTexture();
    sizeTarget(t, width, height);
    return (__bridge_retained void *)t;
}

void jaiRenderTargetFree(void *target) {
    if (target == NULL) return;
    JaiRTarget *t = CFBridgingRelease(target);
    if (t->frame != nil) {
        [t->frame->cmd commit];
        t->frame = nil;
    }
}

void jaiRenderTargetSize(void *target, int *width, int *height) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->layer != nil) {
        CGSize size = t->layer.bounds.size;
        CGFloat scale = t->layer.contentsScale;
        int w = (int)(size.width * scale), h = (int)(size.height * scale);
        if (w < 1) w = 1;
        if (h < 1) h = 1;
        *width = w;
        *height = h;
        return;
    }
    *width = t->w;
    *height = t->h;
}

bool jaiRenderFrameBegin(void *target) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame != nil) return rfail("a frame is already open on this target");
    @autoreleasepool {
        if (t->layer != nil) {
            int w, h;
            jaiRenderTargetSize(target, &w, &h);
            if (t->layer.drawableSize.width != w || t->layer.drawableSize.height != h)
                t->layer.drawableSize = CGSizeMake(w, h);
            sizeTarget(t, w, h);
            t->drawable = [t->layer nextDrawable];
            if (t->drawable == nil) return rfail("the window gave no drawable");
            t->out = t->drawable.texture;
        }
        t->frame = frameNew();
        t->shadowed = false;
    }
    return true;
}

static JaiRenderView fitView(const JaiRenderView *v, JaiRTarget *t) {
    JaiRenderView fit = *v;
    fit.width = t->w;
    fit.height = t->h;
    return fit;
}

bool jaiRenderPassShadow(void *target, void *scene, const JaiRenderView *view) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame == nil) return rfail("no frame is open on this target");
    @autoreleasepool {
        JaiRenderView v = fitView(view, t);
        encodeShadow(t->frame, (__bridge JaiRScene *)scene, &v, intrOf(&v), t->shadow);
        t->shadowed = true;
    }
    return true;
}

bool jaiRenderPassMain(void *target, void *scene, const JaiRenderView *view) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame == nil) return rfail("no frame is open on this target");
    @autoreleasepool {
        JaiRenderView v = fitView(view, t);
        encodeMain(t->frame, (__bridge JaiRScene *)scene, &v, intrOf(&v), t->samples, t->msaa, t->depth, t->hdr,
                   t->shadowed ? t->shadow : nil);
    }
    return true;
}

bool jaiRenderPassPost(void *target, float exposure) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame == nil) return rfail("no frame is open on this target");
    @autoreleasepool {
        encodeTonemap(t->frame, t->hdr, t->out, exposure);
    }
    return true;
}

bool jaiRenderPassOverlay(void *target, const uint32_t *argb, int width, int height, int x, int y) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame == nil) return rfail("no frame is open on this target");
    if (width <= 0 || height <= 0) return true;
    @autoreleasepool {
        JaiRFrame *f = t->frame;
        id<MTLTexture> tex = makeTexture(MTLPixelFormatBGRA8Unorm_sRGB, width, height, 1, MTLStorageModeShared,
                                         MTLTextureUsageShaderRead);
        [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)width, (NSUInteger)height)
               mipmapLevel:0
                 withBytes:argb
               bytesPerRow:(NSUInteger)width * 4];
        [f->keep addObject:tex];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = t->out;
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
        [e setLabel:@"overlay"];
        [e setRenderPipelineState:postPipe("overlay", [t->out pixelFormat])];
        simd_float4 r = simd_make_float4(2.0f * (float)x / (float)t->w - 1.0f, 1.0f - 2.0f * (float)y / (float)t->h,
                                         2.0f * (float)width / (float)t->w, 2.0f * (float)height / (float)t->h);
        [e setVertexBytes:&r length:sizeof r atIndex:0];
        [e setFragmentTexture:tex atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [e endEncoding];
    }
    return true;
}

static void noteGpuTime(JaiRFrame *f, JaiRTarget *t) {
    __weak JaiRTarget *weak = t;
    [f->cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
      JaiRTarget *strong = weak;
      if (strong != nil) strong->gpuMs = (done.GPUEndTime - done.GPUStartTime) * 1000.0;
    }];
}

bool jaiRenderFrameEnd(void *target, bool wait, double *gpuMs) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->frame == nil) return rfail("no frame is open on this target");
    @autoreleasepool {
        JaiRFrame *f = t->frame;
        t->frame = nil;
        noteGpuTime(f, t);
        if (t->drawable != nil) [f->cmd presentDrawable:t->drawable];
        t->drawable = nil;
        [f->cmd commit];
        saveArchive();
        if (wait) {
            [f->cmd waitUntilCompleted];
            t->gpuMs = (f->cmd.GPUEndTime - f->cmd.GPUStartTime) * 1000.0;
        }
        if (gpuMs != NULL) *gpuMs = t->gpuMs;
        if ([f->cmd status] == MTLCommandBufferStatusError)
            return rfail("the frame failed: %s", [[[f->cmd error] localizedDescription] UTF8String]);
    }
    return true;
}

int jaiRenderCapture(void *target, void *buffer, size_t bytes) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->layer != nil) {
        rfail("only offscreen targets can be captured");
        return -1;
    }
    if (bytes < (size_t)t->w * (size_t)t->h * 4) {
        rfail("the capture array is too small");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
        [b copyFromTexture:t->out
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake((NSUInteger)t->w, (NSUInteger)t->h, 1)
                        toBuffer:(__bridge id<MTLBuffer>)buffer
               destinationOffset:0
          destinationBytesPerRow:(NSUInteger)t->w * 4
        destinationBytesPerImage:(NSUInteger)t->w * (NSUInteger)t->h * 4];
        [b endEncoding];
        [cmd commit];
        return adoptCommands(cmd);
    }
}

static id<MTLTexture> sensorTexture(const char *kind, MTLPixelFormat format, int w, int h, int samples,
                                    MTLStorageMode storage, MTLTextureUsage usage) {
    NSString *key = [NSString stringWithFormat:@"%s/%d/%d/%d", kind, w, h, samples];
    id<MTLTexture> t = gSensorTex[key];
    if (t == nil) {
        t = makeTexture(format, w, h, samples, storage, usage);
        gSensorTex[key] = t;
    }
    return t;
}

static id<MTLTexture> bufferTexture(id<MTLBuffer> buf, MTLPixelFormat format, int w, int h) {
    if (buf == nil) return nil;
    NSUInteger row = (NSUInteger)w * 4;
    if (row % [gDevice minimumLinearTextureAlignmentForPixelFormat:format] != 0) return nil;
    if ([buf length] < row * (NSUInteger)h) return nil;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:(NSUInteger)w
                                                                                height:(NSUInteger)h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [buf newTextureWithDescriptor:d offset:0 bytesPerRow:row];
}

static void blitOut(JaiRFrame *f, id<MTLTexture> src, id<MTLBuffer> dst, int w, int h) {
    id<MTLBlitCommandEncoder> b = [f->cmd blitCommandEncoder];
    [b copyFromTexture:src
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1)
                    toBuffer:dst
           destinationOffset:0
      destinationBytesPerRow:(NSUInteger)w * 4
    destinationBytesPerImage:(NSUInteger)w * (NSUInteger)h * 4];
    [b endEncoding];
}

static bool distorted(const JaiRenderView *v) {
    return !v->ortho && (v->k1 != 0 || v->k2 != 0 || v->k3 != 0 || v->p1 != 0 || v->p2 != 0);
}

static void undistortPoint(const JaiRenderView *v, float xd, float yd, float *xo, float *yo) {
    float x = xd, y = yd;
    for (int i = 0; i < 12; i++) {
        float r2 = x * x + y * y;
        float radial = 1 + r2 * (v->k1 + r2 * (v->k2 + r2 * v->k3));
        float dx = 2 * v->p1 * x * y + v->p2 * (r2 + 2 * x * x);
        float dy = v->p1 * (r2 + 2 * y * y) + 2 * v->p2 * x * y;
        x = (xd - dx) / radial;
        y = (yd - dy) / radial;
    }
    *xo = x;
    *yo = y;
}

static Intr sourceIntr(const JaiRenderView *v) {
    float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f};
    int W = v->width, H = v->height;
    for (int i = 0; i <= 64; i++) {
        float s = (float)i / 64.0f;
        float us[4] = {s * (W - 1), s * (W - 1), 0, (float)(W - 1)};
        float vs[4] = {0, (float)(H - 1), s * (H - 1), s * (H - 1)};
        for (int k = 0; k < 4; k++) {
            float x, y;
            undistortPoint(v, (us[k] - v->cx) / v->fx, (vs[k] - v->cy) / v->fy, &x, &y);
            lo[0] = fminf(lo[0], x);
            lo[1] = fminf(lo[1], y);
            hi[0] = fmaxf(hi[0], x);
            hi[1] = fmaxf(hi[1], y);
        }
    }
    Intr in;
    in.fx = v->fx;
    in.fy = v->fy;
    in.w = (int)ceilf((hi[0] - lo[0]) * v->fx) + 3;
    in.h = (int)ceilf((hi[1] - lo[1]) * v->fy) + 3;
    if (in.w > 4 * W) in.w = 4 * W;
    if (in.h > 4 * H) in.h = 4 * H;
    in.cx = -lo[0] * v->fx + 1.0f;
    in.cy = -lo[1] * v->fy + 1.0f;
    return in;
}

int jaiRenderCamera(void *scene, const JaiRenderView *view, void *rgb, void *depth, void *instances, void *classes) {
    if (!ensureRender()) return -1;
    JaiRScene *s = (__bridge JaiRScene *)scene;
    id<MTLBuffer> rgbBuf = (__bridge id<MTLBuffer>)rgb, depthBuf = (__bridge id<MTLBuffer>)depth;
    id<MTLBuffer> instBuf = (__bridge id<MTLBuffer>)instances, clsBuf = (__bridge id<MTLBuffer>)classes;
    @autoreleasepool {
        const JaiRenderView *v = view;
        int W = v->width, H = v->height;
        bool warp = distorted(v);
        Intr in = warp ? sourceIntr(v) : intrOf(v);
        int samples = v->samples > 1 ? 4 : 1;
        MTLTextureUsage rt = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        JaiRFrame *f = frameNew();
        if (gSensorShadow == nil) gSensorShadow = shadowTexture();
        id<MTLTexture> shadow = gSensorShadow;
        id<MTLTexture> ldr = nil;
        if (rgbBuf != nil) {
            encodeShadow(f, s, v, in, shadow);
            id<MTLTexture> hdr = sensorTexture("hdr", MTLPixelFormatRGBA16Float, in.w, in.h, 1,
                                               MTLStorageModePrivate, rt);
            id<MTLTexture> msaa = samples > 1 ? sensorTexture("msaa", MTLPixelFormatRGBA16Float, in.w, in.h, samples,
                                                              MTLStorageModeMemoryless, MTLTextureUsageRenderTarget)
                                              : nil;
            id<MTLTexture> zb = sensorTexture("z", MTLPixelFormatDepth32Float, in.w, in.h, samples,
                                              MTLStorageModeMemoryless, MTLTextureUsageRenderTarget);
            encodeMain(f, s, v, in, samples, msaa, zb, hdr, shadow);
            id<MTLTexture> direct = warp ? nil : bufferTexture(rgbBuf, MTLPixelFormatRGBA8Unorm_sRGB, W, H);
            gStats[direct != nil ? 5 : 6]++;
            if (direct != nil) {
                [f->keep addObject:direct];
                encodeTonemap(f, hdr, direct, v->exposure);
            } else {
                ldr = sensorTexture("ldr", MTLPixelFormatRGBA8Unorm_sRGB, in.w, in.h, 1, MTLStorageModePrivate, rt);
                encodeTonemap(f, hdr, ldr, v->exposure);
                if (!warp) blitOut(f, ldr, rgbBuf, W, H);
            }
        }
        id<MTLTexture> idTex[3] = {nil, nil, nil};
        if (depthBuf != nil || instBuf != nil || clsBuf != nil) {
            id<MTLBuffer> bufs[3] = {depthBuf, instBuf, clsBuf};
            MTLPixelFormat fmts[3] = {MTLPixelFormatR32Float, MTLPixelFormatR32Uint, MTLPixelFormatR32Uint};
            const char *names[3] = {"depth", "inst", "cls"};
            bool copyBack[3] = {false, false, false};
            for (int i = 0; i < 3; i++) {
                id<MTLTexture> direct = warp ? nil : bufferTexture(bufs[i], fmts[i], W, H);
                if (bufs[i] != nil) gStats[direct != nil ? 5 : 6]++;
                if (direct != nil) {
                    [f->keep addObject:direct];
                    idTex[i] = direct;
                } else {
                    idTex[i] = sensorTexture(names[i], fmts[i], in.w, in.h, 1, MTLStorageModePrivate, rt);
                    copyBack[i] = !warp && bufs[i] != nil;
                }
            }
            id<MTLTexture> zb = sensorTexture("idz", MTLPixelFormatDepth32Float, in.w, in.h, 1,
                                              MTLStorageModeMemoryless, MTLTextureUsageRenderTarget);
            encodeIds(f, s, v, in, idTex[0], idTex[1], idTex[2], zb);
            for (int i = 0; i < 3; i++)
                if (copyBack[i]) blitOut(f, idTex[i], bufs[i], W, H);
        }
        if (warp) {
            id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
            [c setComputePipelineState:computePipe(@"remap")];
            RemapU u;
            memset(&u, 0, sizeof u);
            u.dst = simd_make_float4(v->fx, v->fy, v->cx, v->cy);
            u.src = simd_make_float4(in.fx, in.fy, in.cx, in.cy);
            u.k = simd_make_float4(v->k1, v->k2, v->k3, 0);
            u.p = simd_make_float4(v->p1, v->p2, 0, 0);
            u.size = simd_make_uint4((uint32_t)W, (uint32_t)H, (uint32_t)in.w, (uint32_t)in.h);
            u.flags = simd_make_uint4(rgbBuf != nil, depthBuf != nil, instBuf != nil, clsBuf != nil);
            [c setBytes:&u length:sizeof u atIndex:0];
            [c setTexture:ldr atIndex:0];
            [c setTexture:idTex[0] atIndex:1];
            [c setTexture:idTex[1] atIndex:2];
            [c setTexture:idTex[2] atIndex:3];
            [c setBuffer:rgbBuf != nil ? rgbBuf : gDummy offset:0 atIndex:1];
            [c setBuffer:depthBuf != nil ? depthBuf : gDummy offset:0 atIndex:2];
            [c setBuffer:instBuf != nil ? instBuf : gDummy offset:0 atIndex:3];
            [c setBuffer:clsBuf != nil ? clsBuf : gDummy offset:0 atIndex:4];
            [c dispatchThreads:MTLSizeMake((NSUInteger)W, (NSUInteger)H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [c endEncoding];
        }
        [f->cmd commit];
        saveArchive();
        return adoptCommands(f->cmd);
    }
}

static bool buildBlas(JaiRFrame *f, JaiRMesh *m, id<MTLAccelerationStructureCommandEncoder> enc) {
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = m->vb;
    g.vertexStride = 32;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.indexBuffer = m->ib;
    g.indexType = MTLIndexTypeUInt32;
    g.triangleCount = m->icount / 3;
    g.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    MTLAccelerationStructureSizes sizes = [gDevice accelerationStructureSizesWithDescriptor:d];
    m->blas = [gDevice newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = [gDevice newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
                                                 options:MTLResourceStorageModePrivate];
    if (m->blas == nil || scratch == nil) return rfail("could not allocate a mesh acceleration structure");
    [f->keep addObject:scratch];
    [enc buildAccelerationStructure:m->blas descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
    return true;
}

static simd_float4x4 instanceMatrix(JaiRNode *n, uint32_t k) {
    const float *p = (const float *)[n->instances contents];
    if (n->instanceFormat == 1) return fromRows(p + (size_t)k * 16);
    const float *t = p + (size_t)k * 8;
    float x = t[0], y = t[1], z = t[2], w = t[3];
    return simd_matrix(simd_make_float4(1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0),
                       simd_make_float4(2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0),
                       simd_make_float4(2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0),
                       simd_make_float4(t[4], t[5], t[6], 1));
}

int jaiRenderLidarScan(void *scene, const JaiRenderLidar *lidar, void *ranges, void *intensities, void *points) {
    if (!ensureRender()) return -1;
    if (![gDevice supportsRaytracing]) {
        rfail("this GPU has no ray tracing");
        return -1;
    }
    JaiRScene *s = (__bridge JaiRScene *)scene;
    @autoreleasepool {
        JaiRFrame *f = frameNew();
        NSMutableArray<JaiRMesh *> *meshes = [[NSMutableArray alloc] init];
        NSMapTable *index = [NSMapTable strongToStrongObjectsMapTable];
        uint32_t total = 0;
        for (JaiRNode *n in s->nodes) {
            if (!n->alive || !n->visible || !drawsTriangles(n) || n->mesh->icount == 0) continue;
            total += n->instances != nil ? n->instanceCount : 1;
            if ([index objectForKey:n->mesh] == nil) {
                [index setObject:@(meshes.count) forKey:n->mesh];
                [meshes addObject:n->mesh];
            }
        }
        bool needBuild = false;
        for (JaiRMesh *m in meshes)
            if (m->blas == nil) needBuild = true;
        if (needBuild) {
            id<MTLAccelerationStructureCommandEncoder> enc = [f->cmd accelerationStructureCommandEncoder];
            for (JaiRMesh *m in meshes)
                if (m->blas == nil && !buildBlas(f, m, enc)) {
                    [enc endEncoding];
                    [f->cmd commit];
                    return -1;
                }
            [enc endEncoding];
        }
        Slice desc = arenaAlloc(f, sizeof(MTLAccelerationStructureInstanceDescriptor) * (total ? total : 1));
        Slice retro = arenaAlloc(f, sizeof(float) * (total ? total : 1));
        MTLAccelerationStructureInstanceDescriptor *ds = desc.ptr;
        float *rs = retro.ptr;
        uint32_t k = 0;
        for (JaiRNode *n in s->nodes) {
            if (!n->alive || !n->visible || !drawsTriangles(n) || n->mesh->icount == 0) continue;
            uint32_t count = n->instances != nil ? n->instanceCount : 1;
            uint32_t meshIndex = (uint32_t)[[index objectForKey:n->mesh] unsignedIntValue];
            for (uint32_t i = 0; i < count; i++) {
                simd_float4x4 m = n->instances != nil ? simd_mul(n->model, instanceMatrix(n, i)) : n->model;
                MTLAccelerationStructureInstanceDescriptor *d = &ds[k];
                memset(d, 0, sizeof *d);
                for (int c = 0; c < 4; c++)
                    for (int r = 0; r < 3; r++) d->transformationMatrix.columns[c].elements[r] = m.columns[c][r];
                d->options = MTLAccelerationStructureInstanceOptionOpaque |
                             MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                d->mask = 0xFF;
                d->accelerationStructureIndex = meshIndex;
                rs[k] = n->mat.retro;
                k++;
            }
        }
        if (total > 0) {
            NSMutableArray *blas = [[NSMutableArray alloc] init];
            for (JaiRMesh *m in meshes) [blas addObject:m->blas];
            MTLInstanceAccelerationStructureDescriptor *td = [MTLInstanceAccelerationStructureDescriptor descriptor];
            td.instancedAccelerationStructures = blas;
            td.instanceCount = total;
            td.instanceDescriptorBuffer = desc.buf;
            td.instanceDescriptorBufferOffset = desc.off;
            MTLAccelerationStructureSizes sizes = [gDevice accelerationStructureSizesWithDescriptor:td];
            if (s->tlas == nil || [s->tlas size] < sizes.accelerationStructureSize)
                s->tlas = [gDevice newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (s->scratch == nil || [s->scratch length] < sizes.buildScratchBufferSize)
                s->scratch = [gDevice newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
                                                  options:MTLResourceStorageModePrivate];
            id<MTLAccelerationStructureCommandEncoder> enc = [f->cmd accelerationStructureCommandEncoder];
            [enc buildAccelerationStructure:s->tlas descriptor:td scratchBuffer:s->scratch scratchBufferOffset:0];
            [enc endEncoding];
        }
        LidarU u;
        memset(&u, 0, sizeof u);
        u.pose = fromRows(lidar->pose);
        int cols = lidar->samples, rows = lidar->channels;
        float hspan = lidar->hmax - lidar->hmin;
        bool full = hspan >= 2.0f * (float)M_PI - 1e-4f;
        float hstep = cols > 1 ? (full ? hspan / (float)cols : hspan / (float)(cols - 1)) : 0;
        float vstep = rows > 1 ? (lidar->vmax - lidar->vmin) / (float)(rows - 1) : 0;
        u.h = simd_make_float4(lidar->hmin, hstep, 0, 0);
        u.v = simd_make_float4(lidar->vmin, vstep, 0, points != NULL ? 1.0f : 0.0f);
        u.r = simd_make_float4(lidar->rangeMin, lidar->rangeMax, lidar->noise, total > 0 ? 1.0f : 0.0f);
        u.n = simd_make_uint4((uint32_t)cols, (uint32_t)rows, lidar->seed * 0x9E3779B1u + lidar->frame * 0x85EBCA77u,
                              lidar->elevations != NULL ? 1u : 0u);
        id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
        id<MTLComputePipelineState> pipe = computePipe(@"lidarScan");
        if (pipe == nil) {
            [c endEncoding];
            [f->cmd commit];
            return -1;
        }
        [c setComputePipelineState:pipe];
        if (total > 0) {
            [c setAccelerationStructure:s->tlas atBufferIndex:0];
            for (JaiRMesh *m in meshes) [c useResource:m->blas usage:MTLResourceUsageRead];
        } else {
            [c setBuffer:gDummy offset:0 atIndex:0];
        }
        [c setBytes:&u length:sizeof u atIndex:1];
        if (lidar->elevations != NULL)
            [c setBytes:lidar->elevations length:sizeof(float) * (size_t)rows atIndex:2];
        else
            [c setBuffer:gDummy offset:0 atIndex:2];
        [c setBuffer:retro.buf offset:retro.off atIndex:3];
        [c setBuffer:(__bridge id<MTLBuffer>)ranges offset:0 atIndex:4];
        [c setBuffer:(__bridge id<MTLBuffer>)intensities offset:0 atIndex:5];
        [c setBuffer:points != NULL ? (__bridge id<MTLBuffer>)points : gDummy offset:0 atIndex:6];
        [c dispatchThreads:MTLSizeMake((NSUInteger)cols, (NSUInteger)rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [c endEncoding];
        [f->cmd commit];
        saveArchive();
        return adoptCommands(f->cmd);
    }
}
