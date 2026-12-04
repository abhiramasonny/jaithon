// State and helpers std.render's Metal files share: scenes, nodes, targets, frames and the pipeline cache.
#ifndef JAI_RENDER_INTERNAL_H
#define JAI_RENDER_INTERNAL_H

#include "gpu_internal.h"

#import <QuartzCore/CAMetalLayer.h>
#include <simd/simd.h>

#define R_FRAMES 3
#define R_ALIGN 256
#define R_SHADOW_SIZE 2048
#define R_MAX_CASCADES 4
#define R_MAX_LIGHTS 64
#define R_ARENA_BYTES (1u << 20)
#define R_MAX_TARGET 16384
#define R_TEXTURES 5

typedef struct {
    simd_float4x4 viewProj, view, invView, cascade[R_MAX_CASCADES];
    simd_float4 camPos, sunDir, sunColor, zenith, horizon, ground, splits, texel, shadow, misc, intr,
        viewport;
} FrameU;

typedef struct {
    float fx, fy, cx, cy;
    int w, h;
} Intr;

typedef struct {
    id<MTLBuffer> buf;
    size_t off;
    void *ptr;
} Slice;

@interface JaiRMesh : NSObject {
  @public
    id<MTLBuffer> vb, ib, tb;
    simd_float3 center, lo, hi;
    uint32_t vcount, icount;
    int prim;
    id<MTLAccelerationStructure> blas;
}
@end

@interface JaiRNode : NSObject {
  @public
    JaiRMesh *mesh;
    id<MTLTexture> tex[R_TEXTURES];
    simd_float4x4 model, prevModel;
    JaiRenderMaterial mat;
    uint32_t inst, cls;
    bool perInstance, visible, alive, moved;
    id<MTLBuffer> instances, colors, points;
    JaiRMesh *windMesh;
    float windTime;
    uint32_t body;
    bool randomTexture;
    uint32_t instanceCount, instanceFormat, pointCount, pointStride, colorStride;
}
@end

@interface JaiRScene : NSObject {
  @public
    NSMutableArray<JaiRNode *> *nodes;
    NSMutableData *lights;
    int lightCount;
    JaiRenderEnv env;
    id<MTLTexture> envMap;
    uint64_t version, envVersion;
    float time;
    id<MTLAccelerationStructure> tlas;
    id<MTLBuffer> scratch;
    id hq;
}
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
    JaiRenderSettings settings;
    id hq;
}
@end

extern int64_t gRStats[8];
extern id<MTLBuffer> gRDummy;
extern id<MTLTexture> gRWhite, gRNoShadow;
extern id<MTLSamplerState> gRLinear, gRCompare;
extern id<MTLDepthStencilState> gRDepthLess, gRDepthRead, gRDepthOff, gRDepthEqual;

bool jrFail(const char *fmt, ...);
bool jrEnsure(void);
id<MTLLibrary> jrHqLibrary(void);
id<MTLRenderPipelineState> jrRenderPipe(NSString *key, void (^fill)(MTLRenderPipelineDescriptor *d));
id<MTLComputePipelineState> jrComputePipe(id<MTLLibrary> lib, NSString *name);
id<MTLTexture> jrMakeTexture(MTLPixelFormat format, int w, int h, int samples, MTLStorageMode storage,
                             MTLTextureUsage usage);
Slice jrArenaAlloc(JaiRFrame *f, size_t bytes);
simd_float4x4 jrNormalMatrix(simd_float4x4 m);
Intr jrIntrOf(const JaiRenderView *v);
void jrViewProj(const JaiRenderView *v, Intr in, simd_float4x4 *view, simd_float4x4 *proj);
void jrCascades(const JaiRenderView *v, Intr in, simd_float4x4 invView, const JaiRenderEnv *env, simd_float4x4 *cascade,
                simd_float4 *splits, simd_float4 *texel, simd_float4 *shadow, bool enabled);
bool jrDrawsTriangles(JaiRNode *n);
bool jrBuildBlas(JaiRFrame *f, JaiRMesh *m, id<MTLAccelerationStructureCommandEncoder> enc);
simd_float4x4 jrInstanceMatrix(JaiRNode *n, uint32_t k);
bool jrTranslucent(JaiRNode *n);
void jrEncodeLocalShadows(JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, const simd_float4x4 *views, int count,
                          id<MTLTexture> map);
void jrDrawExtras(id<MTLRenderCommandEncoder> e, JaiRFrame *f, JaiRScene *s, const JaiRenderView *v, Intr in);

bool jrHqMain(JaiRTarget *t, JaiRScene *s, const JaiRenderView *v);
bool jrHqPost(JaiRTarget *t, float exposure);
void jrHqFrameDone(JaiRTarget *t);

#endif
