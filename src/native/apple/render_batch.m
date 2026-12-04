// Batched multi-world cameras for std.render: N worlds sharing a scene's meshes, each with its own camera pose
// and per-world node transforms, rendered in layered passes of up to 2048 worlds into world-major RGB-D arrays.

#include "render_internal.h"

#define BATCH_LAYERS 2048

typedef struct {
    simd_float4x4 model, normalM;
    simd_float4 base, emissive;
    simd_uint4 flags, ids;
} BatchNode;

typedef struct {
    simd_float4 intr, clip;
    simd_uint4 info;
    simd_float4 sunDir, sunColor, zenith, ground;
} BatchU;

static NSMutableDictionary<NSString *, id<MTLTexture>> *gBatchTex;

static id<MTLTexture> batchTexture(const char *kind, MTLPixelFormat fmt, int w, int h, int layers, bool view) {
    if (gBatchTex == nil) gBatchTex = [[NSMutableDictionary alloc] init];
    NSString *key = [NSString stringWithFormat:@"%s/%d/%d/%d", kind, w, h, layers];
    id<MTLTexture> t = gBatchTex[key];
    if (t != nil) return t;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:(NSUInteger)w
                                                                                height:(NSUInteger)h
                                                                             mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = (NSUInteger)layers;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (view ? MTLTextureUsagePixelFormatView : 0);
    t = [gDevice newTextureWithDescriptor:d];
    if (t != nil) gBatchTex[key] = t;
    return t;
}

static id<MTLRenderPipelineState> batchPipe(void) {
    return jrRenderPipe(@"batch", ^(MTLRenderPipelineDescriptor *d) {
      id<MTLLibrary> lib = jrHqLibrary();
      d.vertexFunction = [lib newFunctionWithName:@"vsBatch"];
      d.fragmentFunction = [lib newFunctionWithName:@"fsBatch"];
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
      d.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
      d.colorAttachments[2].pixelFormat = MTLPixelFormatR32Uint;
      d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    });
}

int jaiRenderBatch(void *scene, const JaiRenderView *view, void *poses, int poseFormat, uint32_t worlds, void *rgb,
                   void *depth, void *ids) {
    if (!jrEnsure() || jrHqLibrary() == nil) return -1;
    JaiRScene *s = (__bridge JaiRScene *)scene;
    @autoreleasepool {
        bool pending = false;
        @synchronized(gQueue) {
            pending = gAsyncCommands != nil;
        }
        if (pending) jaiGpuFlush();
        int W = view->width, H = view->height;
        int layers = (int)(worlds < BATCH_LAYERS ? worlds : BATCH_LAYERS);
        id<MTLRenderPipelineState> pipe = batchPipe();
        id<MTLComputePipelineState> kc = jrComputePipe(jrHqLibrary(), @"batchCams");
        id<MTLComputePipelineState> kx = jrComputePipe(jrHqLibrary(), @"batchCopy");
        if (pipe == nil || kc == nil || kx == nil) return -1;
        id<MTLTexture> color = batchTexture("color", MTLPixelFormatRGBA8Unorm, W, H, layers, true);
        id<MTLTexture> colorSrgb = [color newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
        id<MTLTexture> zout = batchTexture("z", MTLPixelFormatR32Float, W, H, layers, false);
        id<MTLTexture> iout = batchTexture("id", MTLPixelFormatR32Uint, W, H, layers, false);
        id<MTLTexture> zbuf = batchTexture("zbuf", MTLPixelFormatDepth32Float, W, H, layers, false);
        id<MTLBuffer> cams = [gDevice newBufferWithLength:64 * (NSUInteger)worlds options:MTLResourceStorageModePrivate];
        id<MTLBuffer> views = [gDevice newBufferWithLength:64 * (NSUInteger)worlds options:MTLResourceStorageModePrivate];
        if (color == nil || zout == nil || iout == nil || zbuf == nil || cams == nil || views == nil) {
            jrFail("no room for %u batched %dx%d views", worlds, W, H);
            return -1;
        }
        NSMutableArray<JaiRNode *> *drawn = [[NSMutableArray alloc] init];
        for (JaiRNode *n in s->nodes) {
            if (!n->alive || !n->visible || !jrDrawsTriangles(n) || n->mesh->icount == 0) continue;
            if (n->instances != nil && n->instanceCount < worlds) continue;
            [drawn addObject:n];
        }
        id<MTLBuffer> nodes = [gDevice newBufferWithLength:sizeof(BatchNode) * (drawn.count ? drawn.count : 1)
                                                   options:MTLResourceStorageModeShared];
        BatchNode *bn = [nodes contents];
        for (NSUInteger i = 0; i < drawn.count; i++) {
            JaiRNode *n = drawn[i];
            BatchNode *x = &bn[i];
            memset(x, 0, sizeof *x);
            x->model = n->model;
            x->normalM = jrNormalMatrix(n->model);
            x->base = simd_make_float4(n->mat.base[0], n->mat.base[1], n->mat.base[2], n->mat.base[3]);
            x->emissive = simd_make_float4(n->mat.emissive[0], n->mat.emissive[1], n->mat.emissive[2], 0);
            x->flags = simd_make_uint4(n->instances != nil ? n->instanceFormat : 0u, n->colors != nil ? 1u : 0u,
                                       n->mat.unlit ? 1u : 0u, n->tex[0] != nil ? 1u : 0u);
            x->ids = simd_make_uint4(n->inst, n->cls, n->perInstance ? 1u : 0u, 0);
        }
        const JaiRenderEnv *e = &s->env;
        simd_float3 sd = simd_make_float3(e->sunDir[0], e->sunDir[1], e->sunDir[2]);
        BatchU u;
        memset(&u, 0, sizeof u);
        u.intr = simd_make_float4(view->fx, view->fy, view->cx, view->cy);
        u.clip = simd_make_float4(view->nearZ, view->farZ, (float)W, (float)H);
        u.info = simd_make_uint4(0, worlds, (uint32_t)poseFormat,
                                 (rgb != NULL ? 1u : 0u) | (depth != NULL ? 2u : 0u) | (ids != NULL ? 4u : 0u));
        u.sunDir = simd_make_float4(simd_length(sd) > 0 ? simd_normalize(sd) : simd_make_float3(0, 0, -1), 0);
        u.sunColor = simd_make_float4(e->sunColor[0], e->sunColor[1], e->sunColor[2], view->exposure > 0 ? view->exposure : 1.0f);
        u.zenith = simd_make_float4(e->zenith[0], e->zenith[1], e->zenith[2], e->ambient);
        u.ground = simd_make_float4(e->ground[0], e->ground[1], e->ground[2], 0);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> c = [cmd computeCommandEncoder];
        [c setComputePipelineState:kc];
        [c setBuffer:(__bridge id<MTLBuffer>)poses offset:0 atIndex:0];
        [c setBuffer:cams offset:0 atIndex:1];
        [c setBuffer:views offset:0 atIndex:2];
        [c setBytes:&u length:sizeof u atIndex:3];
        [c dispatchThreads:MTLSizeMake(worlds, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c endEncoding];
        for (uint32_t base = 0; base < worlds; base += (uint32_t)layers) {
            uint32_t count = worlds - base < (uint32_t)layers ? worlds - base : (uint32_t)layers;
            u.info.x = base;
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.renderTargetArrayLength = count;
            id<MTLTexture> outs[3] = {colorSrgb, zout, iout};
            MTLClearColor clears[3] = {MTLClearColorMake(e->horizon[0] * 0.8, e->horizon[1] * 0.8, e->horizon[2] * 0.8, 1),
                                       MTLClearColorMake(INFINITY, 0, 0, 0), MTLClearColorMake(0, 0, 0, 0)};
            for (int k = 0; k < 3; k++) {
                rp.colorAttachments[k].texture = outs[k];
                rp.colorAttachments[k].loadAction = MTLLoadActionClear;
                rp.colorAttachments[k].clearColor = clears[k];
                rp.colorAttachments[k].storeAction = MTLStoreActionStore;
            }
            rp.depthAttachment.texture = zbuf;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            id<MTLRenderCommandEncoder> r = [cmd renderCommandEncoderWithDescriptor:rp];
            [r setRenderPipelineState:pipe];
            [r setDepthStencilState:gRDepthLess];
            [r setCullMode:MTLCullModeNone];
            [r setVertexBytes:&u length:sizeof u atIndex:1];
            [r setFragmentBytes:&u length:sizeof u atIndex:1];
            [r setVertexBuffer:cams offset:0 atIndex:5];
            [r setVertexBuffer:views offset:0 atIndex:6];
            [r setFragmentSamplerState:gRLinear atIndex:0];
            for (NSUInteger i = 0; i < drawn.count; i++) {
                JaiRNode *n = drawn[i];
                [r setVertexBuffer:nodes offset:i * sizeof(BatchNode) atIndex:2];
                [r setFragmentBuffer:nodes offset:i * sizeof(BatchNode) atIndex:2];
                [r setVertexBuffer:n->instances != nil ? n->instances : gRDummy offset:0 atIndex:3];
                [r setVertexBuffer:n->colors != nil ? n->colors : gRDummy offset:0 atIndex:4];
                [r setVertexBuffer:n->mesh->vb offset:0 atIndex:0];
                [r setFragmentTexture:n->tex[0] != nil ? n->tex[0] : gRWhite atIndex:0];
                [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                              indexCount:n->mesh->icount
                               indexType:MTLIndexTypeUInt32
                             indexBuffer:n->mesh->ib
                       indexBufferOffset:0
                           instanceCount:count
                              baseVertex:0
                            baseInstance:base];
            }
            [r endEncoding];
            c = [cmd computeCommandEncoder];
            [c setComputePipelineState:kx];
            [c setTexture:color atIndex:0];
            [c setTexture:zout atIndex:1];
            [c setTexture:iout atIndex:2];
            [c setBuffer:rgb != NULL ? (__bridge id<MTLBuffer>)rgb : gRDummy offset:0 atIndex:0];
            [c setBuffer:depth != NULL ? (__bridge id<MTLBuffer>)depth : gRDummy offset:0 atIndex:1];
            [c setBuffer:ids != NULL ? (__bridge id<MTLBuffer>)ids : gRDummy offset:0 atIndex:2];
            [c setBytes:&u length:sizeof u atIndex:3];
            [c dispatchThreads:MTLSizeMake((NSUInteger)W, (NSUInteger)H, count) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
            [c endEncoding];
        }
        [cmd commit];
        return adoptCommands(cmd);
    }
}
