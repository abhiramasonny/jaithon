// Batched multi-world cameras for std.render: N worlds sharing a scene, body-bound nodes posed from a world-major
// pose buffer, per-world randomized looks, ray-traced shadows isolated per world, and world-major annotator outputs.

#include "render_internal.h"
#include <objc/runtime.h>

#define BATCH_LAYERS 2048
#define BATCH_POOL 8

typedef struct {
    simd_float4x4 model, normalM;
    simd_float4 base, emissive, pbr;
    simd_uint4 flags, ids, bind;
} BatchNode;

typedef struct {
    simd_float4 intr, clip;
    simd_uint4 info;
    simd_float4 sunDir, sunColor, zenith, ground;
    simd_uint4 opt;
    simd_float4 dr0, dr1;
} BatchU;

typedef struct {
    simd_float4 sun, color, intr;
    simd_uint4 seed;
} WorldP;

typedef struct {
    simd_float4x4 local;
    simd_uint4 p;
} BodyRef;

@interface JaiRBatchState : NSObject {
  @public
    NSMutableDictionary<NSString *, id<MTLTexture>> *tex;
    id<MTLBuffer> cams, prevCams, views, eyes, prevBody, worldParams;
    uint32_t worlds, bodies;
    bool primed;
    id<MTLAccelerationStructure> shared, perWorld;
    id<MTLBuffer> scratch;
    uint64_t sharedVersion;
}
@end
@implementation JaiRBatchState
@end

static char kBatchKey;

static JaiRBatchState *batchState(JaiRScene *s, uint32_t rig) {
    NSMutableDictionary<NSNumber *, JaiRBatchState *> *rigs = objc_getAssociatedObject(s, &kBatchKey);
    if (rigs == nil) {
        rigs = [[NSMutableDictionary alloc] init];
        objc_setAssociatedObject(s, &kBatchKey, rigs, OBJC_ASSOCIATION_RETAIN);
    }
    JaiRBatchState *st = rigs[@(rig)];
    if (st == nil) {
        st = [[JaiRBatchState alloc] init];
        st->tex = [[NSMutableDictionary alloc] init];
        rigs[@(rig)] = st;
    }
    return st;
}

static id<MTLTexture> batchTexture(JaiRBatchState *st, const char *kind, MTLPixelFormat fmt, int w, int h, int layers,
                                   bool view) {
    NSString *key = [NSString stringWithFormat:@"%s/%d/%d/%d", kind, w, h, layers];
    id<MTLTexture> t = st->tex[key];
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
    if (t != nil) st->tex[key] = t;
    return t;
}

static id<MTLRenderPipelineState> batchPipe(bool full) {
    return jrRenderPipe(full ? @"batchFull" : @"batch", ^(MTLRenderPipelineDescriptor *d) {
      id<MTLLibrary> lib = jrHqLibrary();
      d.vertexFunction = [lib newFunctionWithName:@"vsBatch"];
      d.fragmentFunction = [lib newFunctionWithName:full ? @"fsBatchFull" : @"fsBatch"];
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
      d.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
      d.colorAttachments[2].pixelFormat = MTLPixelFormatRG32Uint;
      if (full) {
          d.colorAttachments[3].pixelFormat = MTLPixelFormatRGBA8Unorm;
          d.colorAttachments[4].pixelFormat = MTLPixelFormatRG32Float;
      }
      d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    });
}

static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float urand(uint64_t *x, float a, float b) { return a + (b - a) * (float)(splitmix(x) >> 40) / 16777216.0f; }

static simd_float3 kelvin(float k) {
    float t = k / 100.0f;
    float r = t <= 66 ? 1.0f : fminf(1.0f, 1.2929f * powf(t - 60, -0.1332f));
    float g = t <= 66 ? fminf(1.0f, 0.3901f * logf(t) - 0.6318f) : fminf(1.0f, 1.1298f * powf(t - 60, -0.0755f));
    float b = t >= 66 ? 1.0f : (t <= 19 ? 0.0f : fminf(1.0f, 0.5432f * logf(t - 10) - 1.1963f));
    simd_float3 c = simd_make_float3(fmaxf(r, 0), fmaxf(g, 0), fmaxf(b, 0));
    return c / fmaxf(0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z, 1e-3f);
}

static void worldParams(WorldP *p, uint32_t worlds, const uint32_t *seeds, const float *o, const JaiRenderView *view,
                        const JaiRenderEnv *e) {
    simd_float3 sunC = simd_make_float3(e->sunColor[0], e->sunColor[1], e->sunColor[2]);
    for (uint32_t w = 0; w < worlds; w++) {
        uint64_t x = (uint64_t)(seeds != NULL ? seeds[w] : w) * 0x2545F4914F6CDD1Dull + 0x1234567ull;
        float el = urand(&x, o[4], o[5]), az = urand(&x, o[6], o[7]);
        simd_float3 c = sunC * urand(&x, o[8], o[9]) * kelvin(urand(&x, o[10], o[11]));
        float amb = urand(&x, o[12], o[13]);
        float fs = urand(&x, o[14], o[15]);
        float jx = urand(&x, -o[16], o[16]), jy = urand(&x, -o[16], o[16]);
        p[w].sun = simd_make_float4(cosf(el) * cosf(az), cosf(el) * sinf(az), sinf(el), 0);
        p[w].color = simd_make_float4(c, amb);
        p[w].intr = simd_make_float4(view->fx * fs, view->fy * fs, view->cx + jx, view->cy + jy);
        p[w].seed = simd_make_uint4((uint32_t)splitmix(&x), 0, 0, 0);
    }
}

static bool drawsInBatch(JaiRNode *n) {
    return n->alive && n->visible && jrDrawsTriangles(n) && n->mesh->icount > 0;
}

static bool buildShared(JaiRFrame *f, JaiRScene *s, JaiRBatchState *st, id<MTLAccelerationStructureCommandEncoder> enc) {
    if (st->sharedVersion == s->version + 1) return true;
    NSMutableArray<JaiRMesh *> *meshes = [[NSMutableArray alloc] init];
    NSMapTable *index = [NSMapTable strongToStrongObjectsMapTable];
    uint32_t total = 0;
    for (JaiRNode *n in s->nodes) {
        if (!drawsInBatch(n) || n->body != 0) continue;
        if ([index objectForKey:n->mesh] == nil) {
            [index setObject:@(meshes.count) forKey:n->mesh];
            [meshes addObject:n->mesh];
        }
        total += n->instances != nil ? n->instanceCount : 1;
    }
    st->shared = nil;
    st->sharedVersion = s->version + 1;
    if (total == 0) return true;
    for (JaiRMesh *m in meshes)
        if (m->blas == nil && !jrBuildBlas(f, m, enc)) return false;
    id<MTLBuffer> desc = [gDevice newBufferWithLength:sizeof(MTLAccelerationStructureInstanceDescriptor) * total
                                              options:MTLResourceStorageModeShared];
    MTLAccelerationStructureInstanceDescriptor *d = [desc contents];
    uint32_t k = 0;
    for (JaiRNode *n in s->nodes) {
        if (!drawsInBatch(n) || n->body != 0) continue;
        uint32_t count = n->instances != nil ? n->instanceCount : 1;
        for (uint32_t j = 0; j < count; j++, k++) {
            simd_float4x4 m = n->instances != nil ? simd_mul(n->model, jrInstanceMatrix(n, j)) : n->model;
            for (int c = 0; c < 4; c++)
                d[k].transformationMatrix.columns[c] = (MTLPackedFloat3){m.columns[c].x, m.columns[c].y, m.columns[c].z};
            d[k].options = MTLAccelerationStructureInstanceOptionOpaque | MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
            d[k].mask = 0xFF;
            d[k].intersectionFunctionTableOffset = 0;
            d[k].accelerationStructureIndex = (uint32_t)[[index objectForKey:n->mesh] unsignedIntValue];
        }
    }
    NSMutableArray *blas = [[NSMutableArray alloc] init];
    for (JaiRMesh *m in meshes) [blas addObject:m->blas];
    MTLInstanceAccelerationStructureDescriptor *td = [MTLInstanceAccelerationStructureDescriptor descriptor];
    td.instancedAccelerationStructures = blas;
    td.instanceCount = total;
    td.instanceDescriptorBuffer = desc;
    MTLAccelerationStructureSizes sz = [gDevice accelerationStructureSizesWithDescriptor:td];
    st->shared = [gDevice newAccelerationStructureWithSize:sz.accelerationStructureSize];
    id<MTLBuffer> scratch = [gDevice newBufferWithLength:sz.buildScratchBufferSize ? sz.buildScratchBufferSize : 16
                                                 options:MTLResourceStorageModePrivate];
    if (st->shared == nil || scratch == nil) return jrFail("no room for the shared batch acceleration structure");
    [enc buildAccelerationStructure:st->shared descriptor:td scratchBuffer:scratch scratchBufferOffset:0];
    [f->keep addObject:desc];
    [f->keep addObject:scratch];
    return true;
}

static void useBlas(id<MTLRenderCommandEncoder> r, NSArray<JaiRNode *> *drawn, JaiRBatchState *st) {
    NSMutableSet *seen = [[NSMutableSet alloc] init];
    for (JaiRNode *n in drawn)
        if (n->mesh->blas != nil && ![seen containsObject:n->mesh]) {
            [seen addObject:n->mesh];
            [r useResource:n->mesh->blas usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        }
    if (st->shared != nil) [r useResource:st->shared usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    if (st->perWorld != nil) [r useResource:st->perWorld usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
}

static void putBuffer(id<MTLComputeCommandEncoder> c, void *p, NSUInteger i) {
    [c setBuffer:p != NULL ? (__bridge id<MTLBuffer>)p : gRDummy offset:0 atIndex:i];
}

int jaiRenderBatch(void *scene, const JaiRenderView *view, void *cameraPoses, int cameraFormat, void *bodyPoses,
                   uint32_t bodies, uint32_t worlds, void *const outs[6], const float *o, void *seeds,
                   void *paramsOut, void *const *pool, int poolCount) {
    if (!jrEnsure() || jrHqLibrary() == nil) return -1;
    JaiRScene *s = (__bridge JaiRScene *)scene;
    @autoreleasepool {
        bool pending = false;
        @synchronized(gQueue) {
            pending = gAsyncCommands != nil;
        }
        if (pending) jaiGpuFlush();
        JaiRBatchState *st = batchState(s, (uint32_t)o[23]);
        int W = view->width, H = view->height;
        int layers = (int)(worlds < BATCH_LAYERS ? worlds : BATCH_LAYERS);
        bool full = outs[4] != NULL || outs[5] != NULL;
        bool shadows = o[1] > 0 && [gDevice supportsRaytracing];
        bool randomize = o[3] > 0;
        id<MTLRenderPipelineState> pipe = batchPipe(full);
        id<MTLComputePipelineState> kc = jrComputePipe(jrHqLibrary(), @"batchCams");
        id<MTLComputePipelineState> kx = jrComputePipe(jrHqLibrary(), @"batchCopy");
        id<MTLComputePipelineState> kt = shadows ? jrComputePipe(jrHqLibrary(), @"batchTlas") : nil;
        if (pipe == nil || kc == nil || kx == nil || (shadows && kt == nil)) return -1;
        id<MTLTexture> color = batchTexture(st, "color", MTLPixelFormatRGBA8Unorm, W, H, layers, true);
        id<MTLTexture> colorSrgb = [color newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
        id<MTLTexture> zout = batchTexture(st, "z", MTLPixelFormatR32Float, W, H, layers, false);
        id<MTLTexture> iout = batchTexture(st, "id", MTLPixelFormatRG32Uint, W, H, layers, false);
        id<MTLTexture> zbuf = batchTexture(st, "zbuf", MTLPixelFormatDepth32Float, W, H, layers, false);
        id<MTLTexture> nout = full ? batchTexture(st, "n", MTLPixelFormatRGBA8Unorm, W, H, layers, false) : iout;
        id<MTLTexture> fout = full ? batchTexture(st, "flow", MTLPixelFormatRG32Float, W, H, layers, false) : iout;
        if (st->worlds != worlds || st->bodies != bodies || st->cams == nil) {
            NSUInteger n64 = 64 * (NSUInteger)worlds;
            st->cams = [gDevice newBufferWithLength:n64 options:MTLResourceStorageModePrivate];
            st->prevCams = [gDevice newBufferWithLength:n64 options:MTLResourceStorageModePrivate];
            st->views = [gDevice newBufferWithLength:n64 options:MTLResourceStorageModePrivate];
            st->eyes = [gDevice newBufferWithLength:16 * (NSUInteger)worlds options:MTLResourceStorageModePrivate];
            st->worldParams = [gDevice newBufferWithLength:sizeof(WorldP) * worlds options:MTLResourceStorageModeShared];
            st->prevBody = [gDevice newBufferWithLength:32 * (NSUInteger)worlds * (bodies ? bodies : 1)
                                                options:MTLResourceStorageModePrivate];
            st->worlds = worlds;
            st->bodies = bodies;
            st->primed = false;
        }
        if (color == nil || zout == nil || iout == nil || zbuf == nil || nout == nil || fout == nil || st->cams == nil ||
            st->prevCams == nil || st->views == nil || st->eyes == nil || st->worldParams == nil || st->prevBody == nil) {
            jrFail("no room for %u batched %dx%d views", worlds, W, H);
            return -1;
        }
        bool reset = !st->primed || o[22] > 0;
        worldParams([st->worldParams contents], worlds, seeds != NULL ? [(__bridge id<MTLBuffer>)seeds contents] : NULL,
                    o, view, &s->env);
        if (paramsOut != NULL)
            memcpy([(__bridge id<MTLBuffer>)paramsOut contents], [st->worldParams contents], sizeof(WorldP) * worlds);
        NSMutableArray<JaiRNode *> *drawn = [[NSMutableArray alloc] init];
        for (JaiRNode *n in s->nodes) {
            if (!drawsInBatch(n)) continue;
            if (n->body > bodies) {
                jrFail("a node is bound to body %u but the poses hold %u bodies per world", n->body - 1, bodies);
                return -1;
            }
            [drawn addObject:n];
        }
        id<MTLBuffer> nodes = [gDevice newBufferWithLength:sizeof(BatchNode) * (drawn.count ? drawn.count : 1)
                                                   options:MTLResourceStorageModeShared];
        BatchNode *bn = [nodes contents];
        NSMutableArray<JaiRMesh *> *bodyMeshes = [[NSMutableArray alloc] init];
        NSMapTable *bodyIndex = [NSMapTable strongToStrongObjectsMapTable];
        NSMutableData *refs = [[NSMutableData alloc] init];
        for (NSUInteger i = 0; i < drawn.count; i++) {
            JaiRNode *n = drawn[i];
            BatchNode *x = &bn[i];
            memset(x, 0, sizeof *x);
            x->model = n->model;
            x->normalM = jrNormalMatrix(n->model);
            x->base = simd_make_float4(n->mat.base[0], n->mat.base[1], n->mat.base[2], n->mat.base[3]);
            x->emissive = simd_make_float4(n->mat.emissive[0], n->mat.emissive[1], n->mat.emissive[2], 0);
            x->pbr = simd_make_float4(n->mat.roughness, n->mat.metallic, 0, 0);
            bool inst = n->body == 0 && n->instances != nil;
            x->flags = simd_make_uint4(inst ? n->instanceFormat : 0u, inst && n->colors != nil ? 1u : 0u,
                                       n->mat.unlit ? 1u : 0u, n->tex[0] != nil ? 1u : 0u);
            x->ids = simd_make_uint4(n->inst, n->cls, n->perInstance ? 1u : 0u, (uint32_t)i);
            x->bind = simd_make_uint4(n->body, inst ? n->instanceCount : 1u, n->tex[2] != nil ? 1u : 0u,
                                      n->randomTexture ? 1u : 0u);
            if (shadows && n->body != 0) {
                if ([bodyIndex objectForKey:n->mesh] == nil) {
                    [bodyIndex setObject:@(bodyMeshes.count) forKey:n->mesh];
                    [bodyMeshes addObject:n->mesh];
                }
                BodyRef r = {n->model, simd_make_uint4(n->body - 1, [[bodyIndex objectForKey:n->mesh] unsignedIntValue], 0, 0)};
                [refs appendBytes:&r length:sizeof r];
            }
        }
        uint32_t refCount = (uint32_t)(refs.length / sizeof(BodyRef));
        int grid = (int)ceil(sqrt((double)worlds));
        const JaiRenderEnv *e = &s->env;
        simd_float3 sd = simd_make_float3(e->sunDir[0], e->sunDir[1], e->sunDir[2]);
        BatchU u;
        memset(&u, 0, sizeof u);
        u.intr = simd_make_float4(view->fx, view->fy, view->cx, view->cy);
        u.clip = simd_make_float4(view->nearZ, view->farZ, (float)W, (float)H);
        uint32_t mask = 0;
        for (int k = 0; k < 6; k++)
            if (outs[k] != NULL) mask |= 1u << k;
        u.info = simd_make_uint4(0, worlds, (uint32_t)cameraFormat, mask);
        u.sunDir = simd_make_float4(simd_length(sd) > 0 ? simd_normalize(sd) : simd_make_float3(0, 0, -1), 0);
        u.sunColor = simd_make_float4(e->sunColor[0], e->sunColor[1], e->sunColor[2], view->exposure > 0 ? view->exposure : 1.0f);
        u.zenith = simd_make_float4(e->zenith[0], e->zenith[1], e->zenith[2], e->ambient);
        u.ground = simd_make_float4(e->ground[0], e->ground[1], e->ground[2], 0);
        u.dr0 = simd_make_float4(o[17], o[18], o[19], o[20]);
        u.dr1 = simd_make_float4(o[21], o[2] > 0 ? o[2] : 100.0f, (float)grid, (float)(poolCount < BATCH_POOL ? poolCount : BATCH_POOL));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        JaiRFrame *f = [[JaiRFrame alloc] init];
        f->cmd = cmd;
        f->keep = [[NSMutableArray alloc] init];
        if (shadows) {
            bool needBlas = false;
            for (JaiRMesh *m in bodyMeshes)
                if (m->blas == nil) needBlas = true;
            for (JaiRNode *n in drawn)
                if (n->body == 0 && n->mesh->blas == nil) needBlas = true;
            if (needBlas || st->sharedVersion != s->version + 1) {
                id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
                bool ok = buildShared(f, s, st, enc);
                for (JaiRMesh *m in bodyMeshes)
                    if (ok && m->blas == nil) ok = jrBuildBlas(f, m, enc);
                [enc endEncoding];
                if (!ok) return -1;
            }
        }
        u.opt = simd_make_uint4(o[0] > 0 ? 1u : 0u, shadows ? (1u | (st->shared != nil ? 2u : 0u) | (refCount ? 4u : 0u)) : 0u,
                                bodies, randomize ? 1u : 0u);
        id<MTLBlitCommandEncoder> bl = [cmd blitCommandEncoder];
        [bl copyFromBuffer:st->cams sourceOffset:0 toBuffer:st->prevCams destinationOffset:0 size:64 * worlds];
        [bl endEncoding];
        id<MTLComputeCommandEncoder> c = [cmd computeCommandEncoder];
        [c setComputePipelineState:kc];
        [c setBuffer:(__bridge id<MTLBuffer>)cameraPoses offset:0 atIndex:0];
        [c setBuffer:st->cams offset:0 atIndex:1];
        [c setBuffer:st->views offset:0 atIndex:2];
        [c setBytes:&u length:sizeof u atIndex:3];
        [c setBuffer:st->worldParams offset:0 atIndex:4];
        [c setBuffer:st->eyes offset:0 atIndex:5];
        [c dispatchThreads:MTLSizeMake(worlds, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        id<MTLBuffer> descs = nil;
        if (shadows && refCount > 0) {
            descs = [gDevice newBufferWithLength:sizeof(MTLAccelerationStructureInstanceDescriptor) * refCount * worlds
                                         options:MTLResourceStorageModePrivate];
            if (descs == nil) {
                [c endEncoding];
                jrFail("no room for the per-world acceleration structure");
                return -1;
            }
            [c setComputePipelineState:kt];
            [c setBuffer:(__bridge id<MTLBuffer>)bodyPoses offset:0 atIndex:0];
            [c setBytes:refs.bytes length:refs.length atIndex:1];
            [c setBuffer:descs offset:0 atIndex:2];
            [c setBytes:&u length:sizeof u atIndex:3];
            [c setBytes:&refCount length:4 atIndex:4];
            [c dispatchThreads:MTLSizeMake(refCount, worlds, 1) threadsPerThreadgroup:MTLSizeMake(8, 32, 1)];
        }
        [c endEncoding];
        if (reset) {
            bl = [cmd blitCommandEncoder];
            [bl copyFromBuffer:st->cams sourceOffset:0 toBuffer:st->prevCams destinationOffset:0 size:64 * worlds];
            if (bodyPoses != NULL && bodies > 0)
                [bl copyFromBuffer:(__bridge id<MTLBuffer>)bodyPoses sourceOffset:0 toBuffer:st->prevBody destinationOffset:0
                              size:32 * (NSUInteger)worlds * bodies];
            [bl endEncoding];
        }
        st->perWorld = nil;
        if (descs != nil) {
            MTLInstanceAccelerationStructureDescriptor *td = [MTLInstanceAccelerationStructureDescriptor descriptor];
            NSMutableArray *blas = [[NSMutableArray alloc] init];
            for (JaiRMesh *m in bodyMeshes) [blas addObject:m->blas];
            td.instancedAccelerationStructures = blas;
            td.instanceCount = refCount * worlds;
            td.instanceDescriptorBuffer = descs;
            MTLAccelerationStructureSizes sz = [gDevice accelerationStructureSizesWithDescriptor:td];
            st->perWorld = [gDevice newAccelerationStructureWithSize:sz.accelerationStructureSize];
            if (st->scratch == nil || [st->scratch length] < sz.buildScratchBufferSize)
                st->scratch = [gDevice newBufferWithLength:sz.buildScratchBufferSize ? sz.buildScratchBufferSize : 16
                                                   options:MTLResourceStorageModePrivate];
            if (st->perWorld == nil || st->scratch == nil) {
                jrFail("no room for the per-world acceleration structure");
                return -1;
            }
            id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
            [enc buildAccelerationStructure:st->perWorld descriptor:td scratchBuffer:st->scratch scratchBufferOffset:0];
            [enc endEncoding];
            [f->keep addObject:descs];
        }
        id<MTLBuffer> body = bodyPoses != NULL ? (__bridge id<MTLBuffer>)bodyPoses : gRDummy;
        for (uint32_t base = 0; base < worlds; base += (uint32_t)layers) {
            uint32_t count = worlds - base < (uint32_t)layers ? worlds - base : (uint32_t)layers;
            u.info.x = base;
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.renderTargetArrayLength = count;
            id<MTLTexture> targets[5] = {colorSrgb, zout, iout, nout, fout};
            MTLClearColor clears[5] = {MTLClearColorMake(e->horizon[0] * 0.8, e->horizon[1] * 0.8, e->horizon[2] * 0.8, 1),
                                       MTLClearColorMake(INFINITY, 0, 0, 0), MTLClearColorMake(0, 0, 0, 0),
                                       MTLClearColorMake(0.5, 0.5, 0.5, 0), MTLClearColorMake(0, 0, 0, 0)};
            for (int k = 0; k < (full ? 5 : 3); k++) {
                rp.colorAttachments[k].texture = targets[k];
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
            [r setVertexBuffer:st->cams offset:0 atIndex:5];
            [r setVertexBuffer:st->views offset:0 atIndex:6];
            [r setVertexBuffer:body offset:0 atIndex:7];
            [r setVertexBuffer:st->prevBody offset:0 atIndex:8];
            [r setVertexBuffer:st->prevCams offset:0 atIndex:9];
            [r setFragmentBuffer:st->worldParams offset:0 atIndex:3];
            [r setFragmentBuffer:st->eyes offset:0 atIndex:4];
            [r setFragmentBuffer:st->views offset:0 atIndex:7];
            if (st->shared != nil) [r setFragmentAccelerationStructure:st->shared atBufferIndex:5];
            if (st->perWorld != nil) [r setFragmentAccelerationStructure:st->perWorld atBufferIndex:6];
            if (shadows) useBlas(r, drawn, st);
            [r setFragmentSamplerState:gRLinear atIndex:0];
            for (int k = 0; k < BATCH_POOL; k++)
                [r setFragmentTexture:k < poolCount && pool[k] != NULL ? (__bridge id<MTLTexture>)pool[k] : gRWhite
                              atIndex:2 + k];
            for (NSUInteger i = 0; i < drawn.count; i++) {
                JaiRNode *n = drawn[i];
                [r setVertexBuffer:nodes offset:i * sizeof(BatchNode) atIndex:2];
                [r setFragmentBuffer:nodes offset:i * sizeof(BatchNode) atIndex:2];
                [r setVertexBuffer:n->instances != nil ? n->instances : gRDummy offset:0 atIndex:3];
                [r setVertexBuffer:n->colors != nil ? n->colors : gRDummy offset:0 atIndex:4];
                [r setVertexBuffer:n->mesh->vb offset:0 atIndex:0];
                [r setFragmentTexture:n->tex[0] != nil ? n->tex[0] : gRWhite atIndex:0];
                [r setFragmentTexture:n->tex[2] != nil ? n->tex[2] : gRWhite atIndex:1];
                [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                              indexCount:n->mesh->icount
                               indexType:MTLIndexTypeUInt32
                             indexBuffer:n->mesh->ib
                       indexBufferOffset:0
                           instanceCount:count * bn[i].bind.y];
            }
            [r endEncoding];
            c = [cmd computeCommandEncoder];
            [c setComputePipelineState:kx];
            id<MTLTexture> srcs[5] = {color, zout, iout, nout, fout};
            for (int k = 0; k < 5; k++) [c setTexture:srcs[k] atIndex:(NSUInteger)k];
            for (int k = 0; k < 6; k++) putBuffer(c, outs[k], (NSUInteger)k);
            [c setBytes:&u length:sizeof u atIndex:6];
            [c dispatchThreads:MTLSizeMake((NSUInteger)W, (NSUInteger)H, count) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
            [c endEncoding];
        }
        if (bodyPoses != NULL && bodies > 0) {
            bl = [cmd blitCommandEncoder];
            [bl copyFromBuffer:body sourceOffset:0 toBuffer:st->prevBody destinationOffset:0
                          size:32 * (NSUInteger)worlds * bodies];
            [bl endEncoding];
        }
        st->primed = true;
        NSMutableArray *keep = f->keep;
        [keep addObject:nodes];
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
          (void)done;
          (void)keep;
        }];
        [cmd commit];
        return adoptCommands(cmd);
    }
}

bool jaiRenderNodeBody(void *scene, int node, int body, bool randomTexture) {
    JaiRScene *s = (__bridge JaiRScene *)scene;
    if (s == nil || node < 0 || node >= (int)s->nodes.count) return jrFail("no node %d in this scene", node);
    JaiRNode *n = s->nodes[(NSUInteger)node];
    n->body = body < 0 ? 0u : (uint32_t)body + 1u;
    n->randomTexture = randomTexture;
    s->version++;
    return true;
}
