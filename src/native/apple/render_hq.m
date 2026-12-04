// Photoreal modes of std.render: environment baking, the hybrid raster pipeline (prepass, RT AO, PCSS, RT
// shadows and reflections, TAA, motion blur, bloom, AgX) and the progressive path tracer with its denoiser.

#include "render_internal.h"

#define ENV_SIZE 512
#define SPEC_SIZE 256
#define SPEC_MIPS 7
#define LL_W 1024
#define LL_H 512
#define BLOOM_LEVELS 6
#define LOCAL_VIEWS 16
#define LOCAL_SIZE 1024

typedef struct {
    simd_float4 sunDir, sunColor, zenith, horizon, ground, p, groundAlbedo, sky, wind;
} EnvP;

typedef struct {
    simd_float4x4 viewProj, viewProjNJ, prevViewProj, view, invView, invViewProj, cascade[R_MAX_CASCADES];
    simd_float4 camPos, splits, texel, cdepth, shadow, misc, intr, viewport, jitter, fx, fx2;
    EnvP env;
} FrameH;

typedef struct {
    simd_float4x4 model, prevModel, normalM;
    simd_float4 base, emissive, p0, p1, p2, uv, p3, p4;
    simd_uint4 ids, counts, tex;
} NodeH;

typedef struct {
    uint64_t vtx, idx, tan;
    uint32_t mat, flags;
    simd_float4 tint, n0, n1, n2;
} RtInst;

typedef struct {
    simd_float4 base, emissive, p0, p1, p2, uv, p3, p4;
    simd_int4 tex, tex2;
} RtMat;

@interface JaiRHqScene : NSObject {
  @public
    uint64_t envVersion, rtVersion;
    bool rtPt;
    id<MTLTexture> srcCube, specCube, irrCube, latlong;
    id<MTLBuffer> weight, marg;
    EnvP envp;
    id<MTLAccelerationStructure> tlas;
    id<MTLBuffer> scratch, instBuf, matBuf, texBuf;
    NSMutableArray *resources;
    NSMutableArray *blas;
    uint32_t instCount;
}
@end
@implementation JaiRHqScene
@end

@interface JaiRHqTarget : NSObject {
  @public
    int w, h;
    id<MTLTexture> hdr, depth, nr, vel, aoRaw, aoTmp, aoHist[2], hist[2], tile, nb, tmp, accum, aux, nacc, irr[2],
        gbuf;
    id<MTLTexture> bloom[BLOOM_LEVELS];
    id<MTLTexture> localShadow, dof;
    id<MTLBuffer> expo;
    uint32_t frame, histIdx, accumCount;
    bool havePrev, histValid, expoValid;
    simd_float4x4 prevViewProj;
    uint64_t lastScene;
    float lastView[24];
    JaiRScene *lastSceneObj;
    Slice lastFrame;
    bool ranTaa;
    float lastTime;
}
@end
@implementation JaiRHqTarget
@end

static id<MTLTexture> gBrdfLut;

static simd_float4 f4(const float *p, float w) { return simd_make_float4(p[0], p[1], p[2], w); }

static float halton(uint32_t i, uint32_t b) {
    float f = 1.0f, r = 0.0f;
    while (i > 0) {
        f /= (float)b;
        r += f * (float)(i % b);
        i /= b;
    }
    return r;
}

static void atmExt(float h, float turb, float *out) {
    float r = expf(-h / 8000.0f), m = expf(-h / 1200.0f);
    float oz = fmaxf(0.0f, 1.0f - fabsf(h - 25000.0f) / 15000.0f);
    const float br[3] = {5.802e-6f, 13.558e-6f, 33.1e-6f}, bo[3] = {0.650e-6f, 1.881e-6f, 0.085e-6f};
    for (int k = 0; k < 3; k++) out[k] = br[k] * r + 4.44e-6f * turb * m + bo[k] * oz;
}

static void sunTransmittance(simd_float3 toSun, float turb, float *out) {
    const float re = 6360e3f, ra = 6460e3f;
    simd_float3 o = simd_make_float3(0, 0, re + 150.0f);
    float b = simd_dot(o, toSun), c = simd_dot(o, o) - ra * ra;
    float len = -b + sqrtf(fmaxf(b * b - c, 0.0f));
    float cg = simd_dot(o, o) - re * re, hg = b * b - cg;
    float od[3] = {0, 0, 0};
    if (hg > 0 && -b - sqrtf(hg) > 0) {
        float f = fminf(1.0f, fmaxf(0.0f, (toSun.z + 0.05f) / 0.05f));
        for (int k = 0; k < 3; k++) out[k] = 0.0f * f;
        return;
    }
    const int n = 32;
    for (int i = 0; i < n; i++) {
        simd_float3 q = o + toSun * (len * ((float)i + 0.5f) / n);
        float e[3];
        atmExt(simd_length(q) - re, turb, e);
        for (int k = 0; k < 3; k++) od[k] += e[k] * len / n;
    }
    for (int k = 0; k < 3; k++) out[k] = expf(-od[k]);
}

static EnvP envParams(JaiRScene *s, bool toa) {
    const JaiRenderEnv *e = &s->env;
    EnvP p;
    memset(&p, 0, sizeof p);
    simd_float3 sd = simd_make_float3(e->sunDir[0], e->sunDir[1], e->sunDir[2]);
    if (simd_length(sd) < 1e-6f) sd = simd_make_float3(0, 0, -1);
    sd = simd_normalize(sd);
    float power = e->sunColor[0] + e->sunColor[1] + e->sunColor[2];
    simd_float3 sc = simd_make_float3(e->sunColor[0], e->sunColor[1], e->sunColor[2]);
    float turb = e->turbidity > 0 ? e->turbidity : 1.0f;
    if (e->model == 1 && !toa) {
        float t[3];
        sunTransmittance(-sd, turb, t);
        sc = sc * simd_make_float3(t[0], t[1], t[2]) * 1.25f;
    }
    float radius = e->sunRadius > 0 ? e->sunRadius : 0.0047f;
    p.sunDir = simd_make_float4(sd, power > 0 ? 1.0f : 0.0f);
    p.sunColor = simd_make_float4(sc, radius);
    p.zenith = f4(e->zenith, 0);
    p.horizon = f4(e->horizon, 0);
    p.ground = f4(e->ground, e->ambient);
    p.p = simd_make_float4((float)e->model, e->intensity > 0 ? e->intensity : 1.0f, e->rotation, turb);
    p.groundAlbedo = f4(e->groundAlbedo, e->blur);
    p.sky = simd_make_float4(e->background > 0 ? e->background : 1.0f, s->envMap != nil ? 1.0f : 0.0f, e->fog, e->fogHeight > 0 ? e->fogHeight : 1e6f);
    p.wind = simd_make_float4(e->wind[0], e->wind[1], e->gust, s->time);
    return p;
}

static id<MTLTexture> levelView(id<MTLTexture> t, NSUInteger level) {
    return [t newTextureViewWithPixelFormat:t.pixelFormat
                                textureType:t.textureType
                                     levels:NSMakeRange(level, 1)
                                     slices:NSMakeRange(0, t.textureType == MTLTextureTypeCube ? 6 : 1)];
}

static void dispatch2(id<MTLComputeCommandEncoder> c, NSUInteger w, NSUInteger h, NSUInteger d) {
    [c dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

static id<MTLComputePipelineState> hqKernel(NSString *name) { return jrComputePipe(jrHqLibrary(), name); }

static bool ensureLut(id<MTLCommandBuffer> cmd) {
    if (gBrdfLut != nil) return true;
    id<MTLComputePipelineState> k = hqKernel(@"brdfLut");
    if (k == nil) return false;
    gBrdfLut = jrMakeTexture(MTLPixelFormatRG16Float, 128, 128, 1, MTLStorageModePrivate,
                             MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLComputeCommandEncoder> c = [cmd computeCommandEncoder];
    [c setComputePipelineState:k];
    [c setTexture:gBrdfLut atIndex:0];
    dispatch2(c, 128, 128, 1);
    [c endEncoding];
    return true;
}

static JaiRHqScene *hqScene(JaiRScene *s) {
    if (s->hq == nil) {
        JaiRHqScene *h = [[JaiRHqScene alloc] init];
        h->envVersion = UINT64_MAX;
        h->rtVersion = UINT64_MAX;
        s->hq = h;
    }
    return s->hq;
}

static bool bakeEnv(JaiRFrame *f, JaiRScene *s) {
    JaiRHqScene *h = hqScene(s);
    if (h->envVersion == s->envVersion && h->srcCube != nil) return true;
    if (!ensureLut(f->cmd)) return false;
    id<MTLComputePipelineState> kb = hqKernel(@"envBake"), kp = hqKernel(@"envPrefilter"),
                                kl = hqKernel(@"envLatLong"), kr = hqKernel(@"envCdfRows"),
                                km = hqKernel(@"envCdfMarginal"), ki = hqKernel(@"envIrradiance");
    if (kb == nil || kp == nil || kl == nil || kr == nil || km == nil || ki == nil) return false;
    if (h->srcCube == nil) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                         size:ENV_SIZE
                                                                                    mipmapped:YES];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        h->srcCube = [gDevice newTextureWithDescriptor:d];
        d = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                  size:SPEC_SIZE
                                                             mipmapped:YES];
        d.mipmapLevelCount = SPEC_MIPS;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        h->specCube = [gDevice newTextureWithDescriptor:d];
        h->latlong = jrMakeTexture(MTLPixelFormatRGBA32Float, LL_W, LL_H, 1, MTLStorageModePrivate,
                                   MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        d = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float size:32 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        h->irrCube = [gDevice newTextureWithDescriptor:d];
        h->weight = [gDevice newBufferWithLength:4 * LL_W * LL_H options:MTLResourceStorageModePrivate];
        h->marg = [gDevice newBufferWithLength:4 * (LL_H + 1) options:MTLResourceStorageModePrivate];
        if (h->srcCube == nil || h->specCube == nil || h->latlong == nil) return jrFail("no room for the environment");
    }
    EnvP toa = envParams(s, true);
    id<MTLTexture> map = s->envMap != nil ? s->envMap : gRWhite;
    simd_uint4 u = simd_make_uint4(ENV_SIZE, s->envMap != nil ? 1 : 0, 0, 0);
    id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
    [c setComputePipelineState:kb];
    [c setTexture:h->srcCube atIndex:0];
    [c setTexture:map atIndex:1];
    [c setBytes:&toa length:sizeof toa atIndex:0];
    [c setBytes:&u length:sizeof u atIndex:1];
    dispatch2(c, ENV_SIZE, ENV_SIZE, 6);
    [c endEncoding];
    id<MTLBlitCommandEncoder> b = [f->cmd blitCommandEncoder];
    [b generateMipmapsForTexture:h->srcCube];
    [b endEncoding];
    c = [f->cmd computeCommandEncoder];
    [c setComputePipelineState:kp];
    [c setTexture:h->srcCube atIndex:0];
    for (int lv = 0; lv < SPEC_MIPS; lv++) {
        int size = SPEC_SIZE >> lv;
        id<MTLTexture> view = levelView(h->specCube, (NSUInteger)lv);
        [f->keep addObject:view];
        simd_float4 q = simd_make_float4((float)lv / (SPEC_MIPS - 1), ENV_SIZE, lv == 0 ? 1 : 256, (float)size);
        [c setTexture:view atIndex:1];
        [c setBytes:&q length:sizeof q atIndex:0];
        dispatch2(c, (NSUInteger)size, (NSUInteger)size, 6);
    }
    [c setComputePipelineState:ki];
    [c setTexture:h->srcCube atIndex:0];
    [c setTexture:h->irrCube atIndex:1];
    simd_uint4 iu = simd_make_uint4(32, 4, 0, 0);
    [c setBytes:&iu length:sizeof iu atIndex:0];
    dispatch2(c, 32, 32, 6);
    [c setComputePipelineState:kl];
    [c setTexture:h->srcCube atIndex:0];
    [c setTexture:map atIndex:1];
    [c setTexture:h->latlong atIndex:2];
    [c setBuffer:h->weight offset:0 atIndex:0];
    [c setBytes:&toa length:sizeof toa atIndex:1];
    [c setBytes:&u length:sizeof u atIndex:2];
    dispatch2(c, LL_W, LL_H, 1);
    simd_uint4 cu = simd_make_uint4(LL_W, LL_H, 0, 0);
    [c setComputePipelineState:kr];
    [c setBuffer:h->weight offset:0 atIndex:0];
    [c setBuffer:h->marg offset:0 atIndex:1];
    [c setBytes:&cu length:sizeof cu atIndex:2];
    [c dispatchThreads:MTLSizeMake(LL_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [c setComputePipelineState:km];
    [c setBuffer:h->marg offset:0 atIndex:0];
    [c setBytes:&cu length:sizeof cu atIndex:1];
    [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [c endEncoding];
    h->envVersion = s->envVersion;
    return true;
}

static bool rtUsable(JaiRNode *n) {
    return n->alive && n->visible && jrDrawsTriangles(n) && n->mesh->icount >= 3 &&
           (n->instances == nil || n->instanceCount > 0);
}

static int texIndex(NSMutableArray *list, NSMapTable *map, id<MTLTexture> t) {
    if (t == nil) return -1;
    NSNumber *k = [map objectForKey:t];
    if (k != nil) return k.intValue;
    [map setObject:@(list.count) forKey:t];
    [list addObject:t];
    return (int)list.count - 1;
}

static JaiRMesh *rtMesh(JaiRNode *n, bool pt) { return pt && n->windMesh != nil && n->mat.wind > 0 ? n->windMesh : n->mesh; }

static bool windMeshes(JaiRFrame *f, JaiRScene *s, bool *dirty) {
    id<MTLComputePipelineState> k = nil;
    id<MTLComputeCommandEncoder> c = nil;
    simd_float4 wind = simd_make_float4(s->env.wind[0], s->env.wind[1], s->env.gust, s->time);
    for (JaiRNode *n in s->nodes) {
        if (!rtUsable(n) || n->mat.wind <= 0 || n->instances != nil) continue;
        JaiRMesh *src = n->mesh;
        if (n->windMesh == nil || n->windMesh->vcount != src->vcount) {
            JaiRMesh *w = [[JaiRMesh alloc] init];
            w->vb = [gDevice newBufferWithLength:[src->vb length] options:MTLResourceStorageModePrivate];
            if (w->vb == nil) return jrFail("no room for wind-displaced vertices");
            w->ib = src->ib;
            w->tb = src->tb;
            w->vcount = src->vcount;
            w->icount = src->icount;
            w->prim = src->prim;
            w->center = src->center;
            n->windMesh = w;
            n->windTime = NAN;
        }
        if (n->windTime == s->time) continue;
        if (k == nil) {
            k = hqKernel(@"windDisplace");
            if (k == nil) return false;
            c = [f->cmd computeCommandEncoder];
            [c setComputePipelineState:k];
        }
        simd_float4x4 inv = simd_inverse(n->model);
        simd_float4 p = simd_make_float4(n->mat.wind, (float)src->vcount, 0, 0);
        [c setBuffer:src->vb offset:0 atIndex:0];
        [c setBuffer:n->windMesh->vb offset:0 atIndex:1];
        [c setBytes:&n->model length:sizeof n->model atIndex:2];
        [c setBytes:&inv length:sizeof inv atIndex:3];
        [c setBytes:&wind length:sizeof wind atIndex:4];
        [c setBytes:&p length:sizeof p atIndex:5];
        [c dispatchThreads:MTLSizeMake(src->vcount, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        n->windMesh->blas = nil;
        n->windTime = s->time;
        *dirty = true;
    }
    if (c != nil) [c endEncoding];
    return true;
}

static bool buildRt(JaiRFrame *f, JaiRScene *s, bool pt) {
    JaiRHqScene *h = hqScene(s);
    bool instanced = false;
    for (JaiRNode *n in s->nodes)
        if (n->instances != nil && rtUsable(n)) instanced = true;
    bool windDirty = false;
    if (pt && !windMeshes(f, s, &windDirty)) return false;
    if (h->rtVersion == s->version && !instanced && !windDirty && h->rtPt == pt && h->tlas != nil) return true;
    h->rtPt = pt;
    NSMutableArray<JaiRMesh *> *meshes = [[NSMutableArray alloc] init];
    NSMapTable *meshIndex = [NSMapTable strongToStrongObjectsMapTable];
    NSMutableArray *textures = [[NSMutableArray alloc] init];
    NSMapTable *texMap = [NSMapTable strongToStrongObjectsMapTable];
    uint32_t total = 0;
    for (JaiRNode *n in s->nodes) {
        if (!rtUsable(n)) continue;
        total += n->instances != nil ? n->instanceCount : 1;
        JaiRMesh *rm = rtMesh(n, pt);
        if ([meshIndex objectForKey:rm] == nil) {
            [meshIndex setObject:@(meshes.count) forKey:rm];
            [meshes addObject:rm];
        }
    }
    NSUInteger nodeCount = s->nodes.count ? s->nodes.count : 1;
    id<MTLBuffer> matBuf = [gDevice newBufferWithLength:sizeof(RtMat) * nodeCount options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf = [gDevice newBufferWithLength:sizeof(RtInst) * (total ? total : 1)
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> descBuf = [gDevice newBufferWithLength:sizeof(MTLAccelerationStructureInstanceDescriptor) *
                                                         (total ? total : 1)
                                                 options:MTLResourceStorageModeShared];
    if (matBuf == nil || instBuf == nil || descBuf == nil) return jrFail("no room for the ray tracing tables");
    bool needBlas = false;
    for (JaiRMesh *m in meshes)
        if (m->blas == nil) needBlas = true;
    if (needBlas) {
        id<MTLAccelerationStructureCommandEncoder> enc = [f->cmd accelerationStructureCommandEncoder];
        for (JaiRMesh *m in meshes)
            if (m->blas == nil && !jrBuildBlas(f, m, enc)) {
                [enc endEncoding];
                return false;
            }
        [enc endEncoding];
    }
    RtMat *mats = [matBuf contents];
    RtInst *insts = [instBuf contents];
    MTLAccelerationStructureInstanceDescriptor *ds = [descBuf contents];
    NSMutableArray *res = [[NSMutableArray alloc] init];
    for (JaiRMesh *m in meshes) {
        [res addObject:m->vb];
        [res addObject:m->ib];
        [res addObject:m->tb];
    }
    uint32_t k = 0;
    for (NSUInteger i = 0; i < s->nodes.count; i++) {
        JaiRNode *n = s->nodes[i];
        RtMat *rm = &mats[i];
        memset(rm, 0, sizeof *rm);
        const JaiRenderMaterial *mt = &n->mat;
        rm->base = simd_make_float4(mt->base[0], mt->base[1], mt->base[2], mt->base[3]);
        rm->emissive = simd_make_float4(mt->emissive[0], mt->emissive[1], mt->emissive[2], mt->metallic);
        rm->p0 = simd_make_float4(mt->roughness, mt->normalScale, mt->occlusion, mt->pointSize);
        rm->p1 = simd_make_float4(mt->alphaCutoff, mt->unlit ? 4.0f : (float)mt->alphaMode, (float)mt->doubleSided,
                                  mt->clearcoat);
        rm->p2 = simd_make_float4(mt->clearcoatRoughness, mt->transmission, mt->ior, mt->specular);
        rm->uv = simd_make_float4(mt->uv[0], mt->uv[1], mt->uv[2], mt->uv[3]);
        rm->p3 = simd_make_float4(mt->detail, mt->translucency, mt->wind, 0);
        rm->p4 = simd_make_float4(mt->canopy[0], mt->canopy[1], mt->canopy[2], mt->canopy[3]);
        rm->tex = simd_make_int4(texIndex(textures, texMap, n->tex[0]), texIndex(textures, texMap, n->tex[1]),
                                 texIndex(textures, texMap, n->tex[2]), texIndex(textures, texMap, n->tex[3]));
        rm->tex2 = simd_make_int4(texIndex(textures, texMap, n->tex[4]), -1, -1, -1);
        if (!rtUsable(n)) continue;
        uint32_t count = n->instances != nil ? n->instanceCount : 1;
        JaiRMesh *gm = rtMesh(n, pt);
        uint32_t mi = (uint32_t)[[meshIndex objectForKey:gm] unsignedIntValue];
        const float *cols = n->colors != nil ? (const float *)[n->colors contents] : NULL;
        for (uint32_t j = 0; j < count; j++) {
            simd_float4x4 m = n->instances != nil ? simd_mul(n->model, jrInstanceMatrix(n, j)) : n->model;
            simd_float4x4 nm = jrNormalMatrix(m);
            MTLAccelerationStructureInstanceDescriptor *d = &ds[k];
            memset(d, 0, sizeof *d);
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < 3; r++) d->transformationMatrix.columns[c].elements[r] = m.columns[c][r];
            bool masked = n->mat.alphaMode == 2 || jrTranslucent(n) || (n->mat.alphaMode == 0 && n->tex[0] != nil && n->mat.base[3] < 0.999f);
            d->options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                         (masked ? MTLAccelerationStructureInstanceOptionNonOpaque
                                 : MTLAccelerationStructureInstanceOptionOpaque);
            d->mask = n->mat.castShadows ? 0x03 : 0x01;
            d->accelerationStructureIndex = mi;
            RtInst *ri = &insts[k];
            memset(ri, 0, sizeof *ri);
            ri->vtx = gm->vb.gpuAddress;
            ri->idx = gm->ib.gpuAddress;
            ri->tan = gm->tb.gpuAddress;
            ri->mat = (uint32_t)i;
            ri->tint = cols != NULL ? simd_make_float4(cols[j * 4], cols[j * 4 + 1], cols[j * 4 + 2], cols[j * 4 + 3])
                                    : simd_make_float4(1, 1, 1, 1);
            ri->n0 = simd_make_float4(nm.columns[0].xyz, 0);
            ri->n1 = simd_make_float4(nm.columns[1].xyz, 0);
            ri->n2 = simd_make_float4(nm.columns[2].xyz, 0);
            k++;
        }
    }
    id<MTLBuffer> texBuf = [gDevice newBufferWithLength:8 * (textures.count ? textures.count : 1)
                                                options:MTLResourceStorageModeShared];
    MTLResourceID *ids = [texBuf contents];
    for (NSUInteger i = 0; i < textures.count; i++) {
        ids[i] = [(id<MTLTexture>)textures[i] gpuResourceID];
        [res addObject:textures[i]];
    }
    NSMutableArray *blas = [[NSMutableArray alloc] init];
    for (JaiRMesh *m in meshes) [blas addObject:m->blas];
    if (total > 0) {
        MTLInstanceAccelerationStructureDescriptor *td = [MTLInstanceAccelerationStructureDescriptor descriptor];
        td.instancedAccelerationStructures = blas;
        td.instanceCount = total;
        td.instanceDescriptorBuffer = descBuf;
        MTLAccelerationStructureSizes sizes = [gDevice accelerationStructureSizesWithDescriptor:td];
        if (h->tlas == nil || [h->tlas size] < sizes.accelerationStructureSize)
            h->tlas = [gDevice newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (h->scratch == nil || [h->scratch length] < sizes.buildScratchBufferSize)
            h->scratch = [gDevice newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
                                              options:MTLResourceStorageModePrivate];
        if (h->tlas == nil || h->scratch == nil) return jrFail("no room for the scene acceleration structure");
        id<MTLAccelerationStructureCommandEncoder> enc = [f->cmd accelerationStructureCommandEncoder];
        [enc buildAccelerationStructure:h->tlas descriptor:td scratchBuffer:h->scratch scratchBufferOffset:0];
        [enc endEncoding];
        [f->keep addObject:descBuf];
    }
    for (id<MTLAccelerationStructure> a in blas) [res addObject:a];
    h->instBuf = instBuf;
    h->matBuf = matBuf;
    h->texBuf = texBuf;
    h->resources = res;
    h->blas = blas;
    h->instCount = total;
    h->rtVersion = s->version;
    return true;
}

static void useRt(id encoder, JaiRHqScene *h, bool render) {
    for (id r in h->resources) {
        if (render)
            [(id<MTLRenderCommandEncoder>)encoder useResource:r
                                                        usage:MTLResourceUsageRead
                                                       stages:MTLRenderStageFragment];
        else
            [(id<MTLComputeCommandEncoder>)encoder useResource:r usage:MTLResourceUsageRead];
    }
}

static id<MTLTexture> rt(MTLPixelFormat fmt, int w, int h, MTLTextureUsage extra) {
    return jrMakeTexture(fmt, w, h, 1, MTLStorageModePrivate,
                         MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | extra);
}

static JaiRHqTarget *hqTarget(JaiRTarget *t) {
    JaiRHqTarget *q = t->hq;
    if (q != nil && q->w == t->w && q->h == t->h) return q;
    q = [[JaiRHqTarget alloc] init];
    int w = t->w, h = t->h;
    q->w = w;
    q->h = h;
    MTLTextureUsage rtu = MTLTextureUsageRenderTarget;
    q->hdr = rt(MTLPixelFormatRGBA16Float, w, h, rtu);
    q->depth = jrMakeTexture(MTLPixelFormatDepth32Float, w, h, 1, MTLStorageModePrivate,
                             MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    q->nr = rt(MTLPixelFormatRGBA16Float, w, h, rtu);
    q->vel = rt(MTLPixelFormatRG16Float, w, h, rtu);
    q->aoRaw = rt(MTLPixelFormatR16Float, w, h, 0);
    q->aoTmp = rt(MTLPixelFormatR16Float, w, h, 0);
    q->aoHist[0] = rt(MTLPixelFormatR16Float, w, h, 0);
    q->aoHist[1] = rt(MTLPixelFormatR16Float, w, h, 0);
    q->hist[0] = rt(MTLPixelFormatRGBA16Float, w, h, 0);
    q->hist[1] = rt(MTLPixelFormatRGBA16Float, w, h, 0);
    q->tmp = rt(MTLPixelFormatRGBA16Float, w, h, 0);
    q->tile = rt(MTLPixelFormatRG16Float, (w + 15) / 16, (h + 15) / 16, 0);
    q->nb = rt(MTLPixelFormatRG16Float, (w + 15) / 16, (h + 15) / 16, 0);
    int bw = w, bh = h;
    for (int i = 0; i < BLOOM_LEVELS; i++) {
        bw = bw > 1 ? bw / 2 : 1;
        bh = bh > 1 ? bh / 2 : 1;
        q->bloom[i] = rt(MTLPixelFormatRGBA16Float, bw, bh, 0);
    }
    q->expo = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset([q->expo contents], 0, 16);
    t->hq = q;
    return q;
}

static void ensureAccum(JaiRHqTarget *q, bool pt) {
    if (q->accum == nil) q->accum = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
    if (pt && q->aux == nil) {
        q->aux = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
        q->nacc = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
        q->irr[0] = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
        q->irr[1] = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
        q->gbuf = rt(MTLPixelFormatRGBA32Float, q->w, q->h, 0);
    }
}

static id<MTLRenderPipelineState> hqPipe(NSString *kind, MTLPixelFormat out) {
    NSString *key = [NSString stringWithFormat:@"hq/%@/%lu", kind, (unsigned long)out];
    return jrRenderPipe(key, ^(MTLRenderPipelineDescriptor *d) {
      id<MTLLibrary> lib = jrHqLibrary();
      bool full = [kind isEqualToString:@"sky"] || [kind isEqualToString:@"tonemap"];
      d.vertexFunction = [lib newFunctionWithName:full ? @"vsFullH" : @"vsHq"];
      NSString *fs = [kind hasPrefix:@"pre"]           ? @"fsPre"
                     : [kind isEqualToString:@"sky"]     ? @"fsSkyHq"
                     : [kind isEqualToString:@"tonemap"] ? @"fsTonemapHq"
                                                         : @"fsHq";
      bool mask = [kind hasSuffix:@"mask"];
      if ([fs isEqualToString:@"fsPre"] || [fs isEqualToString:@"fsHq"]) {
          MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
          [cv setConstantValue:&mask type:MTLDataTypeBool atIndex:0];
          d.fragmentFunction = [lib newFunctionWithName:fs constantValues:cv error:nil];
      } else {
          d.fragmentFunction = [lib newFunctionWithName:fs];
      }
      if ([kind hasPrefix:@"pre"]) {
          d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
          d.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
      } else {
          d.colorAttachments[0].pixelFormat = out;
      }
      if (![kind isEqualToString:@"tonemap"]) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      if ([kind isEqualToString:@"blend"]) {
          MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
          c.blendingEnabled = YES;
          c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
          c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
          c.sourceAlphaBlendFactor = MTLBlendFactorOne;
          c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      }
    });
}

static simd_float4x4 jitterMatrix(float jx, float jy, int w, int h) {
    simd_float4x4 j = matrix_identity_float4x4;
    j.columns[3].x = 2.0f * jx / (float)w;
    j.columns[3].y = -2.0f * jy / (float)h;
    return j;
}

static bool viewChanged(JaiRHqTarget *q, const JaiRenderView *v, JaiRScene *s) {
    float cur[24];
    memcpy(cur, v->pose, 16 * sizeof(float));
    cur[16] = v->fx;
    cur[17] = v->fy;
    cur[18] = v->cx;
    cur[19] = v->cy;
    cur[20] = v->orthoHeight;
    cur[21] = (float)v->ortho;
    cur[22] = v->nearZ;
    cur[23] = v->farZ;
    bool changed = memcmp(cur, q->lastView, sizeof cur) != 0 || q->lastScene != s->version || q->lastSceneObj != s;
    memcpy(q->lastView, cur, sizeof cur);
    q->lastScene = s->version;
    q->lastSceneObj = s;
    return changed;
}

static Slice frameH(JaiRFrame *f, JaiRTarget *t, JaiRHqTarget *q, JaiRScene *s, const JaiRenderView *v, float jx,
                    float jy) {
    Slice sl = jrArenaAlloc(f, sizeof(FrameH));
    FrameH *u = sl.ptr;
    memset(u, 0, sizeof *u);
    Intr in = jrIntrOf(v);
    simd_float4x4 view, proj;
    jrViewProj(v, in, &view, &proj);
    simd_float4x4 vp = simd_mul(proj, view);
    u->viewProjNJ = vp;
    u->viewProj = simd_mul(jitterMatrix(jx, jy, in.w, in.h), vp);
    u->prevViewProj = q->havePrev ? q->prevViewProj : vp;
    u->view = view;
    u->invView = simd_inverse(view);
    u->invViewProj = simd_inverse(vp);
    simd_float4 shadow = 0;
    u->env = envParams(s, false);
    float power = u->env.sunDir.w;
    JaiRenderEnv e = s->env;
    jrCascades(v, in, u->invView, &e, u->cascade, &u->splits, &u->texel, &shadow, t->shadowed && power > 0);
    u->shadow = shadow;
    for (int c = 0; c < (int)shadow.x && c < R_MAX_CASCADES; c++) {
        simd_float3 row = simd_make_float3(u->cascade[c].columns[0].z, u->cascade[c].columns[1].z,
                                           u->cascade[c].columns[2].z);
        float l = simd_length(row);
        u->cdepth[c] = l > 0 ? 1.0f / l : 1.0f;
    }
    u->camPos = simd_make_float4(v->pose[3], v->pose[7], v->pose[11], v->ortho ? 1.0f : 0.0f);
    u->misc = simd_make_float4(v->exposure, (float)s->lightCount, v->nearZ, v->farZ);
    u->intr = simd_make_float4(in.fx, in.fy, in.cx, in.cy);
    u->viewport = simd_make_float4((float)in.w, (float)in.h, v->ortho ? 1.0f : 0.0f, (float)(q->frame % 65536));
    u->jitter = simd_make_float4(jx, jy, SPEC_MIPS, v->orthoHeight);
    const JaiRenderSettings *st = &t->settings;
    bool rtOk = [gDevice supportsRaytracing] && hqScene(s)->instCount > 0;
    u->fx = simd_make_float4(st->ao && rtOk ? 1.0f : 0.0f, st->rtShadows ? 1.0f : 0.0f, st->rtReflections ? 1.0f : 0.0f,
                             rtOk ? 1.0f : 0.0f);
    u->fx2 = simd_make_float4(st->aoRadius > 0 ? st->aoRadius : 0.6f, st->aoStrength > 0 ? st->aoStrength : 1.0f,
                              st->accumulate ? 1.0f : 0.0f, 0);
    return sl;
}

static void writeNodesH(JaiRFrame *f, JaiRScene *s, Slice *out) {
    NSUInteger count = s->nodes.count;
    *out = jrArenaAlloc(f, sizeof(NodeH) * (count ? count : 1));
    NodeH *u = out->ptr;
    for (NSUInteger i = 0; i < count; i++) {
        JaiRNode *n = s->nodes[i];
        NodeH *x = &u[i];
        memset(x, 0, sizeof *x);
        if (!n->alive) continue;
        const JaiRenderMaterial *m = &n->mat;
        x->model = n->model;
        x->prevModel = n->prevModel;
        x->normalM = jrNormalMatrix(n->model);
        x->base = simd_make_float4(m->base[0], m->base[1], m->base[2], m->base[3]);
        x->emissive = simd_make_float4(m->emissive[0], m->emissive[1], m->emissive[2], m->metallic);
        x->p0 = simd_make_float4(m->roughness, m->normalScale, m->occlusion, m->pointSize);
        x->p1 = simd_make_float4(m->alphaCutoff, (float)m->alphaMode, (float)m->doubleSided, m->clearcoat);
        x->p2 = simd_make_float4(m->clearcoatRoughness, m->transmission, m->ior, m->specular);
        x->uv = simd_make_float4(m->uv[0], m->uv[1], m->uv[2], m->uv[3]);
        x->p3 = simd_make_float4(m->detail, m->translucency, m->wind, m->fade);
        x->p4 = simd_make_float4(m->canopy[0], m->canopy[1], m->canopy[2], m->canopy[3]);
        x->ids = simd_make_uint4(n->inst, n->cls, n->perInstance ? 1u : 0u, m->unlit ? 1u : 0u);
        x->counts = simd_make_uint4(n->pointStride, n->colorStride, n->colors != nil ? 1u : 0u,
                                    n->instances != nil ? n->instanceFormat : 0u);
        uint32_t mask = 0;
        for (int k = 0; k < R_TEXTURES; k++)
            if (n->tex[k] != nil) mask |= 1u << k;
        x->tex = simd_make_uint4(mask, 0, 0, 0);
    }
}

static bool needsDiscard(JaiRNode *n) { return n->mat.alphaMode == 2 || n->mat.fade > 0; }

static bool lateFoliage(JaiRNode *n) {
    return n->mat.translucency > 0 && !n->mat.castShadows && !needsDiscard(n) && !jrTranslucent(n);
}

static void drawNodesH(id<MTLRenderCommandEncoder> e, JaiRScene *s, Slice nodes, int pass, simd_float3 eye) {
    NSUInteger count = s->nodes.count;
    NSMutableArray *order = [[NSMutableArray alloc] init];
    NSMutableArray *keys = [[NSMutableArray alloc] init];
    for (NSUInteger i = 0; i < count; i++) {
        JaiRNode *n = s->nodes[i];
        if (!n->alive || !n->visible || !jrDrawsTriangles(n) || n->mesh->icount == 0) continue;
        if (n->instances != nil && n->instanceCount == 0) continue;
        bool tr = jrTranslucent(n);
        if ((pass == 2) != tr) continue;
        if (pass == 3) {
            if (!lateFoliage(n)) continue;
        } else if (pass != 2) {
            if (lateFoliage(n) || (pass == 1) != needsDiscard(n)) continue;
        }
        simd_float3 c = simd_mul(n->model, simd_make_float4(n->mesh->center, 1)).xyz;
        float d = simd_length(c - eye);
        [order addObject:@(i)];
        [keys addObject:@(pass == 2 ? -d : d)];
    }
    NSMutableArray *idx = [[NSMutableArray alloc] init];
    for (NSUInteger k = 0; k < order.count; k++) [idx addObject:@(k)];
    [idx sortUsingComparator:^NSComparisonResult(NSNumber *a, NSNumber *b) {
      return [keys[a.unsignedIntegerValue] compare:keys[b.unsignedIntegerValue]];
    }];
    NSMutableArray *sorted = [[NSMutableArray alloc] init];
    for (NSNumber *k in idx) [sorted addObject:order[k.unsignedIntegerValue]];
    for (NSNumber *num in sorted) {
        NSUInteger i = num.unsignedIntegerValue;
        JaiRNode *n = s->nodes[i];
        size_t off = nodes.off + i * sizeof(NodeH);
        [e setVertexBuffer:nodes.buf offset:off atIndex:2];
        [e setFragmentBuffer:nodes.buf offset:off atIndex:2];
        [e setVertexBuffer:n->instances != nil ? n->instances : gRDummy offset:0 atIndex:3];
        [e setVertexBuffer:n->colors != nil ? n->colors : gRDummy offset:0 atIndex:4];
        [e setVertexBuffer:n->mesh->tb offset:0 atIndex:5];
        for (int k = 0; k < R_TEXTURES; k++) [e setFragmentTexture:n->tex[k] != nil ? n->tex[k] : gRWhite atIndex:(NSUInteger)k];
        [e setVertexBuffer:n->mesh->vb offset:0 atIndex:0];
        NSUInteger inst = n->instances != nil ? n->instanceCount : 1;
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:n->mesh->icount
                       indexType:MTLIndexTypeUInt32
                     indexBuffer:n->mesh->ib
               indexBufferOffset:0
                   instanceCount:inst];
    }
}

static void computeJitter(JaiRTarget *t, JaiRHqTarget *q, float *jx, float *jy) {
    const JaiRenderSettings *st = &t->settings;
    *jx = *jy = 0;
    if (st->accumulate) {
        uint32_t i = q->accumCount + 1;
        float u1 = fmaxf(halton(i, 2), 1e-4f), u2 = halton(i, 3);
        float r = sqrtf(-2.0f * logf(u1)) * 0.42f;
        *jx = r * cosf(6.2831853f * u2);
        *jy = r * sinf(6.2831853f * u2);
    } else if (st->taa) {
        uint32_t i = (q->frame % 16) + 1;
        *jx = halton(i, 2) - 0.5f;
        *jy = halton(i, 3) - 0.5f;
    }
}

static simd_float4x4 lightView(simd_float3 eye, simd_float3 fwd, float fovy, float nearZ, float farZ) {
    simd_float3 up = fabsf(fwd.z) < 0.95f ? simd_make_float3(0, 0, 1) : simd_make_float3(1, 0, 0);
    simd_float3 r = simd_normalize(simd_cross(fwd, up));
    simd_float3 u = simd_cross(r, fwd);
    simd_float4x4 view = simd_matrix_from_rows(simd_make_float4(r, -simd_dot(r, eye)), simd_make_float4(u, -simd_dot(u, eye)),
                                               simd_make_float4(fwd, -simd_dot(fwd, eye)), simd_make_float4(0, 0, 0, 1));
    float c = 1.0f / tanf(fovy * 0.5f);
    simd_float4x4 proj = simd_matrix_from_rows(simd_make_float4(c, 0, 0, 0), simd_make_float4(0, c, 0, 0),
                                               simd_make_float4(0, 0, farZ / (farZ - nearZ), -farZ * nearZ / (farZ - nearZ)),
                                               simd_make_float4(0, 0, 1, 0));
    return simd_mul(proj, view);
}

static int localShadowViews(JaiRScene *s, float *lights, simd_float4x4 *views) {
    int n = 0;
    for (int i = 0; i < s->lightCount; i++) {
        float *l = lights + i * 16;
        if (l[11] < 0.5f) continue;
        bool spot = l[3] > 0.5f;
        int need = spot ? 1 : 6;
        if (n + need > LOCAL_VIEWS) break;
        simd_float3 eye = simd_make_float3(l[0], l[1], l[2]);
        float farZ = l[7] > 0 ? l[7] : 60.0f;
        if (spot) {
            float fov = 2.0f * acosf(fminf(fmaxf(l[13], -1.0f), 1.0f)) + 0.15f;
            views[n] = lightView(eye, simd_normalize(simd_make_float3(l[4], l[5], l[6])), fminf(fov, 3.0f), 0.05f, farZ);
        } else {
            const simd_float3 axes[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
            for (int k = 0; k < 6; k++) views[n + k] = lightView(eye, axes[k], 1.5707963f + 0.02f, 0.05f, farZ);
        }
        l[15] = (float)(n + 1);
        n += need;
    }
    return n;
}

static JaiRenderView thinLens(const JaiRenderView *v, const JaiRenderSettings *st, uint32_t index) {
    JaiRenderView out = *v;
    float u1 = halton(index, 5), u2 = halton(index, 7);
    float r = sqrtf(u1) * st->aperture * 0.5f, a = 6.2831853f * u2;
    float ox = r * cosf(a), oy = r * sinf(a);
    float zf = st->focusDistance > 0 ? st->focusDistance : 5.0f;
    out.pose[3] += -v->pose[1] * ox - v->pose[2] * oy;
    out.pose[7] += -v->pose[5] * ox - v->pose[6] * oy;
    out.pose[11] += -v->pose[9] * ox - v->pose[10] * oy;
    out.cx = v->cx + v->fx * ox / zf;
    out.cy = v->cy + v->fy * oy / zf;
    return out;
}

static bool rasterMain(JaiRTarget *t, JaiRScene *s, const JaiRenderView *view) {
    JaiRFrame *f = t->frame;
    JaiRHqTarget *q = hqTarget(t);
    const JaiRenderSettings *st = &t->settings;
    JaiRenderView lens = *view;
    if (st->accumulate && st->aperture > 0 && !view->ortho) lens = thinLens(view, st, q->accumCount + 1);
    const JaiRenderView *v = &lens;
    if (!bakeEnv(f, s)) return false;
    bool wantRt = (st->ao || st->rtShadows || st->rtReflections) && [gDevice supportsRaytracing];
    if (wantRt && !buildRt(f, s, false)) return false;
    JaiRHqScene *hs = hqScene(s);
    bool rtOn = wantRt && hs->instCount > 0 && hs->tlas != nil;
    bool changed = viewChanged(q, v, s);
    (void)changed;
    float jx, jy;
    computeJitter(t, q, &jx, &jy);
    Slice fu = frameH(f, t, q, s, v, jx, jy);
    FrameH *fh = fu.ptr;
    q->lastFrame = fu;
    if (!rtOn) fh->fx = simd_make_float4(0, 0, 0, 0);
    Slice nodes;
    writeNodesH(f, s, &nodes);
    simd_float3 eye = simd_make_float3(v->pose[3], v->pose[7], v->pose[11]);
    Slice lights = jrArenaAlloc(f, s->lightCount > 0 ? (size_t)s->lightCount * 64 : 64);
    if (s->lightCount > 0) memcpy(lights.ptr, [s->lights bytes], (size_t)s->lightCount * 64);
    Slice localMats = jrArenaAlloc(f, sizeof(simd_float4x4) * LOCAL_VIEWS);
    int localCount = 0;
    if (!(st->rtShadows && rtOn) && s->lightCount > 0) {
        localCount = localShadowViews(s, lights.ptr, localMats.ptr);
        if (localCount > 0) {
            if (q->localShadow == nil) {
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                             width:LOCAL_SIZE
                                                                                            height:LOCAL_SIZE
                                                                                         mipmapped:NO];
                d.textureType = MTLTextureType2DArray;
                d.arrayLength = LOCAL_VIEWS;
                d.storageMode = MTLStorageModePrivate;
                d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                q->localShadow = [gDevice newTextureWithDescriptor:d];
            }
            jrEncodeLocalShadows(f, s, v, localMats.ptr, localCount, q->localShadow);
        }
    }
    id<MTLRenderPipelineState> pre = hqPipe(@"pre", MTLPixelFormatInvalid);
    id<MTLRenderPipelineState> preMask = hqPipe(@"premask", MTLPixelFormatInvalid);
    id<MTLRenderPipelineState> opaque = hqPipe(@"opaque", MTLPixelFormatRGBA16Float);
    id<MTLRenderPipelineState> opaqueMask = hqPipe(@"opaquemask", MTLPixelFormatRGBA16Float);
    id<MTLRenderPipelineState> blend = hqPipe(@"blend", MTLPixelFormatRGBA16Float);
    id<MTLRenderPipelineState> sky = hqPipe(@"sky", MTLPixelFormatRGBA16Float);
    if (pre == nil || preMask == nil || opaque == nil || opaqueMask == nil || blend == nil || sky == nil) return false;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = q->nr;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[1].texture = q->vel;
    rp.colorAttachments[1].loadAction = MTLLoadActionClear;
    rp.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
    rp.colorAttachments[1].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = q->depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1.0;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
    [e setLabel:@"prepass"];
    [e setRenderPipelineState:pre];
    [e setDepthStencilState:gRDepthLess];
    [e setCullMode:MTLCullModeNone];
    [e setVertexBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentSamplerState:gRLinear atIndex:0];
    drawNodesH(e, s, nodes, 0, eye);
    [e setRenderPipelineState:preMask];
    drawNodesH(e, s, nodes, 1, eye);
    [e endEncoding];
    if (rtOn && st->ao) {
        id<MTLComputePipelineState> ka = hqKernel(@"aoTrace"), kb = hqKernel(@"aoBlur"), kt = hqKernel(@"aoTemporal");
        if (ka == nil || kb == nil || kt == nil) return false;
        id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
        [c setComputePipelineState:ka];
        [c setTexture:q->depth atIndex:0];
        [c setTexture:q->nr atIndex:1];
        [c setTexture:q->aoRaw atIndex:2];
        [c setBuffer:fu.buf offset:fu.off atIndex:0];
        [c setAccelerationStructure:hs->tlas atBufferIndex:1];
        [c setBuffer:hs->instBuf offset:0 atIndex:2];
        [c setBuffer:hs->matBuf offset:0 atIndex:3];
        [c setBuffer:hs->texBuf offset:0 atIndex:4];
        useRt(c, hs, false);
        dispatch2(c, (NSUInteger)(q->w + 1) / 2, (NSUInteger)(q->h + 1) / 2, 1);
        [c setComputePipelineState:kb];
        [c setTexture:q->aoRaw atIndex:0];
        [c setTexture:q->depth atIndex:1];
        [c setTexture:q->nr atIndex:2];
        [c setTexture:q->aoTmp atIndex:3];
        dispatch2(c, (NSUInteger)q->w, (NSUInteger)q->h, 1);
        [c setComputePipelineState:kt];
        int cur = (int)(q->frame & 1);
        simd_float4 p = simd_make_float4(st->accumulate || !q->histValid ? 1.0f : 0.0f, 0, 0, 0);
        [c setTexture:q->aoTmp atIndex:0];
        [c setTexture:q->aoHist[cur ^ 1] atIndex:1];
        [c setTexture:q->vel atIndex:2];
        [c setTexture:q->aoHist[cur] atIndex:3];
        [c setBytes:&p length:sizeof p atIndex:0];
        dispatch2(c, (NSUInteger)q->w, (NSUInteger)q->h, 1);
        [c endEncoding];
    }
    rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = q->hdr;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = q->depth;
    rp.depthAttachment.loadAction = MTLLoadActionLoad;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    e = [f->cmd renderCommandEncoderWithDescriptor:rp];
    [e setLabel:@"main hq"];
    [e setCullMode:MTLCullModeNone];
    [e setVertexBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentBuffer:fu.buf offset:fu.off atIndex:1];
    [e setRenderPipelineState:sky];
    [e setDepthStencilState:gRDepthEqual];
    [e setFragmentTexture:hs->srcCube atIndex:0];
    [e setFragmentTexture:hs->specCube atIndex:1];
    [e setFragmentTexture:s->envMap != nil ? s->envMap : gRWhite atIndex:2];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setRenderPipelineState:opaque];
    [e setDepthStencilState:gRDepthEqual];
    [e setFragmentBuffer:lights.buf offset:lights.off atIndex:3];
    [e setFragmentTexture:hs->irrCube atIndex:9];
    [e setFragmentTexture:localCount > 0 ? q->localShadow : gRNoShadow atIndex:10];
    [e setFragmentBuffer:localMats.buf offset:localMats.off atIndex:11];
    if (rtOn) {
        [e setFragmentAccelerationStructure:hs->tlas atBufferIndex:7];
        [e setFragmentBuffer:hs->instBuf offset:0 atIndex:8];
        [e setFragmentBuffer:hs->matBuf offset:0 atIndex:9];
        [e setFragmentBuffer:hs->texBuf offset:0 atIndex:10];
        useRt(e, hs, true);
    } else {
        [e setFragmentBuffer:gRDummy offset:0 atIndex:7];
        [e setFragmentBuffer:gRDummy offset:0 atIndex:8];
        [e setFragmentBuffer:gRDummy offset:0 atIndex:9];
        [e setFragmentBuffer:gRDummy offset:0 atIndex:10];
    }
    [e setFragmentTexture:t->shadowed ? t->shadow : gRNoShadow atIndex:5];
    [e setFragmentTexture:hs->specCube atIndex:6];
    [e setFragmentTexture:gBrdfLut atIndex:7];
    [e setFragmentTexture:st->ao && rtOn ? q->aoHist[q->frame & 1] : gRWhite atIndex:8];
    [e setFragmentSamplerState:gRLinear atIndex:0];
    drawNodesH(e, s, nodes, 0, eye);
    [e setRenderPipelineState:opaqueMask];
    drawNodesH(e, s, nodes, 1, eye);
    [e setRenderPipelineState:opaque];
    [e setDepthStencilState:gRDepthLess];
    drawNodesH(e, s, nodes, 3, eye);
    [e setDepthStencilState:gRDepthEqual];
    jrDrawExtras(e, f, s, v, jrIntrOf(v));
    [e setVertexBuffer:fu.buf offset:fu.off atIndex:1];
    [e setFragmentBuffer:fu.buf offset:fu.off atIndex:1];
    [e setRenderPipelineState:blend];
    [e setDepthStencilState:gRDepthRead];
    [e setFragmentSamplerState:gRLinear atIndex:0];
    drawNodesH(e, s, nodes, 2, eye);
    [e endEncoding];
    if (st->accumulate) {
        ensureAccum(q, false);
        id<MTLComputePipelineState> ka = hqKernel(@"accumAdd");
        if (ka == nil) return false;
        id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
        simd_uint4 u = simd_make_uint4(q->accumCount, 0, 0, 0);
        [c setComputePipelineState:ka];
        [c setTexture:q->hdr atIndex:0];
        [c setTexture:q->accum atIndex:1];
        [c setBytes:&u length:sizeof u atIndex:0];
        dispatch2(c, (NSUInteger)q->w, (NSUInteger)q->h, 1);
        [c endEncoding];
        q->accumCount++;
    }
    q->prevViewProj = fh->viewProjNJ;
    q->havePrev = true;
    for (JaiRNode *n in s->nodes) n->prevModel = n->model;
    return true;
}

static bool ptMain(JaiRTarget *t, JaiRScene *s, const JaiRenderView *v) {
    JaiRFrame *f = t->frame;
    JaiRHqTarget *q = hqTarget(t);
    const JaiRenderSettings *st = &t->settings;
    if (![gDevice supportsRaytracing]) return jrFail("path tracing needs a GPU with ray tracing");
    if (!bakeEnv(f, s) || !buildRt(f, s, true)) return false;
    JaiRHqScene *hs = hqScene(s);
    ensureAccum(q, true);
    bool changed = viewChanged(q, v, s) || q->lastTime != s->time;
    q->lastTime = s->time;
    if (changed && !st->accumulate) q->accumCount = 0;
    Slice fu = frameH(f, t, q, s, v, 0, 0);
    Slice lights = jrArenaAlloc(f, s->lightCount > 0 ? (size_t)s->lightCount * 64 : 64);
    if (s->lightCount > 0) memcpy(lights.ptr, [s->lights bytes], (size_t)s->lightCount * 64);
    id<MTLComputePipelineState> k = hqKernel(@"ptTrace");
    if (k == nil) return false;
    uint32_t spp = st->sppPerFrame > 0 ? (uint32_t)st->sppPerFrame : 1;
    id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
    [c setComputePipelineState:k];
    [c setTexture:q->accum atIndex:0];
    [c setTexture:q->aux atIndex:1];
    [c setTexture:q->nacc atIndex:2];
    [c setTexture:hs->srcCube atIndex:3];
    [c setTexture:s->envMap != nil ? s->envMap : gRWhite atIndex:4];
    [c setBuffer:fu.buf offset:fu.off atIndex:0];
    if (hs->instCount > 0) [c setAccelerationStructure:hs->tlas atBufferIndex:1];
    else [c setBuffer:gRDummy offset:0 atIndex:1];
    [c setBuffer:hs->instBuf offset:0 atIndex:2];
    [c setBuffer:hs->matBuf offset:0 atIndex:3];
    [c setBuffer:hs->texBuf offset:0 atIndex:4];
    [c setBuffer:lights.buf offset:lights.off atIndex:5];
    [c setBuffer:hs->weight offset:0 atIndex:6];
    [c setBuffer:hs->marg offset:0 atIndex:7];
    useRt(c, hs, false);
    simd_uint4 u = simd_make_uint4(q->accumCount, spp, (uint32_t)(st->maxBounces > 0 ? st->maxBounces : 6), 1);
    simd_float4 p = simd_make_float4(st->clampRadiance > 0 ? st->clampRadiance : 20.0f, st->aperture,
                                     st->focusDistance > 0 ? st->focusDistance : 5.0f, 0);
    [c setBytes:&u length:sizeof u atIndex:8];
    [c setBytes:&p length:sizeof p atIndex:9];
    MTLSize tg = MTLSizeMake(8, 8, 1);
    [c dispatchThreads:MTLSizeMake((NSUInteger)q->w, (NSUInteger)q->h, 1) threadsPerThreadgroup:tg];
    [c endEncoding];
    q->accumCount += spp;
    return true;
}

bool jrHqMain(JaiRTarget *t, JaiRScene *s, const JaiRenderView *v) {
    @autoreleasepool {
        if (jrHqLibrary() == nil) return false;
        if (t->settings.mode == 2) return ptMain(t, s, v);
        return rasterMain(t, s, v);
    }
}

static void bloomChain(id<MTLComputeCommandEncoder> c, JaiRHqTarget *q, id<MTLTexture> src) {
    id<MTLComputePipelineState> kd = hqKernel(@"bloomDown"), ku = hqKernel(@"bloomUp");
    [c setComputePipelineState:kd];
    id<MTLTexture> from = src;
    for (int i = 0; i < BLOOM_LEVELS; i++) {
        simd_float4 p = simd_make_float4(i == 0 ? 1.0f : 0.0f, 0, 0, 0);
        [c setTexture:from atIndex:0];
        [c setTexture:q->bloom[i] atIndex:1];
        [c setBytes:&p length:sizeof p atIndex:0];
        dispatch2(c, q->bloom[i].width, q->bloom[i].height, 1);
        from = q->bloom[i];
    }
    [c setComputePipelineState:ku];
    for (int i = BLOOM_LEVELS - 2; i >= 0; i--) {
        simd_float4 p = simd_make_float4(1.0f, 0, 0, 0);
        [c setTexture:q->bloom[i + 1] atIndex:0];
        [c setTexture:q->bloom[i] atIndex:1];
        [c setBytes:&p length:sizeof p atIndex:0];
        dispatch2(c, q->bloom[i].width, q->bloom[i].height, 1);
    }
}

bool jrHqPost(JaiRTarget *t, float exposure) {
    @autoreleasepool {
        JaiRFrame *f = t->frame;
        JaiRHqTarget *q = hqTarget(t);
        const JaiRenderSettings *st = &t->settings;
        bool pt = st->mode == 2;
        id<MTLTexture> src = q->hdr;
        id<MTLComputeCommandEncoder> c = [f->cmd computeCommandEncoder];
        NSUInteger W = (NSUInteger)q->w, H = (NSUInteger)q->h;
        if (pt) {
            if (q->accumCount == 0) {
                [c endEncoding];
                return true;
            }
            float inv = 1.0f / (float)q->accumCount;
            simd_float4 p = simd_make_float4(inv, 0, 0, 0);
            [c setComputePipelineState:hqKernel(@"ptResolve")];
            [c setTexture:q->accum atIndex:0];
            [c setTexture:q->aux atIndex:1];
            [c setTexture:q->nacc atIndex:2];
            [c setTexture:q->irr[0] atIndex:3];
            [c setTexture:q->gbuf atIndex:4];
            [c setBytes:&p length:sizeof p atIndex:0];
            dispatch2(c, W, H, 1);
            int cur = 0;
            if (st->denoise) {
                [c setComputePipelineState:hqKernel(@"ptAtrous")];
                for (int i = 0; i < 5; i++) {
                    simd_float4 ap = simd_make_float4((float)(1 << i), 4.0f, 0, 0);
                    [c setTexture:q->irr[cur] atIndex:0];
                    [c setTexture:q->gbuf atIndex:1];
                    [c setTexture:q->irr[cur ^ 1] atIndex:2];
                    [c setBytes:&ap length:sizeof ap atIndex:0];
                    dispatch2(c, W, H, 1);
                    cur ^= 1;
                }
            }
            [c setComputePipelineState:hqKernel(@"ptCompose")];
            [c setTexture:q->irr[cur] atIndex:0];
            [c setTexture:q->aux atIndex:1];
            [c setTexture:q->hdr atIndex:2];
            [c setBytes:&p length:sizeof p atIndex:0];
            dispatch2(c, W, H, 1);
        } else if (st->accumulate) {
            if (q->accumCount > 0) {
                simd_float4 p = simd_make_float4(1.0f / (float)q->accumCount, 0, 0, 0);
                [c setComputePipelineState:hqKernel(@"accumResolve")];
                [c setTexture:q->accum atIndex:0];
                [c setTexture:q->hdr atIndex:1];
                [c setBytes:&p length:sizeof p atIndex:0];
                dispatch2(c, W, H, 1);
            }
        } else {
            if (st->taa) {
                simd_float4 p = simd_make_float4(q->histValid ? 0.0f : 1.0f, 0.1f, 0, 0);
                [c setComputePipelineState:hqKernel(@"taaResolve")];
                [c setTexture:q->hdr atIndex:0];
                [c setTexture:q->hist[q->histIdx ^ 1] atIndex:1];
                [c setTexture:q->depth atIndex:2];
                [c setTexture:q->vel atIndex:3];
                [c setTexture:q->hist[q->histIdx] atIndex:4];
                [c setBuffer:q->lastFrame.buf offset:q->lastFrame.off atIndex:0];
                [c setBytes:&p length:sizeof p atIndex:1];
                dispatch2(c, W, H, 1);
                src = q->hist[q->histIdx];
                q->ranTaa = true;
            }
            if (st->aperture > 0 && q->lastFrame.buf != nil) {
                if (q->dof == nil) q->dof = rt(MTLPixelFormatRGBA16Float, q->w, q->h, 0);
                FrameH *fh = q->lastFrame.ptr;
                simd_float4 p = simd_make_float4(st->aperture, st->focusDistance > 0 ? st->focusDistance : 5.0f,
                                                 fh->intr.x, (float)q->frame);
                [c setComputePipelineState:hqKernel(@"dofTile")];
                [c setTexture:q->depth atIndex:0];
                [c setTexture:q->tile atIndex:1];
                [c setBuffer:q->lastFrame.buf offset:q->lastFrame.off atIndex:0];
                [c setBytes:&p length:sizeof p atIndex:1];
                dispatch2(c, q->tile.width, q->tile.height, 1);
                [c setComputePipelineState:hqKernel(@"dofDilate")];
                [c setTexture:q->tile atIndex:0];
                [c setTexture:q->nb atIndex:1];
                dispatch2(c, q->nb.width, q->nb.height, 1);
                [c setComputePipelineState:hqKernel(@"dofGather")];
                [c setTexture:src atIndex:0];
                [c setTexture:q->depth atIndex:1];
                [c setTexture:q->dof atIndex:2];
                [c setTexture:q->nb atIndex:3];
                [c setBuffer:q->lastFrame.buf offset:q->lastFrame.off atIndex:0];
                [c setBytes:&p length:sizeof p atIndex:1];
                dispatch2(c, W, H, 1);
                src = q->dof;
            }
            if (st->motionBlur) {
                float scale = st->motionBlurScale > 0 ? st->motionBlurScale : 0.5f;
                simd_float4 p = simd_make_float4(scale, 48.0f, (float)q->frame, 0);
                [c setComputePipelineState:hqKernel(@"mbTile")];
                [c setTexture:q->vel atIndex:0];
                [c setTexture:q->tile atIndex:1];
                [c setBytes:&p length:sizeof p atIndex:0];
                dispatch2(c, q->tile.width, q->tile.height, 1);
                [c setComputePipelineState:hqKernel(@"mbNeighbor")];
                [c setTexture:q->tile atIndex:0];
                [c setTexture:q->nb atIndex:1];
                dispatch2(c, q->nb.width, q->nb.height, 1);
                [c setComputePipelineState:hqKernel(@"mbGather")];
                [c setTexture:src atIndex:0];
                [c setTexture:q->depth atIndex:1];
                [c setTexture:q->vel atIndex:2];
                [c setTexture:q->nb atIndex:3];
                [c setTexture:q->tmp atIndex:4];
                [c setBytes:&p length:sizeof p atIndex:0];
                dispatch2(c, W, H, 1);
                src = q->tmp;
            }
        }
        if (st->noiseShot > 0 || st->noiseRead > 0) {
            simd_float4 p = simd_make_float4(st->noiseShot, st->noiseRead, st->noiseSeed, (float)q->frame);
            [c setComputePipelineState:hqKernel(@"sensorNoise")];
            [c setTexture:src atIndex:0];
            [c setTexture:q->tmp atIndex:1];
            [c setBytes:&p length:sizeof p atIndex:0];
            dispatch2(c, W, H, 1);
            src = q->tmp;
        }
        if (st->autoExposure) {
            bool snap = !q->expoValid || pt || st->accumulate;
            simd_float4 p = simd_make_float4(snap ? 1.0f : 0.0f, 0.05f, 0, 0);
            [c setComputePipelineState:hqKernel(@"exposureReduce")];
            [c setTexture:src atIndex:0];
            [c setBuffer:q->expo offset:0 atIndex:0];
            [c setBytes:&p length:sizeof p atIndex:1];
            [c dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q->expoValid = true;
        }
        if (st->bloom) bloomChain(c, q, src);
        [c endEncoding];
        id<MTLRenderPipelineState> tp = hqPipe(@"tonemap", [t->out pixelFormat]);
        if (tp == nil) return false;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = t->out;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [f->cmd renderCommandEncoderWithDescriptor:rp];
        [e setLabel:@"tonemap hq"];
        [e setRenderPipelineState:tp];
        simd_float4 tpar[3] = {
            simd_make_float4(exposure > 0 ? exposure : 1.0f, st->exposureComp,
                             st->bloom ? (st->bloomStrength > 0 ? st->bloomStrength : 0.04f) : 0.0f, st->vignette),
            simd_make_float4(st->autoExposure ? 1.0f : 0.0f, (float)st->tonemap, (float)q->frame, st->sharpen),
            simd_make_float4(st->grain, 0, 0, 0)};
        [e setFragmentBytes:tpar length:sizeof tpar atIndex:0];
        [e setFragmentBuffer:q->expo offset:0 atIndex:1];
        [e setFragmentTexture:src atIndex:0];
        [e setFragmentTexture:q->bloom[0] atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        return true;
    }
}

void jrHqFrameDone(JaiRTarget *t) {
    JaiRHqTarget *q = t->hq;
    if (q == nil) return;
    if (q->ranTaa) {
        q->histIdx ^= 1;
        q->histValid = true;
        q->ranTaa = false;
    }
    q->frame++;
}

void jaiRenderTargetSettings(void *target, const JaiRenderSettings *settings) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    bool reset = t->settings.mode != settings->mode || t->settings.accumulate != settings->accumulate;
    t->settings = *settings;
    if (reset && t->hq != nil) {
        JaiRHqTarget *q = t->hq;
        q->accumCount = 0;
        q->histValid = false;
    }
}

void jaiRenderTargetReset(void *target) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    if (t->hq == nil) return;
    JaiRHqTarget *q = t->hq;
    q->accumCount = 0;
    q->histValid = false;
}

int jaiRenderTargetSamples(void *target) {
    JaiRTarget *t = (__bridge JaiRTarget *)target;
    return t->hq != nil ? (int)((JaiRHqTarget *)t->hq)->accumCount : 0;
}

