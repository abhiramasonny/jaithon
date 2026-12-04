// Batched multi-world cameras: per-world cameras and randomized looks, body-bound and shared nodes drawn as one
// layered instanced pass per node, ray-traced sun shadows kept inside each world, and annotator outputs.

struct BatchNode {
    float4x4 model;
    float4x4 normalM;
    float4 base;
    float4 emissive;
    float4 pbr;
    uint4 flags;
    uint4 ids;
    uint4 bind;
};

struct BatchU {
    float4 intr;
    float4 clip;
    uint4 info;
    float4 sunDir;
    float4 sunColor;
    float4 zenith;
    float4 ground;
    uint4 opt;
    float4 dr0;
    float4 dr1;
};

struct WorldP {
    float4 sun;
    float4 color;
    float4 intr;
    uint4 seed;
};

struct InstDesc {
    packed_float3 c[4];
    uint options;
    uint mask;
    uint table;
    uint index;
};

struct BodyRef {
    float4x4 local;
    uint4 p;
};

static float4x4 bodyMatrix(device const float *poses, uint i) { return instMatrixH(poses, i, 2); }

static float3 worldOffset(uint world, constant BatchU &u) {
    uint g = max(uint(u.dr1.z), 1u);
    return float3(float(world % g), float(world / g), 0.0) * u.dr1.y;
}

kernel void batchCams(device const float *poses [[buffer(0)]], device float4x4 *cams [[buffer(1)]],
                      device float4x4 *views [[buffer(2)]], constant BatchU &u [[buffer(3)]],
                      device const WorldP *wp [[buffer(4)]], device float4 *eyes [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= u.info.y) return;
    float4x4 pose;
    if (u.info.z == 1) {
        device const float *m = poses + i * 16;
        pose = transpose(float4x4(float4(m[0], m[1], m[2], m[3]), float4(m[4], m[5], m[6], m[7]),
                                  float4(m[8], m[9], m[10], m[11]), float4(m[12], m[13], m[14], m[15])));
    } else {
        pose = instMatrixH(poses, i, 2);
    }
    float3x3 rt = transpose(float3x3(pose[0].xyz, pose[1].xyz, pose[2].xyz));
    float3 t = pose[3].xyz;
    float4x4 inv = float4x4(float4(rt[0], 0.0), float4(rt[1], 0.0), float4(rt[2], 0.0), float4(-(rt * t), 1.0));
    float4x4 optical = float4x4(float4(0, 0, 1, 0), float4(-1, 0, 0, 0), float4(0, -1, 0, 0), float4(0, 0, 0, 1));
    float4x4 view = optical * inv;
    float4 k = u.opt.w != 0 ? wp[i].intr : u.intr;
    float n = u.clip.x, f = u.clip.y, W = u.clip.z, H = u.clip.w;
    float4x4 proj = float4x4(float4(2.0 * k.x / W, 0, 0, 0), float4(0, -2.0 * k.y / H, 0, 0),
                             float4(2.0 * (k.z + 0.5) / W - 1.0, 1.0 - 2.0 * (k.w + 0.5) / H, f / (f - n), 1.0),
                             float4(0, 0, -f * n / (f - n), 0));
    cams[i] = proj * view;
    views[i] = view;
    eyes[i] = float4(t, 1.0);
}

kernel void batchTlas(device const float *poses [[buffer(0)]], device const BodyRef *refs [[buffer(1)]],
                      device InstDesc *out [[buffer(2)]], constant BatchU &u [[buffer(3)]],
                      constant uint &count [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= count || g.y >= u.info.y) return;
    BodyRef r = refs[g.x];
    float4x4 m = bodyMatrix(poses, g.y * u.opt.z + r.p.x) * r.local;
    m[3].xyz += worldOffset(g.y, u);
    InstDesc d;
    for (int c = 0; c < 4; c++) d.c[c] = packed_float3(m[c].xyz);
    d.options = 5u;
    d.mask = 0xFFu;
    d.table = 0u;
    d.index = r.p.y;
    out[g.y * count + g.x] = d;
}

struct BOut {
    float4 pos [[position]];
    uint layer [[render_target_array_index]];
    float3 normal;
    float3 wpos;
    float4 prevClip;
    float2 uv;
    float4 color;
    float viewZ;
    uint inst [[flat]];
    uint world [[flat]];
};

vertex BOut vsBatch(uint vid [[vertex_id]], uint iid [[instance_id]], device const Vtx *v [[buffer(0)]],
                    constant BatchU &u [[buffer(1)]], constant BatchNode &n [[buffer(2)]],
                    device const float *inst [[buffer(3)]], device const float *icol [[buffer(4)]],
                    device const float4x4 *cams [[buffer(5)]], device const float4x4 *views [[buffer(6)]],
                    device const float *body [[buffer(7)]], device const float *prevBody [[buffer(8)]],
                    device const float4x4 *prevCams [[buffer(9)]]) {
    uint per = max(n.bind.y, 1u);
    uint world = u.info.x + iid / per;
    uint j = iid % per;
    float4x4 m = n.model;
    float4x4 pm = n.model;
    float3x3 nm = upper3H(n.normalM);
    if (n.bind.x != 0) {
        uint bi = world * u.opt.z + n.bind.x - 1;
        float4x4 b = bodyMatrix(body, bi);
        m = b * n.model;
        pm = bodyMatrix(prevBody, bi) * n.model;
        nm = upper3H(b) * nm;
    } else if (n.flags.x != 0) {
        float4x4 im = instMatrixH(inst, j, n.flags.x);
        m = m * im;
        pm = m;
        nm = nm * upper3H(im);
    }
    Vtx x = v[vid];
    float4 w = m * float4(float3(x.p), 1.0);
    BOut o;
    o.pos = cams[world] * w;
    o.prevClip = prevCams[world] * (pm * float4(float3(x.p), 1.0));
    o.layer = world - u.info.x;
    o.normal = nm * float3(x.n);
    o.wpos = w.xyz;
    o.uv = float2(x.uv);
    o.color = n.base;
    if (n.flags.y != 0) o.color *= float4(icol[j * 4], icol[j * 4 + 1], icol[j * 4 + 2], icol[j * 4 + 3]);
    o.viewZ = (views[world] * w).z;
    o.inst = n.ids.x + (n.ids.z != 0 ? j : 0u);
    o.world = world;
    return o;
}

struct BatchTex {
    texture2d<float> base [[texture(0)]];
    texture2d<float> mr [[texture(1)]];
    array<texture2d<float>, 8> pool [[texture(2)]];
};

static float3 hueRotate(float3 c, float a) {
    float3 k = float3(0.57735);
    float ca = cos(a);
    return c * ca + cross(k, c) * sin(a) + k * dot(k, c) * (1.0 - ca);
}

static float randU(uint h, uint salt) { return float(pcgHash(h ^ (salt * 0x9E3779B9u)) & 0xFFFFFFu) / 16777216.0; }

static bool sunBlocked(float3 p, float3 l, uint world, constant BatchU &u, instance_acceleration_structure shared,
                       instance_acceleration_structure worlds) {
    intersector<triangle_data, instancing> isect;
    isect.accept_any_intersection(true);
    if (u.opt.y & 2u) {
        ray r(p, l, 1e-3, 1e4);
        if (isect.intersect(r, shared).type != intersection_type::none) return true;
    }
    if (u.opt.y & 4u) {
        ray r(p + worldOffset(world, u), l, 1e-3, 1e4);
        if (isect.intersect(r, worlds).type != intersection_type::none) return true;
    }
    return false;
}

static float3 facing(BOut in, device const float4 *eyes) {
    float3 N = normalize(in.normal);
    return dot(N, eyes[in.world].xyz - in.wpos) < 0.0 ? -N : N;
}

static float3 shadeBatch(BOut in, bool front, constant BatchU &u, constant BatchNode &n, device const WorldP *wp,
                         device const float4 *eyes, BatchTex t, sampler s, instance_acceleration_structure shared,
                         instance_acceleration_structure worlds) {
    float4 b = in.color;
    float rough = n.pbr.x, metal = n.pbr.y;
    bool rnd = u.opt.w != 0;
    uint h = rnd ? pcgHash(wp[in.world].seed.x ^ (n.ids.w * 0x85EBCA6Bu + 0x27D4EB2Fu)) : 0u;
    if (rnd && n.bind.w != 0 && u.dr1.w > 0.0) {
        uint k = min(uint(randU(h, 7u) * u.dr1.w), uint(u.dr1.w) - 1u);
        b *= t.pool[k].sample(s, in.uv);
    } else if (n.flags.w != 0) {
        b *= t.base.sample(s, in.uv);
    }
    if (n.bind.z != 0) {
        float4 q = t.mr.sample(s, in.uv);
        rough *= q.g;
        metal *= q.b;
    }
    if (rnd) {
        b.rgb = max(hueRotate(b.rgb, u.dr0.y * (randU(h, 1u) * 2.0 - 1.0) * 3.14159265), 0.0);
        b.rgb *= max(1.0 + u.dr0.x * (randU(h, 2u) * 2.0 - 1.0), 0.0);
        if (u.dr0.w > 0.0) rough = mix(u.dr0.z, u.dr0.w, randU(h, 3u));
        if (randU(h, 4u) < u.dr1.x) metal = 1.0;
    }
    if (n.flags.z != 0) return b.rgb + n.emissive.rgb;
    float3 N = facing(in, eyes);
    float3 L = rnd ? wp[in.world].sun.xyz : -normalize(u.sunDir.xyz);
    float3 sunC = rnd ? wp[in.world].color.rgb : u.sunColor.rgb;
    float amb = u.zenith.w * (rnd ? wp[in.world].color.w : 1.0);
    float NL = dot(N, L);
    float vis = 1.0;
    if ((u.opt.y & 1u) && NL > 0.0 && sunBlocked(in.wpos + N * 2e-3, L, in.world, u, shared, worlds)) vis = 0.0;
    float hemi = 0.5 + 0.5 * N.z;
    float3 skyAmb = mix(u.ground.rgb, u.zenith.rgb, hemi) * amb;
    float3 c;
    if (u.opt.x == 0) {
        c = b.rgb * (sunC * max(NL, 0.0) * vis / PI + skyAmb) + n.emissive.rgb;
    } else {
        float3 V = normalize(eyes[in.world].xyz - in.wpos);
        float a = max(rough * rough, 2e-3);
        float NV = max(dot(N, V), 1e-3);
        float3 F0 = mix(float3(0.04), b.rgb, metal);
        float3 diff = b.rgb * (1.0 - metal);
        c = n.emissive.rgb;
        if (NL > 0.0) {
            float3 H = normalize(L + V);
            float NH = max(dot(N, H), 0.0);
            float d = NH * NH * (a * a - 1.0) + 1.0;
            float D = a * a / (PI * d * d);
            float kk = a * 0.5;
            float G = NL / (NL * (1.0 - kk) + kk) * NV / (NV * (1.0 - kk) + kk);
            float3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
            c += (diff * (1.0 - F) / PI + D * G * F / (4.0 * NL * NV + 1e-4)) * sunC * NL * vis;
        }
        float3 R = reflect(-V, N);
        float3 env = mix(u.ground.rgb, u.zenith.rgb, 0.5 + 0.5 * R.z) * amb;
        float2 ab = float2(1.04, -1.04) * pow(1.0 - rough, 3.0) * exp2(-9.28 * NV) + float2(-0.0275, 0.0425);
        float3 spec = F0 * max(ab.x * (1.0 - rough * 0.5) + 0.3, 0.0) + ab.y;
        c += diff * skyAmb + mix(skyAmb, env, 1.0 - rough) * saturate(spec);
    }
    return c;
}

struct BFrag {
    float4 color [[color(0)]];
    float depth [[color(1)]];
    uint2 ids [[color(2)]];
};

struct BFragFull {
    float4 color [[color(0)]];
    float depth [[color(1)]];
    uint2 ids [[color(2)]];
    float4 normal [[color(3)]];
    float2 flow [[color(4)]];
};

static float4 tonemapBatch(float3 c, constant BatchU &u) {
    c *= u.sunColor.w;
    return float4(c / (1.0 + luminance(c) * 0.25), 1.0);
}

fragment BFrag fsBatch(BOut in [[stage_in]], bool front [[front_facing]], constant BatchU &u [[buffer(1)]],
                       constant BatchNode &n [[buffer(2)]], device const WorldP *wp [[buffer(3)]],
                       device const float4 *eyes [[buffer(4)]], instance_acceleration_structure shared [[buffer(5)]],
                       instance_acceleration_structure worlds [[buffer(6)]], BatchTex t, sampler s [[sampler(0)]]) {
    BFrag o;
    o.color = tonemapBatch(shadeBatch(in, front, u, n, wp, eyes, t, s, shared, worlds), u);
    o.depth = in.viewZ;
    o.ids = uint2(in.inst, n.ids.y);
    return o;
}

fragment BFragFull fsBatchFull(BOut in [[stage_in]], bool front [[front_facing]], constant BatchU &u [[buffer(1)]],
                               constant BatchNode &n [[buffer(2)]], device const WorldP *wp [[buffer(3)]],
                               device const float4 *eyes [[buffer(4)]],
                               instance_acceleration_structure shared [[buffer(5)]],
                               instance_acceleration_structure worlds [[buffer(6)]],
                               device const float4x4 *views [[buffer(7)]], BatchTex t, sampler s [[sampler(0)]]) {
    BFragFull o;
    o.color = tonemapBatch(shadeBatch(in, front, u, n, wp, eyes, t, s, shared, worlds), u);
    o.depth = in.viewZ;
    o.ids = uint2(in.inst, n.ids.y);
    float3 N = normalize(upper3H(views[in.world]) * facing(in, eyes));
    o.normal = float4(N * 0.5 + 0.5, 1.0);
    float2 prev = (float2(in.prevClip.x, -in.prevClip.y) / in.prevClip.w * 0.5 + 0.5) * u.clip.zw;
    o.flow = in.pos.xy - prev;
    return o;
}

kernel void batchCopy(texture2d_array<float> color [[texture(0)]], texture2d_array<float> depth [[texture(1)]],
                      texture2d_array<uint> ids [[texture(2)]], texture2d_array<float> normal [[texture(3)]],
                      texture2d_array<float> flow [[texture(4)]], device uint *rgbOut [[buffer(0)]],
                      device float *depthOut [[buffer(1)]], device uint *idOut [[buffer(2)]],
                      device uint *clsOut [[buffer(3)]], device uint *normalOut [[buffer(4)]],
                      device float2 *flowOut [[buffer(5)]], constant BatchU &u [[buffer(6)]],
                      uint3 g [[thread_position_in_grid]]) {
    uint W = uint(u.clip.z), H = uint(u.clip.w);
    if (g.x >= W || g.y >= H || g.z + u.info.x >= u.info.y) return;
    uint idx = (g.z + u.info.x) * W * H + g.y * W + g.x;
    uint m = u.info.w;
    if (m & 1u) {
        float4 c = color.read(g.xy, g.z);
        uint r = uint(saturate(c.r) * 255.0 + 0.5), gg = uint(saturate(c.g) * 255.0 + 0.5), b = uint(saturate(c.b) * 255.0 + 0.5);
        rgbOut[idx] = r | (gg << 8) | (b << 16) | (255u << 24);
    }
    if (m & 2u) depthOut[idx] = depth.read(g.xy, g.z).r;
    if (m & 12u) {
        uint2 v = ids.read(g.xy, g.z).rg;
        if (m & 4u) idOut[idx] = v.x;
        if (m & 8u) clsOut[idx] = v.y;
    }
    if (m & 16u) {
        float4 nn = normal.read(g.xy, g.z);
        normalOut[idx] = uint(nn.x * 255.0 + 0.5) | (uint(nn.y * 255.0 + 0.5) << 8) | (uint(nn.z * 255.0 + 0.5) << 16) |
                         (uint(nn.w * 255.0 + 0.5) << 24);
    }
    if (m & 32u) flowOut[idx] = flow.read(g.xy, g.z).rg;
}
