// Batched multi-world cameras: per-world view matrices from pose arrays, one instanced layered draw per node
// across every world, and a copy of the layered color, depth and id targets into world-major arrays.

struct BatchNode {
    float4x4 model;
    float4x4 normalM;
    float4 base;
    float4 emissive;
    uint4 flags;
    uint4 ids;
};

struct BatchU {
    float4 intr;
    float4 clip;
    uint4 info;
    float4 sunDir;
    float4 sunColor;
    float4 zenith;
    float4 ground;
};

kernel void batchCams(device const float *poses [[buffer(0)]], device float4x4 *cams [[buffer(1)]],
                      device float4x4 *views [[buffer(2)]], constant BatchU &u [[buffer(3)]],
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
    float3x3 r = float3x3(pose[0].xyz, pose[1].xyz, pose[2].xyz);
    float3x3 rt = transpose(r);
    float3 t = pose[3].xyz;
    float4x4 inv = float4x4(float4(rt[0], 0.0), float4(rt[1], 0.0), float4(rt[2], 0.0), float4(-(rt * t), 1.0));
    float4x4 optical = float4x4(float4(0, 0, 1, 0), float4(-1, 0, 0, 0), float4(0, -1, 0, 0), float4(0, 0, 0, 1));
    float4x4 view = optical * inv;
    float n = u.clip.x, f = u.clip.y, W = u.clip.z, H = u.clip.w;
    float4x4 proj = float4x4(float4(2.0 * u.intr.x / W, 0, 0, 0), float4(0, -2.0 * u.intr.y / H, 0, 0),
                             float4(2.0 * (u.intr.z + 0.5) / W - 1.0, 1.0 - 2.0 * (u.intr.w + 0.5) / H, f / (f - n), 1.0),
                             float4(0, 0, -f * n / (f - n), 0));
    cams[i] = proj * view;
    views[i] = view;
}

struct BOut {
    float4 pos [[position]];
    uint layer [[render_target_array_index]];
    float3 normal;
    float2 uv;
    float4 color;
    float viewZ;
    uint inst [[flat]];
};

vertex BOut vsBatch(uint vid [[vertex_id]], uint iid [[instance_id]], device const Vtx *v [[buffer(0)]],
                    constant BatchU &u [[buffer(1)]], constant BatchNode &n [[buffer(2)]],
                    device const float *inst [[buffer(3)]], device const float *icol [[buffer(4)]],
                    device const float4x4 *cams [[buffer(5)]], device const float4x4 *views [[buffer(6)]]) {
    uint world = iid;
    float4x4 m = n.model;
    float3x3 nm = upper3H(n.normalM);
    if (n.flags.x != 0) {
        float4x4 im = instMatrixH(inst, world, n.flags.x);
        m = m * im;
        nm = nm * upper3H(im);
    }
    Vtx x = v[vid];
    float4 w = m * float4(float3(x.p), 1.0);
    BOut o;
    o.pos = cams[world] * w;
    o.layer = world - u.info.x;
    o.normal = nm * float3(x.n);
    o.uv = float2(x.uv);
    o.color = n.base;
    if (n.flags.y != 0) o.color *= float4(icol[world * 4], icol[world * 4 + 1], icol[world * 4 + 2], icol[world * 4 + 3]);
    o.viewZ = (views[world] * w).z;
    o.inst = n.ids.z != 0 ? n.ids.x + world : n.ids.x;
    return o;
}

struct BFrag {
    float4 color [[color(0)]];
    float depth [[color(1)]];
    uint inst [[color(2)]];
};

fragment BFrag fsBatch(BOut in [[stage_in]], constant BatchU &u [[buffer(1)]], constant BatchNode &n [[buffer(2)]],
                       texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 b = in.color;
    if (n.flags.w != 0) b *= tex.sample(s, in.uv);
    BFrag o;
    o.depth = in.viewZ;
    o.inst = in.inst;
    if (n.flags.z != 0) {
        o.color = float4(b.rgb + n.emissive.rgb, 1.0);
        return o;
    }
    float3 N = normalize(in.normal);
    float3 L = -normalize(u.sunDir.xyz);
    float hemi = 0.5 + 0.5 * N.z;
    float3 amb = mix(u.ground.rgb, u.zenith.rgb, hemi) * u.zenith.w;
    float3 c = b.rgb * (u.sunColor.rgb * abs(dot(N, L)) * (dot(N, L) > 0.0 ? 1.0 : 0.15) / PI + amb) + n.emissive.rgb;
    c = c * u.sunColor.w;
    o.color = float4(c / (1.0 + luminance(c) * 0.25), 1.0);
    return o;
}

kernel void batchCopy(texture2d_array<float> color [[texture(0)]], texture2d_array<float> depth [[texture(1)]],
                      texture2d_array<uint> ids [[texture(2)]], device uint *rgbOut [[buffer(0)]],
                      device float *depthOut [[buffer(1)]], device uint *idOut [[buffer(2)]],
                      constant BatchU &u [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
    uint W = uint(u.clip.z), H = uint(u.clip.w);
    if (g.x >= W || g.y >= H || g.z + u.info.x >= u.info.y) return;
    uint idx = (g.z + u.info.x) * W * H + g.y * W + g.x;
    if (u.info.w & 1u) {
        float4 c = color.read(g.xy, g.z);
        uint r = uint(saturate(c.r) * 255.0 + 0.5), gg = uint(saturate(c.g) * 255.0 + 0.5), b = uint(saturate(c.b) * 255.0 + 0.5);
        rgbOut[idx] = r | (gg << 8) | (b << 16) | (255u << 24);
    }
    if (u.info.w & 2u) depthOut[idx] = depth.read(g.xy, g.z).r;
    if (u.info.w & 4u) idOut[idx] = ids.read(g.xy, g.z).r;
}
