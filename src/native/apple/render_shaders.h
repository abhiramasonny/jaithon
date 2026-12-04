// The Metal shaders behind std.render, kept as MSL text that render.m compiles once per process.
#ifndef JAI_RENDER_SHADERS_H
#define JAI_RENDER_SHADERS_H

#define JAI_RENDER_MSL(...) #__VA_ARGS__

static const char kRenderMsl[] =
    "#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal;\nusing namespace raytracing;\n"
    JAI_RENDER_MSL(
struct Vtx { packed_float3 p; packed_float3 n; packed_float2 uv; };

struct FrameU {
    float4x4 viewProj;
    float4x4 view;
    float4x4 invView;
    float4x4 cascade[4];
    float4 camPos;
    float4 sunDir;
    float4 sunColor;
    float4 zenith;
    float4 horizon;
    float4 ground;
    float4 splits;
    float4 texel;
    float4 shadow;
    float4 misc;
    float4 intr;
    float4 viewport;
};

struct NodeU {
    float4x4 model;
    float4x4 normalM;
    float4 base;
    float4 emissive;
    float4 params;
    uint4 ids;
    uint4 counts;
    float4 extra;
};

struct Light { float4 pos; float4 dir; float4 color; float4 cone; };

struct VOut {
    float4 pos [[position]];
    float3 world;
    float3 normal;
    float2 uv;
    float4 color;
    float viewZ;
    uint inst [[flat]];
};

struct POut {
    float4 pos [[position]];
    float4 color;
    float size [[point_size]];
};

static float3x3 upper3(float4x4 m) { return float3x3(m[0].xyz, m[1].xyz, m[2].xyz); }

static float3 windOffset(float3 w, float v, float2 wind, float gust, float t, float weight) {
    float s = length(wind);
    if (s <= 0.0 || weight <= 0.0) return float3(0.0);
    float ph = t * (1.3 + 0.4 * s) + dot(w.xy, float2(0.31, 0.23));
    float sway = 0.55 + 0.45 * sin(ph) + 0.18 * sin(ph * 2.7 + w.x * 1.7) * (1.0 + gust);
    float2 o = wind * (0.035 * sway * v * v * weight);
    return float3(o, -0.5 * dot(o, o) / max(0.05, v));
}

static float4x4 instMatrix(device const float *inst, uint iid, uint fmt) {
    if (fmt == 1) {
        device const float *m = inst + iid * 16;
        return transpose(float4x4(float4(m[0], m[1], m[2], m[3]), float4(m[4], m[5], m[6], m[7]),
                                  float4(m[8], m[9], m[10], m[11]), float4(m[12], m[13], m[14], m[15])));
    }
    device const float *t = inst + iid * 8;
    float x = t[0], y = t[1], z = t[2], w = t[3];
    float3 c0 = float3(1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w));
    float3 c1 = float3(2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w));
    float3 c2 = float3(2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y));
    return float4x4(float4(c0, 0), float4(c1, 0), float4(c2, 0), float4(t[4], t[5], t[6], 1));
}

vertex VOut vsMain(uint vid [[vertex_id]], uint iid [[instance_id]],
                   device const Vtx *v [[buffer(0)]], constant FrameU &f [[buffer(1)]],
                   constant NodeU &n [[buffer(2)]], device const float *inst [[buffer(3)]],
                   device const float *icol [[buffer(4)]]) {
    float4x4 m = n.model;
    float3x3 nm = upper3(n.normalM);
    uint fmt = n.counts.w;
    if (fmt != 0) {
        float4x4 im = instMatrix(inst, iid, fmt);
        m = m * im;
        nm = nm * upper3(im);
    }
    Vtx x = v[vid];
    float4 w = m * float4(float3(x.p), 1.0);
    w.xyz += windOffset(w.xyz, x.uv[1], float2(f.horizon.w, f.ground.w), 0.0, f.viewport.w, n.params.z);
    VOut o;
    o.pos = f.viewProj * w;
    o.world = w.xyz;
    o.normal = nm * float3(x.n);
    o.uv = float2(x.uv);
    o.color = n.base;
    if (n.counts.z != 0) o.color *= float4(icol[iid * 4], icol[iid * 4 + 1], icol[iid * 4 + 2], icol[iid * 4 + 3]);
    o.viewZ = (f.view * w).z;
    o.inst = n.ids.z != 0 ? n.ids.x + iid : n.ids.x;
    return o;
}

vertex float4 vsShadow(uint vid [[vertex_id]], uint iid [[instance_id]],
                       device const Vtx *v [[buffer(0)]], constant FrameU &f [[buffer(1)]],
                       constant NodeU &n [[buffer(2)]], device const float *inst [[buffer(3)]]) {
    float4x4 m = n.model;
    if (n.counts.w != 0) m = m * instMatrix(inst, iid, n.counts.w);
    float4 w = m * float4(float3(v[vid].p), 1.0);
    w.xyz += windOffset(w.xyz, v[vid].uv[1], float2(f.horizon.w, f.ground.w), 0.0, f.viewport.w, n.params.z);
    return f.viewProj * w;
}

struct SOut { float4 pos [[position]]; float2 uv; float a; };

vertex SOut vsShadowMask(uint vid [[vertex_id]], uint iid [[instance_id]],
                         device const Vtx *v [[buffer(0)]], constant FrameU &f [[buffer(1)]],
                         constant NodeU &n [[buffer(2)]], device const float *inst [[buffer(3)]]) {
    float4x4 m = n.model;
    if (n.counts.w != 0) m = m * instMatrix(inst, iid, n.counts.w);
    float4 w = m * float4(float3(v[vid].p), 1.0);
    w.xyz += windOffset(w.xyz, v[vid].uv[1], float2(f.horizon.w, f.ground.w), 0.0, f.viewport.w, n.params.z);
    SOut o;
    o.pos = f.viewProj * w;
    o.uv = float2(v[vid].uv) * n.extra.zw;
    o.a = n.base.a;
    return o;
}

fragment void fsShadowMask(SOut in [[stage_in]], constant NodeU &n [[buffer(2)]], texture2d<float> baseTex [[texture(0)]],
                           sampler lin [[sampler(0)]]) {
    float a = in.a * (n.params.y > 0.0 ? baseTex.sample(lin, in.uv).a : 1.0);
    if (a < n.extra.x) discard_fragment();
}

vertex POut vsPoints(uint vid [[vertex_id]], device const float *pts [[buffer(0)]],
                     constant FrameU &f [[buffer(1)]], constant NodeU &n [[buffer(2)]],
                     device const float *cols [[buffer(4)]]) {
    uint s = n.counts.x;
    float3 p = float3(pts[vid * s], pts[vid * s + 1], pts[vid * s + 2]);
    POut o;
    o.size = n.params.w;
    o.color = n.base;
    if (n.counts.z != 0) {
        uint c = n.counts.y;
        o.color = float4(cols[vid * c], cols[vid * c + 1], cols[vid * c + 2], c > 3 ? cols[vid * c + 3] : 1.0);
    }
    if (!all(isfinite(p))) {
        o.pos = float4(0.0, 0.0, -2.0, 1.0);
        return o;
    }
    o.pos = f.viewProj * (n.model * float4(p, 1.0));
    return o;
}

fragment float4 fsPoints(POut in [[stage_in]]) { return in.color; }

static float3 skyColor(float3 d, constant FrameU &f, bool sun) {
    float t = d.z;
    float3 c = t >= 0.0 ? mix(f.horizon.rgb, f.zenith.rgb, pow(saturate(t), 0.45))
                        : mix(f.horizon.rgb, f.ground.rgb, pow(saturate(-t), 0.35));
    if (sun && f.sunDir.w > 0.0) {
        float sd = dot(d, -f.sunDir.xyz);
        c += f.sunColor.rgb * (smoothstep(0.99985, 0.99995, sd) * 40.0 + pow(saturate(sd), 256.0) * 0.4);
    }
    return c;
}

static float3 skyIrradiance(float3 n, constant FrameU &f) {
    float3 upper = mix(f.horizon.rgb, f.zenith.rgb, 0.6);
    float3 lower = mix(f.horizon.rgb, f.ground.rgb, 0.6);
    return mix(lower, upper, saturate(0.5 + 0.5 * n.z));
}

static float2 envBrdf(float rough, float nov) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
    return float2(-1.04, 1.04) * a004 + r.zw;
}

static float3 brdf(float3 N, float3 V, float3 L, float3 F0, float3 diff, float rough) {
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) return float3(0.0);
    float3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));
    float a = rough * rough;
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    float D = a2 / (M_PI_F * d * d);
    float vis = 0.5 / (NoL * sqrt(NoV * NoV * (1.0 - a2) + a2) + NoV * sqrt(NoL * NoL * (1.0 - a2) + a2));
    float3 F = F0 + (1.0 - F0) * pow(1.0 - VoH, 5.0);
    return ((1.0 - F) * diff / M_PI_F + D * vis * F) * NoL;
}

static float shadowAt(float3 world, float3 N, float viewZ, constant FrameU &f,
                      depth2d_array<float> sm) {
    constexpr sampler cmp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less_equal);
    int count = int(f.shadow.x);
    if (f.shadow.w <= 0.0 || count <= 0) return 1.0;
    int c = 0;
    while (c < count - 1 && viewZ > f.splits[c]) c++;
    if (viewZ > f.splits[count - 1]) return 1.0;
    float3 p = world + N * f.texel[c] * 1.5;
    float4 lp = f.cascade[c] * float4(p, 1.0);
    float3 q = lp.xyz / lp.w;
    float2 uv = q.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || q.z > 1.0) return 1.0;
    float ts = f.shadow.z;
    float sum = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            sum += sm.sample_compare(cmp, uv + float2(x, y) * ts, uint(c), q.z - f.shadow.y);
        }
    }
    return sum / 9.0;
}

fragment float4 fsPbr(VOut in [[stage_in]],
                      constant FrameU &f [[buffer(1)]], constant NodeU &n [[buffer(2)]],
                      constant Light *lights [[buffer(3)]],
                      texture2d<float> baseTex [[texture(0)]], depth2d_array<float> sm [[texture(1)]],
                      sampler lin [[sampler(0)]]) {
    float4 base = in.color;
    if (n.params.y > 0.0) base *= baseTex.sample(lin, in.uv);
    if (n.extra.y > 1.5 && n.extra.y < 2.5) {
        if (base.a < n.extra.x) discard_fragment();
        base.a = 1.0;
    }
    if (n.ids.w != 0) return float4(base.rgb + n.emissive.rgb, base.a);
    float3 N = normalize(in.normal);
    float3 V = f.viewport.z > 0.0 ? -normalize(f.invView[2].xyz) : normalize(f.camPos.xyz - in.world);
    if (dot(N, V) < 0.0) N = -N;
    float rough = clamp(n.params.x, 0.04, 1.0);
    float metal = saturate(n.emissive.w);
    float3 F0 = mix(float3(0.04), base.rgb, metal);
    float3 diff = base.rgb * (1.0 - metal);
    float3 lo = float3(0.0);
    if (f.sunDir.w > 0.0) {
        float3 L = -f.sunDir.xyz;
        float s = shadowAt(in.world, N, in.viewZ, f, sm);
        lo += brdf(N, V, L, F0, diff, rough) * f.sunColor.rgb * s;
    }
    int count = int(f.misc.y);
    for (int i = 0; i < count; i++) {
        Light l = lights[i];
        float3 d = l.pos.xyz - in.world;
        float dist2 = max(dot(d, d), 1e-6);
        float dist = sqrt(dist2);
        float3 L = d / dist;
        float att = 1.0 / dist2;
        if (l.dir.w > 0.0) {
            float r = saturate(1.0 - pow(dist / l.dir.w, 4.0));
            att *= r * r;
        }
        if (l.pos.w > 0.5) att *= smoothstep(l.cone.y, l.cone.x, dot(-L, l.dir.xyz));
        lo += brdf(N, V, L, F0, diff, rough) * l.color.rgb * att;
    }
    float NoV = saturate(dot(N, V));
    float3 R = reflect(-V, N);
    float3 spec = mix(skyColor(R, f, false), skyIrradiance(R, f), rough * rough);
    float2 ab = envBrdf(rough, NoV);
    float3 amb = (diff * skyIrradiance(N, f) + spec * (F0 * ab.x + ab.y)) * f.zenith.w;
    return float4(lo + amb + n.emissive.rgb, base.a);
}

struct FsOut { float4 pos [[position]]; };

vertex FsOut vsFull(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    FsOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fragment float4 fsSky(FsOut in [[stage_in]], constant FrameU &f [[buffer(1)]]) {
    float3 d;
    if (f.viewport.z > 0.0) {
        d = normalize(f.invView[2].xyz);
    } else {
        float3 o = float3((in.pos.x - 0.5 - f.intr.z) / f.intr.x, (in.pos.y - 0.5 - f.intr.w) / f.intr.y, 1.0);
        d = normalize((f.invView * float4(o, 0.0)).xyz);
    }
    return float4(skyColor(d, f, true), 1.0);
}

static float3 aces(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

fragment float4 fsTonemap(FsOut in [[stage_in]], texture2d<float> hdr [[texture(0)]],
                          constant float4 &p [[buffer(0)]]) {
    uint2 at = uint2(in.pos.xy);
    float3 c = hdr.read(at).rgb * p.x;
    return float4(aces(c), 1.0);
}

struct OvOut { float4 pos [[position]]; float2 uv; };

vertex OvOut vsOverlay(uint vid [[vertex_id]], constant float4 &r [[buffer(0)]]) {
    float2 c = float2(vid & 1, vid >> 1);
    OvOut o;
    o.pos = float4(r.x + c.x * r.z, r.y - c.y * r.w, 0.0, 1.0);
    o.uv = c;
    return o;
}

fragment float4 fsOverlay(OvOut in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::nearest);
    return t.sample(s, in.uv);
}

struct IdOut { float depth [[color(0)]]; uint inst [[color(1)]]; uint cls [[color(2)]]; };

fragment IdOut fsIds(VOut in [[stage_in]], constant NodeU &n [[buffer(2)]], texture2d<float> baseTex [[texture(0)]],
                     sampler lin [[sampler(0)]]) {
    if (n.extra.y > 1.5 && n.extra.y < 2.5) {
        float a = in.color.a * (n.params.y > 0.0 ? baseTex.sample(lin, in.uv).a : 1.0);
        if (a < n.extra.x) discard_fragment();
    }
    IdOut o;
    o.depth = in.viewZ;
    o.inst = in.inst;
    o.cls = n.ids.y;
    return o;
}

struct RemapU {
    float4 dst;
    float4 src;
    float4 k;
    float4 p;
    uint4 size;
    uint4 flags;
};

static float2 undistort(float2 xd, constant RemapU &u) {
    float2 x = xd;
    for (int i = 0; i < 12; i++) {
        float r2 = dot(x, x);
        float radial = 1.0 + r2 * (u.k.x + r2 * (u.k.y + r2 * u.k.z));
        float2 dt = float2(2.0 * u.p.x * x.x * x.y + u.p.y * (r2 + 2.0 * x.x * x.x),
                           u.p.x * (r2 + 2.0 * x.y * x.y) + 2.0 * u.p.y * x.x * x.y);
        x = (xd - dt) / radial;
    }
    return x;
}

static float srgbEncode(float c) {
    return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

kernel void remap(constant RemapU &u [[buffer(0)]], texture2d<float> color [[texture(0)]],
                  texture2d<float> depth [[texture(1)]], texture2d<uint> inst [[texture(2)]],
                  texture2d<uint> cls [[texture(3)]], device uint *rgbOut [[buffer(1)]],
                  device float *depthOut [[buffer(2)]], device uint *instOut [[buffer(3)]],
                  device uint *clsOut [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= u.size.x || g.y >= u.size.y) return;
    float2 xd = (float2(g) - u.dst.zw) / u.dst.xy;
    float2 x = undistort(xd, u);
    float2 s = x * u.src.xy + u.src.zw;
    uint idx = g.y * u.size.x + g.x;
    int2 ni = int2(floor(s + 0.5));
    bool inside = ni.x >= 0 && ni.y >= 0 && ni.x < int(u.size.z) && ni.y < int(u.size.w);
    if (u.flags.x != 0) {
        float3 c = float3(0.0);
        if (inside) {
            constexpr sampler bil(filter::linear, address::clamp_to_edge, coord::pixel);
            c = color.sample(bil, s + 0.5).rgb;
        }
        uint r = uint(saturate(srgbEncode(c.r)) * 255.0 + 0.5);
        uint gg = uint(saturate(srgbEncode(c.g)) * 255.0 + 0.5);
        uint b = uint(saturate(srgbEncode(c.b)) * 255.0 + 0.5);
        rgbOut[idx] = r | (gg << 8) | (b << 16) | (255u << 24);
    }
    if (u.flags.y != 0) depthOut[idx] = inside ? depth.read(uint2(ni)).r : INFINITY;
    if (u.flags.z != 0) instOut[idx] = inside ? inst.read(uint2(ni)).r : 0u;
    if (u.flags.w != 0) clsOut[idx] = inside ? cls.read(uint2(ni)).r : 0u;
}

struct LidarU {
    float4x4 pose;
    float4 h;
    float4 v;
    float4 r;
    uint4 n;
};

static float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return (float(x >> 8) + 0.5) * (1.0 / 16777216.0);
}

kernel void lidarScan(instance_acceleration_structure as [[buffer(0)]], constant LidarU &u [[buffer(1)]],
                      device const float *elev [[buffer(2)]], device const float *retro [[buffer(3)]],
                      device float *ranges [[buffer(4)]], device float *intens [[buffer(5)]],
                      device float *points [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    uint samples = u.n.x, channels = u.n.y;
    if (g.x >= samples || g.y >= channels) return;
    float el = u.n.w != 0 ? elev[g.y] : u.v.x + u.v.y * float(g.y);
    float az = u.h.x + u.h.y * float(g.x);
    float ce = cos(el);
    float3 dl = float3(ce * cos(az), ce * sin(az), sin(el));
    float3 dir = normalize((u.pose * float4(dl, 0.0)).xyz);
    float3 org = u.pose[3].xyz;
    uint idx = g.y * samples + g.x;
    float range = INFINITY;
    float inten = 0.0;
    if (u.r.w > 0.0) {
        ray rr(org, dir, 0.0, u.r.y);
        intersector<triangle_data, instancing> isx;
        isx.assume_geometry_type(geometry_type::triangle);
        auto hit = isx.intersect(rr, as, 0xFF);
        if (hit.type == intersection_type::triangle) {
            range = hit.distance;
            inten = retro[hit.instance_id];
            if (u.r.z > 0.0) {
                uint key = (idx * 2654435761u) ^ (u.n.z * 2246822519u);
                float a = hash01(key);
                float b = hash01(key ^ 0x9e3779b9u);
                range += sqrt(-2.0 * log(a)) * cos(2.0 * M_PI_F * b) * u.r.z;
            }
            if (range < u.r.x) range = -INFINITY;
        }
    }
    ranges[idx] = range;
    intens[idx] = inten;
    if (u.v.w > 0.0) {
        bool ok = isfinite(range);
        float3 p = ok ? dl * range : float3(NAN);
        points[idx * 4] = p.x;
        points[idx * 4 + 1] = p.y;
        points[idx * 4 + 2] = p.z;
        points[idx * 4 + 3] = inten;
    }
}
);

#endif
