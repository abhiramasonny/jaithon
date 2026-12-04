// Shared types and helpers of std.render's photoreal shaders: uniforms, sampling, BRDFs and environment models.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Vtx { packed_float3 p; packed_float3 n; packed_float2 uv; };

struct EnvP {
    float4 sunDir;
    float4 sunColor;
    float4 zenith;
    float4 horizon;
    float4 ground;
    float4 p;
    float4 groundAlbedo;
    float4 sky;
    float4 wind;
};

struct FrameH {
    float4x4 viewProj;
    float4x4 viewProjNJ;
    float4x4 prevViewProj;
    float4x4 view;
    float4x4 invView;
    float4x4 invViewProj;
    float4x4 cascade[4];
    float4 camPos;
    float4 splits;
    float4 texel;
    float4 cdepth;
    float4 shadow;
    float4 misc;
    float4 intr;
    float4 viewport;
    float4 jitter;
    float4 fx;
    float4 fx2;
    EnvP env;
};

struct NodeH {
    float4x4 model;
    float4x4 prevModel;
    float4x4 normalM;
    float4 base;
    float4 emissive;
    float4 p0;
    float4 p1;
    float4 p2;
    float4 uv;
    float4 p3;
    float4 p4;
    uint4 ids;
    uint4 counts;
    uint4 tex;
};

struct Light { float4 pos; float4 dir; float4 color; float4 cone; };

struct RtInst {
    device const Vtx *vtx;
    device const uint *idx;
    device const float4 *tan;
    uint mat;
    uint flags;
    float4 tint;
    float4 n0;
    float4 n1;
    float4 n2;
};

struct RtMat {
    float4 base;
    float4 emissive;
    float4 p0;
    float4 p1;
    float4 p2;
    float4 uv;
    float4 p3;
    float4 p4;
    int4 tex;
    int4 tex2;
};

struct TexRef { texture2d<float> t; };

constant float PI = 3.14159265358979;

struct FsOut { float4 pos [[position]]; };

vertex FsOut vsFullH(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    FsOut o;
    o.pos = float4(p * 2.0 - 1.0, 1.0, 1.0);
    return o;
}

static float4x4 instMatrixH(device const float *inst, uint iid, uint fmt) {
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

static float3x3 upper3H(float4x4 m) { return float3x3(m[0].xyz, m[1].xyz, m[2].xyz); }

static float3 windOffsetH(float3 w, float v, float4 wind, float weight) {
    float s = length(wind.xy);
    if (s <= 0.0 || weight <= 0.0) return float3(0.0);
    float ph = wind.w * (1.3 + 0.4 * s) + dot(w.xy, float2(0.31, 0.23));
    float sway = 0.55 + 0.45 * sin(ph) + 0.18 * sin(ph * 2.7 + w.x * 1.7) * (1.0 + wind.z);
    float2 o = wind.xy * (0.035 * sway * v * v * weight);
    return float3(o, -0.5 * dot(o, o) / max(0.05, v));
}

static float fogAmount(float3 cam, float3 p, float density, float height) {
    if (density <= 0.0) return 0.0;
    float d = length(p - cam);
    float hc = max(cam.z, 0.0), hp = max(p.z, 0.0);
    float dh = hp - hc;
    float avg = abs(dh) > 1e-3 ? (exp(-hc / height) - exp(-hp / height)) * height / dh : exp(-hc / height);
    return 1.0 - exp(-density * d * avg);
}

static uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct Rng {
    uint s;
    float next() {
        s = s * 747796405u + 2891336453u;
        uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        w = (w >> 22u) ^ w;
        return float(w >> 8) * (1.0 / 16777216.0);
    }
    float2 next2() { return float2(next(), next()); }
};

static Rng rngAt(uint2 px, uint frame, uint salt) {
    Rng r;
    r.s = pcgHash(px.x + pcgHash(px.y + pcgHash(frame * 9781u + salt)));
    return r;
}

static float luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

static void basisOf(float3 n, thread float3 &t, thread float3 &b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

static float3 cosineSample(float2 u, float3 n) {
    float r = sqrt(u.x), phi = 2.0 * PI * u.y;
    float3 t, b;
    basisOf(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u.x)));
}

static float3 sampleVndf(float3 wi, float a, float2 u) {
    float3 v = normalize(float3(wi.xy * a, wi.z));
    float phi = 2.0 * PI * u.x;
    float z = fma(1.0 - u.y, 1.0 + v.z, -v.z);
    float st = sqrt(saturate(1.0 - z * z));
    float3 c = float3(st * cos(phi), st * sin(phi), z);
    float3 h = c + v;
    return normalize(float3(h.xy * a, max(h.z, 1e-6)));
}

static float ggxD(float noh, float a) {
    float a2 = a * a;
    float d = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

static float smithG1(float nov, float a) {
    float a2 = a * a;
    return 2.0 * nov / (nov + sqrt(a2 + (1.0 - a2) * nov * nov));
}

static float visSmith(float nol, float nov, float a) {
    float a2 = a * a;
    return 0.5 / max(nol * sqrt(nov * nov * (1.0 - a2) + a2) + nov * sqrt(nol * nol * (1.0 - a2) + a2), 1e-7);
}

static float3 fresnel(float3 f0, float c) { return f0 + (1.0 - f0) * pow(1.0 - saturate(c), 5.0); }

static float dielectricF(float cosi, float eta) {
    float s2 = (1.0 - cosi * cosi) / (eta * eta);
    if (s2 >= 1.0) return 1.0;
    float cost = sqrt(1.0 - s2);
    float rs = (cosi - eta * cost) / (cosi + eta * cost);
    float rp = (eta * cosi - cost) / (eta * cosi + cost);
    return 0.5 * (rs * rs + rp * rp);
}

static float2 dirToEquirect(float3 d, float rotation) {
    float phi = atan2(d.y, d.x) - rotation;
    float u = 0.5 - phi / (2.0 * PI);
    float v = acos(clamp(d.z, -1.0, 1.0)) / PI;
    return float2(u - floor(u), v);
}

static float3 equirectToDir(float2 uv, float rotation) {
    float phi = (0.5 - uv.x) * 2.0 * PI + rotation;
    float th = uv.y * PI;
    return float3(sin(th) * cos(phi), sin(th) * sin(phi), cos(th));
}

constant float ATM_RE = 6360e3;
constant float ATM_RA = 6460e3;

static float2 raySphere(float3 o, float3 d, float r) {
    float b = dot(o, d);
    float c = dot(o, o) - r * r;
    float h = b * b - c;
    if (h < 0.0) return float2(-1.0);
    h = sqrt(h);
    return float2(-b - h, -b + h);
}

static float3 atmExtinction(float h, float turb) {
    float r = exp(-h / 8000.0), m = exp(-h / 1200.0);
    float oz = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    return float3(5.802e-6, 13.558e-6, 33.1e-6) * r + 4.44e-6 * turb * m + float3(0.650e-6, 1.881e-6, 0.085e-6) * oz;
}

static float3 atmTransmittance(float3 p, float3 d, float turb) {
    float2 t = raySphere(p, d, ATM_RA);
    float2 g = raySphere(p, d, ATM_RE);
    if (g.x > 0.0) return float3(0.0);
    float len = max(t.y, 0.0);
    float3 od = 0.0;
    const int N = 8;
    for (int i = 0; i < N; i++) {
        float3 q = p + d * (len * (float(i) + 0.5) / N);
        od += atmExtinction(length(q) - ATM_RE, turb);
    }
    return exp(-od * len / N);
}

static float3 physicalSky(float3 d, constant EnvP &e) {
    float turb = max(e.p.w, 0.2);
    float3 toSun = -normalize(e.sunDir.xyz);
    float3 sunE = e.sunColor.rgb;
    float3 o = float3(0.0, 0.0, ATM_RE + 150.0);
    float3 dir = d;
    bool below = dir.z < 0.0;
    if (below) dir = normalize(float3(d.xy, 0.0) + float3(0.0, 0.0, 1e-3));
    float2 ta = raySphere(o, dir, ATM_RA);
    float len = ta.y;
    const int N = 24;
    float mu = dot(dir, toSun);
    float pr = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    float g = 0.76;
    float pm = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
    float3 sum = 0.0, ms = 0.0, od = 0.0;
    float prevT = 0.0;
    for (int i = 0; i < N; i++) {
        float t0 = len * pow(float(i) / N, 2.0), t1 = len * pow(float(i + 1) / N, 2.0);
        float dt = t1 - t0;
        float3 q = o + dir * (0.5 * (t0 + t1));
        float h = length(q) - ATM_RE;
        float rd = exp(-h / 8000.0), md = exp(-h / 1200.0);
        float3 bR = float3(5.802e-6, 13.558e-6, 33.1e-6) * rd;
        float bM = 3.996e-6 * turb * md;
        od += atmExtinction(h, turb) * dt;
        float3 tv = exp(-od);
        float3 ts = atmTransmittance(q, toSun, turb);
        sum += tv * ts * (bR * pr + bM * pm) * dt;
        ms += tv * (bR + bM) * dt;
        prevT = t1;
    }
    float sunUp = smoothstep(-0.12, 0.25, toSun.z);
    float3 L = sunE * sum * 1.6 + ms * sunE * (0.08 * sunUp) * float3(0.85, 0.95, 1.1);
    if (below) {
        float3 ga = e.groundAlbedo.rgb;
        float3 tsun = atmTransmittance(o, toSun, turb);
        float3 gl = ga / PI * (sunE * tsun * max(toSun.z, 0.0) + sunE * 0.12 * sunUp);
        float k = saturate(-d.z * 12.0);
        L = mix(L, gl * exp(-od * 0.02) + L * 0.3, k);
    }
    return L;
}

static float boxMask(float3 d, float3 c, float3 u, float3 v, float2 ext, float soft) {
    float k = dot(d, c);
    if (k <= 0.0) return 0.0;
    float3 p = d / k - c;
    float2 q = abs(float2(dot(p, u), dot(p, v))) - ext;
    float r = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    return 1.0 - smoothstep(-soft, soft, r);
}

static float3 softbox(float3 d, float az, float el, float2 ext, float rad, float soft) {
    float3 c = float3(cos(el) * cos(az), cos(el) * sin(az), sin(el));
    float3 u = normalize(cross(float3(0, 0, 1), c));
    if (length(cross(float3(0, 0, 1), c)) < 1e-3) u = float3(1, 0, 0);
    float3 v = cross(c, u);
    return float3(rad * boxMask(d, c, u, v, ext, soft));
}

static float3 studioEnv(float3 d) {
    float t = saturate(d.z * 0.5 + 0.5);
    float3 c = mix(float3(0.018), float3(0.055), t);
    if (d.z < 0.0) c = float3(0.035) * (1.0 - 0.5 * saturate(-d.z * 2.0));
    c += softbox(d, 0.75, 0.62, float2(0.55, 0.38), 9.0, 0.06) * float3(1.0, 0.98, 0.95);
    c += softbox(d, -1.1, 0.30, float2(0.65, 0.45), 2.6, 0.12) * float3(0.95, 0.97, 1.0);
    c += softbox(d, 3.0, 0.85, float2(0.40, 0.22), 6.0, 0.04);
    c += softbox(d, 0.0, 1.48, float2(0.9, 0.9), 1.6, 0.2);
    c += softbox(d, 1.9, 0.12, float2(1.2, 0.10), 1.2, 0.05);
    return c;
}

static float3 warehouseEnv(float3 d) {
    float3 c;
    if (d.z > 0.12) {
        float2 p = d.xy / d.z * 7.0;
        c = float3(0.045, 0.043, 0.04);
        float sx = abs(fract(p.x / 4.0) - 0.5) * 4.0;
        float sy = fract(p.y / 5.0);
        float strip = (1.0 - smoothstep(0.15, 0.25, sx)) * smoothstep(0.05, 0.1, sy) * (1.0 - smoothstep(0.65, 0.7, sy));
        c += strip * float3(14.0, 13.6, 12.5) * smoothstep(0.12, 0.3, d.z);
        float beam = 1.0 - smoothstep(0.02, 0.05, abs(fract(p.y / 2.5) - 0.5) * 2.5);
        c *= 1.0 - 0.5 * beam;
    } else if (d.z > -0.02) {
        float az = atan2(d.y, d.x);
        c = float3(0.11, 0.10, 0.09);
        float win = smoothstep(0.05, 0.06, d.z) * (1.0 - smoothstep(0.105, 0.115, d.z));
        float frame = smoothstep(0.03, 0.06, abs(fract(az * 6.0 / PI) - 0.5));
        c = mix(c, float3(1.6, 1.8, 2.2), win * frame);
    } else {
        c = float3(0.09, 0.088, 0.085) * (0.8 + 0.2 * saturate(-d.z));
    }
    return c;
}

static float3 gradientSky(float3 d, constant EnvP &e) {
    float t = d.z;
    return t >= 0.0 ? mix(e.horizon.rgb, e.zenith.rgb, pow(saturate(t), 0.45))
                    : mix(e.horizon.rgb, e.ground.rgb, pow(saturate(-t), 0.35));
}

static float3 proceduralEnv(float3 d, constant EnvP &e) {
    int model = int(e.p.x);
    float3 c;
    if (model == 1) c = physicalSky(d, e);
    else if (model == 3) c = studioEnv(d);
    else if (model == 4) c = warehouseEnv(d);
    else c = gradientSky(d, e) * (model == 0 ? e.ground.w : 1.0);
    return c;
}

static float3 sunDisc(float3 d, constant EnvP &e) {
    if (e.sunDir.w <= 0.0) return 0.0;
    float r = max(e.sunColor.w, 1e-4);
    float c = dot(d, -normalize(e.sunDir.xyz));
    float cr = cos(r);
    if (c < cr) return 0.0;
    float x = saturate(acos(min(c, 1.0)) / r);
    float limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - x * x, 0.0)));
    float solid = 2.0 * PI * (1.0 - cr);
    return e.sunColor.rgb / solid * limb * 1.25;
}

static float3 sunConeSample(float3 axis, float r, float2 u) {
    float cmax = cos(r);
    float c = 1.0 - u.x * (1.0 - cmax);
    float s = sqrt(max(0.0, 1.0 - c * c));
    float phi = 2.0 * PI * u.y;
    float3 t, b;
    basisOf(axis, t, b);
    return normalize(t * (s * cos(phi)) + b * (s * sin(phi)) + axis * c);
}

static float3 cubeDir(uint face, float2 uv) {
    float2 p = uv * 2.0 - 1.0;
    float3 d;
    switch (face) {
        case 0: d = float3(1.0, -p.y, -p.x); break;
        case 1: d = float3(-1.0, -p.y, p.x); break;
        case 2: d = float3(p.x, 1.0, p.y); break;
        case 3: d = float3(p.x, -1.0, -p.y); break;
        case 4: d = float3(p.x, -p.y, 1.0); break;
        default: d = float3(-p.x, -p.y, -1.0); break;
    }
    return normalize(d);
}

struct TraceHit {
    bool hit;
    uint instance_id;
    uint primitive_id;
    float2 triangle_barycentric_coord;
    float distance;
};

static bool alphaPass(device const RtInst *insts, device const RtMat *mats, device const TexRef *texs, uint inst,
                      uint prim, float2 bc) {
    RtInst ri = insts[inst];
    RtMat m = mats[ri.mat];
    bool blend = m.p1.y > 2.5 && m.p1.y < 3.5;
    if (m.p1.y < 1.5 || (m.p1.y > 2.5 && !blend)) return true;
    float a = m.base.a * ri.tint.a;
    if (m.tex.x >= 0) {
        uint i0 = ri.idx[prim * 3], i1 = ri.idx[prim * 3 + 1], i2 = ri.idx[prim * 3 + 2];
        float2 uv = float2(ri.vtx[i0].uv) * (1.0 - bc.x - bc.y) + float2(ri.vtx[i1].uv) * bc.x + float2(ri.vtx[i2].uv) * bc.y;
        constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
        a *= texs[m.tex.x].t.sample(s, uv * m.uv.xy + m.uv.zw, level(0.0)).a;
    }
    if (blend) return a > float(pcgHash(prim * 9781u + uint(bc.x * 65535.0) * 31u + uint(bc.y * 65535.0)) & 0xFFFFu) / 65535.0;
    return a >= m.p1.x;
}

static TraceHit traceScene(instance_acceleration_structure as, device const RtInst *insts, device const RtMat *mats,
                           device const TexRef *texs, float3 o, float3 d, float tmax, uint mask, bool anyHit) {
    ray r(o, d, 0.0, tmax);
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.accept_any_intersection(anyHit);
    intersection_query<triangle_data, instancing> q;
    q.reset(r, as, mask, p);
    while (q.next()) {
        if (q.get_candidate_intersection_type() == intersection_type::triangle &&
            alphaPass(insts, mats, texs, q.get_candidate_instance_id(), q.get_candidate_primitive_id(),
                      q.get_candidate_triangle_barycentric_coord()))
            q.commit_triangle_intersection();
    }
    TraceHit h;
    h.hit = q.get_committed_intersection_type() == intersection_type::triangle;
    h.instance_id = h.hit ? q.get_committed_instance_id() : 0;
    h.primitive_id = h.hit ? q.get_committed_primitive_id() : 0;
    h.triangle_barycentric_coord = h.hit ? q.get_committed_triangle_barycentric_coord() : float2(0.0);
    h.distance = h.hit ? q.get_committed_distance() : tmax;
    return h;
}

static uint mixHash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static float groundHash(int x, int y, uint seed) {
    uint h = mixHash(uint(x) * 1973u ^ mixHash(uint(y) * 9277u ^ mixHash(seed * 26699u + 17u)));
    return float(h >> 8) / 16777216.0;
}

static float groundNoise(float2 p, uint seed) {
    float2 i = floor(p), f = p - i;
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    int2 c = int2(i);
    float a = groundHash(c.x, c.y, seed), b = groundHash(c.x + 1, c.y, seed);
    float cc = groundHash(c.x, c.y + 1, seed), d = groundHash(c.x + 1, c.y + 1, seed);
    return mix(mix(a, b, u.x), mix(cc, d, u.x), u.y);
}

static float3 canopyColor(float2 xy, float seedf, float dryness) {
    uint seed = uint(seedf);
    float hue = saturate(groundNoise(xy / 5.5, seed + 9u) * 1.2 - 0.2 + dryness);
    float t = smoothstep(0.2, 1.0, hue) * 0.85;
    float3 green = mix(float3(0.04, 0.085, 0.022), float3(0.075, 0.12, 0.032), groundNoise(xy / 1.3, seed + 31u));
    float3 c = mix(green, float3(0.27, 0.22, 0.11), t);
    return c * (0.8 + 0.25 * groundNoise(xy / 0.45, seed + 41u));
}

static float3 aces3(float3 x) { return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)); }

static float3 agxContrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

static float3 agx(float3 c, int look) {
    const float3x3 inset = float3x3(float3(0.856627153315983, 0.137318972929847, 0.11189821299995),
                                    float3(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
                                    float3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    const float3x3 outset = float3x3(float3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
                                     float3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
                                     float3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    const float minEv = -12.47393, maxEv = 4.026069;
    c = inset * max(c, 1e-10);
    c = clamp(log2(c), minEv, maxEv);
    c = (c - minEv) / (maxEv - minEv);
    c = agxContrast(c);
    if (look == 1) {
        c = pow(max(c, 0.0), float3(1.35));
        float l = luminance(c);
        c = l + 1.5 * (c - l);
    }
    c = outset * c;
    return pow(saturate(c), float3(2.2));
}
