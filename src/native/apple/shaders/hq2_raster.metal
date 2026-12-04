// Photoreal raster passes: depth/normal/velocity prepass, forward PBR with image-based light, PCSS sun shadows,
// ray-traced local-light shadows and reflections, the environment background and ray-traced ambient occlusion.

constant bool kMask [[function_constant(0)]];

struct HOut {
    float4 pos [[position, invariant]];
    float3 world;
    float3 normal;
    float4 tangent;
    float2 uv;
    float4 color;
    float4 curr;
    float4 prev;
    float viewZ;
};

vertex HOut vsHq(uint vid [[vertex_id]], uint iid [[instance_id]], device const Vtx *v [[buffer(0)]],
                 constant FrameH &f [[buffer(1)]], constant NodeH &n [[buffer(2)]],
                 device const float *inst [[buffer(3)]], device const float *icol [[buffer(4)]],
                 device const float4 *tan [[buffer(5)]]) {
    float4x4 m = n.model, pm = n.prevModel;
    float3x3 nm = upper3H(n.normalM);
    uint fmt = n.counts.w;
    if (fmt != 0) {
        float4x4 im = instMatrixH(inst, iid, fmt);
        m = m * im;
        pm = pm * im;
        nm = nm * upper3H(im);
    }
    Vtx x = v[vid];
    float4 w = m * float4(float3(x.p), 1.0);
    float4 pw = pm * float4(float3(x.p), 1.0);
    if (n.p3.z > 0.0) {
        w.xyz += windOffsetH(w.xyz, x.uv[1], f.env.wind, n.p3.z);
        float4 pwind = f.env.wind;
        pwind.w -= 1.0 / 60.0;
        pw.xyz += windOffsetH(pw.xyz, x.uv[1], pwind, n.p3.z);
    }
    HOut o;
    o.pos = f.viewProj * w;
    o.world = w.xyz;
    o.normal = nm * float3(x.n);
    float4 t = tan[vid];
    o.tangent = float4(upper3H(m) * t.xyz, t.w);
    o.uv = float2(x.uv) * n.uv.xy + n.uv.zw;
    o.color = n.base;
    if (n.counts.z != 0) o.color *= float4(icol[iid * 4], icol[iid * 4 + 1], icol[iid * 4 + 2], icol[iid * 4 + 3]);
    o.curr = f.viewProjNJ * w;
    o.prev = f.prevViewProj * pw;
    o.viewZ = (f.view * w).z;
    return o;
}

struct MatS {
    float3 base;
    float alpha;
    float3 N;
    float3 Ng;
    float rough;
    float metal;
    float occl;
    float3 emissive;
};

static float4 detailSample(texture2d<float> t, sampler s, float2 uv, float far, float k) {
    float4 a = t.sample(s, uv);
    if (k <= 0.0) return a;
    return mix(a, t.sample(s, uv * far), k);
}

static MatS evalMaterial(HOut in, bool front, constant NodeH &n, texture2d<float> t0, texture2d<float> t1,
                         texture2d<float> t2, texture2d<float> t3, texture2d<float> t4, sampler s,
                         float3 V, float dist) {
    MatS m;
    float4 b = in.color;
    uint tex = n.tex.x;
    float far = n.p3.x;
    float k = far > 0.0 ? smoothstep(6.0, 45.0, dist) * 0.7 : 0.0;
    if ((tex & 1u) != 0) {
        b *= detailSample(t0, s, in.uv, far, k);
        if (far > 0.0) {
            float macro = luminance(t0.sample(s, in.uv * far * 0.17).rgb);
            float avg = max(luminance(t0.sample(s, in.uv, level(16.0)).rgb), 1e-3);
            b.rgb *= clamp(pow(macro / avg, 0.8), 0.55, 1.5);
        }
    }
    m.base = b.rgb;
    m.alpha = b.a;
    float ck = n.p4.y > 0.0 ? smoothstep(n.p4.x, n.p4.y, dist) : 0.0;
    if (ck > 0.0) m.base = mix(m.base, canopyColor(in.world.xy, n.p4.z, n.p4.w), ck);
    float3 Ng = normalize(in.normal);
    if (!front) Ng = -Ng;
    if (n.p1.z < 0.5 && dot(Ng, V) < 0.0) Ng = -Ng;
    if (dot(Ng, V) < 0.0) Ng = -Ng;
    m.Ng = Ng;
    float3 N = Ng;
    if ((tex & 2u) != 0) {
        float3 tn = detailSample(t1, s, in.uv, far, k).xyz * 2.0 - 1.0;
        tn.xy *= n.p0.y;
        float3 T = in.tangent.xyz;
        T = normalize(T - Ng * dot(Ng, T) + 1e-7);
        float3 B = cross(Ng, T) * in.tangent.w;
        N = normalize(T * tn.x + B * tn.y + Ng * max(tn.z, 1e-3));
    }
    m.N = N;
    m.rough = n.p0.x;
    m.metal = n.emissive.w;
    if ((tex & 4u) != 0) {
        float4 mr = detailSample(t2, s, in.uv, far, k);
        m.rough *= mr.g;
        m.metal *= mr.b;
    }
    m.rough = clamp(mix(m.rough, 0.9, ck), 0.035, 1.0);
    m.N = normalize(mix(m.N, Ng, ck * 0.6));
    m.occl = 1.0;
    if ((tex & 8u) != 0) m.occl = mix(1.0, detailSample(t3, s, in.uv, far, k).r, n.p0.z);
    m.emissive = n.emissive.rgb;
    if ((tex & 16u) != 0) m.emissive *= t4.sample(s, in.uv).rgb;
    return m;
}

struct POutH { float4 nr [[color(0)]]; float2 vel [[color(1)]]; };

fragment POutH fsPre(HOut in [[stage_in]], bool front [[front_facing]], constant FrameH &f [[buffer(1)]],
                     constant NodeH &n [[buffer(2)]], texture2d<float> t0 [[texture(0)]],
                     texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]],
                     texture2d<float> t3 [[texture(3)]], texture2d<float> t4 [[texture(4)]],
                     sampler s [[sampler(0)]]) {
    float3 V = f.viewport.z > 0.0 ? -normalize(f.invView[2].xyz) : normalize(f.camPos.xyz - in.world);
    MatS m = evalMaterial(in, front, n, t0, t1, t2, t3, t4, s, V, length(f.camPos.xyz - in.world));
    if (kMask && n.p1.y > 1.5 && n.p1.y < 2.5 && m.alpha < n.p1.x) discard_fragment();
    if (kMask && n.p3.w > 0.0) {
        float fd = length(f.camPos.xyz - in.world);
        float fk = smoothstep(n.p3.w * 0.7, n.p3.w, fd);
        float hv = float(pcgHash(uint(in.pos.x) * 1973u + uint(in.pos.y) * 9277u + uint(f.viewport.w) * 26699u) & 0xFFFFu) / 65535.0;
        if (hv < fk) discard_fragment();
    }
    POutH o;
    o.nr = float4(m.N, n.ids.w != 0 ? 1.0 : m.rough);
    float2 c = in.curr.xy / in.curr.w, p = in.prev.xy / max(in.prev.w, 1e-6);
    o.vel = (c - p) * float2(0.5, -0.5);
    return o;
}

static float shadowPcss(float3 world, float3 Ng, float viewZ, constant FrameH &f, depth2d_array<float> sm,
                        float2 px, uint frame) {
    constexpr sampler cmp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less_equal);
    constexpr sampler pt(coord::normalized, filter::nearest, address::clamp_to_edge);
    int count = int(f.shadow.x);
    if (f.shadow.w <= 0.0 || count <= 0) return 1.0;
    int c = 0;
    while (c < count - 1 && viewZ > f.splits[c]) c++;
    if (viewZ > f.splits[count - 1]) return 1.0;
    float3 p = world + Ng * f.texel[c] * 2.0;
    float4 lp = f.cascade[c] * float4(p, 1.0);
    float3 q = lp.xyz / lp.w;
    float2 uv = q.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || q.z > 1.0) return 1.0;
    float worldW = f.texel[c] / f.shadow.z;
    float depthR = f.cdepth[c];
    float tanR = tan(max(f.env.sunColor.w, 0.002));
    float searchUV = clamp(tanR * 2.0 * 3.0 / worldW, 2.0 * f.shadow.z, 0.04);
    float zr = q.z - f.shadow.y;
    float ang = float(pcgHash(uint(px.x) * 73856093u ^ uint(px.y) * 19349663u ^ frame * 83492791u) & 1023u) / 1024.0 * 2.0 * PI;
    float bsum = 0.0, bn = 0.0;
    const int NB = 8;
    for (int i = 0; i < NB; i++) {
        float r = sqrt((float(i) + 0.5) / NB);
        float a = float(i) * 2.39996 + ang;
        float2 o = float2(cos(a), sin(a)) * r * searchUV;
        float z = sm.sample(pt, uv + o, uint(c));
        if (z < zr) {
            bsum += z;
            bn += 1.0;
        }
    }
    if (bn == 0.0) return 1.0;
    float zb = bsum / bn;
    float pen = (zr - zb) * depthR * tanR * 2.0 / worldW;
    float radius = clamp(pen, 1.5 * f.shadow.z, searchUV);
    float sum = 0.0;
    const int NP = 12;
    for (int i = 0; i < NP; i++) {
        float r = sqrt((float(i) + 0.5) / NP);
        float a = float(i) * 2.39996 + ang;
        float2 o = float2(cos(a), sin(a)) * r * radius;
        sum += sm.sample_compare(cmp, uv + o, uint(c), zr);
    }
    return sum / NP;
}

static float localShadow(float3 p, float4x4 m, depth2d_array<float> map, int slice, float radius, float dist) {
    constexpr sampler pt(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 c = m * float4(p, 1.0);
    if (c.w <= 0.0) return 1.0;
    float3 q = c.xyz / c.w;
    float2 uv = q.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || q.z > 1.0) return 1.0;
    float3 r2 = float3(m[0][2], m[1][2], m[2][2]), r3 = float3(m[0][3], m[1][3], m[2][3]);
    float A = dot(r2, r3) / max(dot(r3, r3), 1e-12);
    float B = m[3][2] - A * m[3][3];
    float zr = c.w * 0.995 - 0.008;
    float cot = length(float3(m[0][0], m[1][0], m[2][0]));
    float uvPerM = cot / (2.0 * max(c.w, 1e-3));
    float search = clamp(radius * uvPerM, 1.0 / 1024.0, 24.0 / 1024.0);
    float zb = 0.0, nb = 0.0;
    for (int i = 0; i < 8; i++) {
        float a = float(i) * 2.39996 + 0.7;
        float2 o = float2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / 8.0) * search;
        float zs = B / min(map.sample(pt, uv + o, uint(slice)) - A, -1e-7);
        if (zs < zr) {
            zb += zs;
            nb += 1.0;
        }
    }
    if (nb == 0.0) return 1.0;
    zb /= nb;
    float pen = radius * (zr - zb) / max(zb, 1e-3);
    float r = clamp(pen * uvPerM, 1.0 / 1024.0, 24.0 / 1024.0);
    float sum = 0.0;
    for (int i = 0; i < 12; i++) {
        float a = float(i) * 2.39996;
        float rr = sqrt((float(i) + 0.5) / 12.0) * r;
        float d = map.sample(pt, uv + float2(cos(a), sin(a)) * rr, uint(slice));
        float zs = B / min(d - A, -1e-7);
        sum += zs >= zr ? 1.0 : 0.0;
    }
    return sum / 12.0;
}

static bool rtOccluded(instance_acceleration_structure as, device const RtInst *insts, device const RtMat *mats,
                       device const TexRef *texs, float3 o, float3 d, float tmax) {
    return traceScene(as, insts, mats, texs, o, d, tmax, 0x02, true).hit;
}

struct HitS {
    bool hit;
    float t;
    float3 p;
    float3 n;
    float3 base;
    float3 emissive;
    float rough;
    float metal;
    float2 uv;
    uint mat;
};

static HitS hitSurface(instance_acceleration_structure as, device const RtInst *insts, device const RtMat *mats,
                       device const TexRef *texs, float3 o, float3 d, float tmax, float lod) {
    HitS h;
    h.hit = false;
    TraceHit x = traceScene(as, insts, mats, texs, o, d, tmax, 0x02, false);
    if (!x.hit) return h;
    RtInst ri = insts[x.instance_id];
    RtMat m = mats[ri.mat];
    uint i0 = ri.idx[x.primitive_id * 3], i1 = ri.idx[x.primitive_id * 3 + 1], i2 = ri.idx[x.primitive_id * 3 + 2];
    float2 bc = x.triangle_barycentric_coord;
    float w0 = 1.0 - bc.x - bc.y;
    Vtx a = ri.vtx[i0], b = ri.vtx[i1], c = ri.vtx[i2];
    float3 nl = float3(a.n) * w0 + float3(b.n) * bc.x + float3(c.n) * bc.y;
    float2 uv = float2(a.uv) * w0 + float2(b.uv) * bc.x + float2(c.uv) * bc.y;
    uv = uv * m.uv.xy + m.uv.zw;
    float3x3 nm = float3x3(ri.n0.xyz, ri.n1.xyz, ri.n2.xyz);
    float3 n = normalize(nm * nl);
    if (dot(n, d) > 0.0) n = -n;
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float4 base = m.base * ri.tint;
    if (m.tex.x >= 0) base *= texs[m.tex.x].t.sample(s, uv, level(lod));
    h.hit = true;
    h.t = x.distance;
    h.p = o + d * x.distance;
    h.n = n;
    h.base = base.rgb;
    h.rough = m.p0.x;
    h.metal = m.emissive.w;
    if (m.tex.z >= 0) {
        float4 mr = texs[m.tex.z].t.sample(s, uv, level(lod));
        h.rough *= mr.g;
        h.metal *= mr.b;
    }
    h.emissive = m.emissive.rgb;
    if (m.tex2.x >= 0) h.emissive *= texs[m.tex2.x].t.sample(s, uv, level(lod)).rgb;
    h.uv = uv;
    h.mat = ri.mat;
    return h;
}

static float3 shadeHitSimple(HitS h, float3 V, constant FrameH &f, texturecube<float> irrC,
                             texturecube<float> spec, instance_acceleration_structure as, device const RtInst *insts,
                             device const RtMat *mats, device const TexRef *texs) {
    if (h.base.r < 0.0) return 0.0;
    float3 diff = h.base * (1.0 - h.metal);
    float3 f0 = mix(float3(0.04), h.base, h.metal);
    constexpr sampler s(filter::linear, mip_filter::linear);
    float3 c = diff * irrC.sample(s, h.n).rgb + h.emissive;
    float mips = f.jitter.z;
    c += f0 * spec.sample(s, reflect(-V, h.n), level(saturate(h.rough) * (mips - 1.0))).rgb * 0.6;
    if (f.env.sunDir.w > 0.0) {
        float3 L = -normalize(f.env.sunDir.xyz);
        float nol = dot(h.n, L);
        if (nol > 0.0 && !rtOccluded(as, insts, mats, texs, h.p + h.n * 2e-3, L, 1e4))
            c += diff / PI * nol * f.env.sunColor.rgb;
    }
    return c;
}

static float3 brdfH(float3 N, float3 V, float3 L, float3 F0, float3 diff, float a, float cc, float cca) {
    float nol = saturate(dot(N, L));
    if (nol <= 0.0) return 0.0;
    float3 H = normalize(V + L);
    float nov = max(dot(N, V), 1e-4);
    float noh = saturate(dot(N, H));
    float voh = saturate(dot(V, H));
    float3 F = fresnel(F0, voh);
    float3 spec = ggxD(noh, a) * visSmith(nol, nov, a) * F;
    float3 r = ((1.0 - F) * diff / PI + spec) * nol;
    if (cc > 0.0) {
        float fc = 0.04 + 0.96 * pow(1.0 - voh, 5.0);
        r = r * (1.0 - cc * fc) + cc * ggxD(noh, cca) * visSmith(nol, nov, cca) * fc * nol;
    }
    return r;
}

fragment float4 fsHq(HOut in [[stage_in]], bool front [[front_facing]], constant FrameH &f [[buffer(1)]],
                     constant NodeH &n [[buffer(2)]], constant Light *lights [[buffer(3)]],
                     instance_acceleration_structure as [[buffer(7)]],
                     device const RtInst *insts [[buffer(8)]], device const RtMat *mats [[buffer(9)]],
                     device const TexRef *texs [[buffer(10)]], texture2d<float> t0 [[texture(0)]],
                     texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]],
                     texture2d<float> t3 [[texture(3)]], texture2d<float> t4 [[texture(4)]],
                     depth2d_array<float> sm [[texture(5)]], texturecube<float> spec [[texture(6)]],
                     texture2d<float> lut [[texture(7)]], texture2d<float> aoTex [[texture(8)]],
                     texturecube<float> irrC [[texture(9)]], depth2d_array<float> lsm [[texture(10)]],
                     constant float4x4 *lmats [[buffer(11)]], sampler s [[sampler(0)]]) {
    float3 V = f.viewport.z > 0.0 ? -normalize(f.invView[2].xyz) : normalize(f.camPos.xyz - in.world);
    MatS m = evalMaterial(in, front, n, t0, t1, t2, t3, t4, s, V, length(f.camPos.xyz - in.world));
    if (kMask && n.p1.y > 1.5 && n.p1.y < 2.5 && m.alpha < n.p1.x) discard_fragment();
    if (kMask && n.p3.w > 0.0) {
        float fd = length(f.camPos.xyz - in.world);
        float fk = smoothstep(n.p3.w * 0.7, n.p3.w, fd);
        float hv = float(pcgHash(uint(in.pos.x) * 1973u + uint(in.pos.y) * 9277u + uint(f.viewport.w) * 26699u) & 0xFFFFu) / 65535.0;
        if (hv < fk) discard_fragment();
    }
    float alpha = (n.p1.y > 2.5 || (n.p1.y < 0.5 && m.alpha < 0.999)) ? m.alpha : 1.0;
    if (n.ids.w != 0) return float4(m.base + m.emissive, alpha);
    float3 N = m.N;
    float nov = max(dot(N, V), 1e-4);
    float a = m.rough * m.rough;
    float spc = n.p2.w;
    float3 F0 = mix(float3(0.04 * spc), m.base, m.metal);
    float transmission = n.p2.y;
    float3 diff = m.base * (1.0 - m.metal) * (1.0 - transmission);
    float cc = n.p1.w;
    float cca = max(n.p2.x * n.p2.x, 1e-3);
    float3 lo = 0.0;
    uint frame = uint(f.viewport.w);
    Rng rng = rngAt(uint2(in.pos.xy), frame, 17u);
    bool rt = f.fx.w > 0.5;
    if (f.env.sunDir.w > 0.0) {
        float3 L = -normalize(f.env.sunDir.xyz);
        float trans = n.p3.y;
        float sv = shadowPcss(in.world, trans > 0.0 ? m.Ng * sign(dot(m.Ng, L) + 1e-4) : m.Ng, in.viewZ, f, sm, in.pos.xy, frame);
        lo += brdfH(N, V, L, F0, diff, a, cc, cca) * f.env.sunColor.rgb * sv * saturate(dot(m.Ng, L) * 8.0 + 0.5);
        if (trans > 0.0) lo += diff * trans * f.env.sunColor.rgb * sv * saturate(-dot(N, L)) / PI;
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
        if (att <= 1e-6) continue;
        float3 c = brdfH(N, V, L, F0, diff, a, cc, cca) * l.color.rgb * att;
        if (l.cone.w > 0.5) {
            int view = int(l.cone.w) - 1;
            if (l.pos.w < 0.5) {
                float3 dd = in.world - l.pos.xyz;
                float3 ad = abs(dd);
                int face = ad.x >= ad.y && ad.x >= ad.z ? (dd.x > 0.0 ? 0 : 1) : ad.y >= ad.z ? (dd.y > 0.0 ? 2 : 3) : (dd.z > 0.0 ? 4 : 5);
                view += face;
            }
            c *= localShadow(in.world + m.Ng * (0.004 + 0.004 * dist), lmats[view], lsm, view, l.cone.z, dist);
        }
        if (rt && f.fx.y > 0.5 && l.color.w > 0.5 && i < 16 && dot(c, 1.0) > 1e-5) {
            float3 tgt = l.pos.xyz;
            if (l.cone.z > 0.0) tgt += sunConeSample(L, 1.0, rng.next2()) * l.cone.z * 0.5;
            float3 o = in.world + m.Ng * 2e-3;
            float3 dd = tgt - o;
            float len = length(dd);
            if (rtOccluded(as, insts, mats, texs, o, dd / len, len - 1e-3)) c = 0.0;
        }
        lo += c;
    }
    float ao = 1.0;
    if (f.fx.x > 0.5) ao = aoTex.read(uint2(in.pos.xy)).r;
    ao = min(ao, m.occl);
    constexpr sampler ls(filter::linear, address::clamp_to_edge);
    float2 ab = lut.sample(ls, float2(nov, m.rough)).rg;
    float3 R = reflect(-V, N);
    constexpr sampler cs(filter::linear, mip_filter::linear);
    float mips = f.jitter.z;
    float3 env = spec.sample(cs, R, level(m.rough * (mips - 1.0))).rgb;
    if (rt && f.fx.z > 0.5 && m.rough < 0.5) {
        float3 Rr = R;
        if (m.rough > 0.06) {
            float3 tt, bb;
            basisOf(N, tt, bb);
            float3 vl = float3(dot(V, tt), dot(V, bb), dot(V, N));
            float3 hl = sampleVndf(vl, a, rng.next2());
            float3 H = tt * hl.x + bb * hl.y + N * hl.z;
            Rr = reflect(-V, H);
            if (dot(Rr, m.Ng) <= 0.0) Rr = R;
        }
        HitS h = hitSurface(as, insts, mats, texs, in.world + m.Ng * 3e-3, Rr, 1e4, 1.0 + m.rough * 6.0);
        if (h.hit) {
            float3 rc = shadeHitSimple(h, -Rr, f, irrC, spec, as, insts, mats, texs);
            float w = 1.0 - smoothstep(0.25, 0.5, m.rough);
            float fade = smoothstep(0.0, 0.3, h.t);
            env = mix(env, min(rc, 50.0), w * mix(0.6, 1.0, fade));
        }
    }
    float3 specOcc = float3(saturate(pow(nov + ao, exp2(-16.0 * m.rough - 1.0)) - 1.0 + ao));
    float3 irr = irrC.sample(cs, N).rgb;
    float3 ms = 1.0 + F0 * (1.0 / max(ab.x + ab.y, 1e-3) - 1.0);
    float3 amb = diff * irr * ao + env * (F0 * ab.x + ab.y) * ms * specOcc;
    if (n.p3.y > 0.0) amb += diff * n.p3.y * irrC.sample(cs, -N).rgb * ao;
    if (cc > 0.0) {
        float fc = 0.04 + 0.96 * pow(1.0 - nov, 5.0);
        float3 envc = spec.sample(cs, reflect(-V, m.Ng), level(n.p2.x * (mips - 1.0))).rgb;
        amb = amb * (1.0 - cc * fc) + cc * fc * envc * specOcc;
    }
    if (transmission > 0.0) {
        float3 T = refract(-V, N, 1.0 / max(n.p2.z, 1.01));
        float3 tc = spec.sample(cs, T, level(m.rough * (mips - 1.0))).rgb * m.base;
        amb += tc * transmission * (1.0 - fresnel(F0, nov).g);
    }
    float3 c = lo + amb + m.emissive;
    if (f.env.sky.z > 0.0 && f.viewport.z == 0.0) {
        float3 dv = -V;
        float k = fogAmount(f.camPos.xyz, in.world, f.env.sky.z, f.env.sky.w);
        float3 haze = spec.sample(cs, normalize(float3(dv.xy, 0.03)), level(mips - 3.0)).rgb;
        c = mix(c, haze, k);
    }
    return float4(c, alpha);
}

fragment float4 fsSkyHq(FsOut in [[stage_in]], constant FrameH &f [[buffer(1)]],
                        texturecube<float> src [[texture(0)]], texturecube<float> spec [[texture(1)]],
                        texture2d<float> map [[texture(2)]]) {
    float3 d;
    if (f.viewport.z > 0.0) {
        d = normalize(f.invView[2].xyz);
    } else {
        float2 px = in.pos.xy - 0.5 - f.jitter.xy;
        float3 o = float3((px.x - f.intr.z) / f.intr.x, (px.y - f.intr.w) / f.intr.y, 1.0);
        d = normalize((f.invView * float4(o, 0.0)).xyz);
    }
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float3 c;
    int model = int(f.env.p.x);
    float blur = f.env.groundAlbedo.w;
    if (blur > 0.0) {
        c = spec.sample(s, d, level(blur * (f.jitter.z - 1.0))).rgb;
    } else if (f.env.sky.y > 0.5) {
        float2 uv = dirToEquirect(d, f.env.p.z);
        c = map.sample(s, uv, level(0.0)).rgb * f.env.p.y;
    } else if (model == 3 || model == 4) {
        c = proceduralEnv(d, f.env) * f.env.p.y;
    } else {
        c = src.sample(s, d, level(0.0)).rgb;
    }
    c += sunDisc(d, f.env) * (model == 1 || f.env.sky.y > 0.5 ? 1.0 : 0.0);
    return float4(c * f.env.sky.x, 1.0);
}

kernel void aoTrace(texture2d<float> depth [[texture(0)]], texture2d<float> nr [[texture(1)]],
                    texture2d<float, access::write> out [[texture(2)]], constant FrameH &f [[buffer(0)]],
                    instance_acceleration_structure as [[buffer(1)]], device const RtInst *insts [[buffer(2)]],
                    device const RtMat *mats [[buffer(3)]], device const TexRef *texs [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    uint2 blk = g * 2;
    if (blk.x >= w || blk.y >= h) return;
    uint fr = uint(f.viewport.w);
    uint2 sub = uint2(fr & 1u, (fr >> 1) & 1u);
    uint2 b1 = min(blk + uint2(1, 1), uint2(w - 1, h - 1));
    g = min(blk + sub, uint2(w - 1, h - 1));
    float z = depth.read(g).r;
    if (z >= 1.0) {
        out.write(float4(1.0), blk);
        out.write(float4(1.0), uint2(b1.x, blk.y));
        out.write(float4(1.0), uint2(blk.x, b1.y));
        out.write(float4(1.0), b1);
        return;
    }
    float2 ndc = (float2(g) + 0.5 - f.jitter.xy) / float2(w, h) * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float4 wp = f.invViewProj * float4(ndc, z, 1.0);
    float3 p = wp.xyz / wp.w;
    float3 n = nr.read(g).xyz;
    float radius = f.fx2.x;
    Rng rng = rngAt(g, uint(f.viewport.w), 91u);
    float vis = 0.0;
    const int N = 1;
    float dist = length(f.camPos.xyz - p);
    float3 o = p + n * (1e-3 + dist * 2e-4);
    for (int i = 0; i < N; i++) {
        float3 d = cosineSample(rng.next2(), n);
        TraceHit x = traceScene(as, insts, mats, texs, o, d, radius, 0x02, false);
        float occ = x.hit ? 1.0 - smoothstep(0.0, radius, x.distance) : 0.0;
        vis += 1.0 - occ;
    }
    float a = pow(vis / N, f.fx2.y);
    for (uint y = blk.y; y <= b1.y; y++)
        for (uint x = blk.x; x <= b1.x; x++) {
            float zz = depth.read(uint2(x, y)).r;
            out.write(float4(zz >= 1.0 ? 1.0 : a), uint2(x, y));
        }
}
