// Progressive path tracer on Metal hardware ray tracing (GGX + Lambert + clearcoat + glass, MIS with the sun,
// the environment and local lights, Russian roulette) and its variance-guided a-trous denoiser.

kernel void windDisplace(device const Vtx *vin [[buffer(0)]], device Vtx *vout [[buffer(1)]],
                         constant float4x4 &model [[buffer(2)]], constant float4x4 &inv [[buffer(3)]],
                         constant float4 &wind [[buffer(4)]], constant float4 &p [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= uint(p.y)) return;
    Vtx v = vin[i];
    float3 w = (model * float4(float3(v.p), 1.0)).xyz;
    float3 off = windOffsetH(w, v.uv[1], wind, p.x);
    v.p = packed_float3(float3(v.p) + (inv * float4(off, 0.0)).xyz);
    vout[i] = v;
}

struct PtHit {
    bool hit;
    float t;
    float3 p;
    float3 n;
    float3 ng;
    float3 base;
    float alpha;
    float3 emissive;
    float rough;
    float metal;
    float cc;
    float ccr;
    float trans;
    float ior;
    float spec;
    float thin;
    bool unlit;
};

static PtHit ptIntersect(instance_acceleration_structure as, device const RtInst *insts, device const RtMat *mats,
                         device const TexRef *texs, float3 o, float3 d, float3 camPos) {
    PtHit h;
    h.hit = false;
    TraceHit x = traceScene(as, insts, mats, texs, o, d, 1e6, 0x01, false);
    if (!x.hit) return h;
    RtInst ri = insts[x.instance_id];
    RtMat m = mats[ri.mat];
    uint i0 = ri.idx[x.primitive_id * 3], i1 = ri.idx[x.primitive_id * 3 + 1], i2 = ri.idx[x.primitive_id * 3 + 2];
    float2 bc = x.triangle_barycentric_coord;
    float w0 = 1.0 - bc.x - bc.y;
    Vtx a = ri.vtx[i0], b = ri.vtx[i1], c = ri.vtx[i2];
    float3x3 nm = float3x3(ri.n0.xyz, ri.n1.xyz, ri.n2.xyz);
    float3 pa = float3(a.p), pb = float3(b.p), pc = float3(c.p);
    float3 ng = normalize(nm * cross(pb - pa, pc - pa));
    float3 nl = normalize(nm * (float3(a.n) * w0 + float3(b.n) * bc.x + float3(c.n) * bc.y));
    float2 uv = (float2(a.uv) * w0 + float2(b.uv) * bc.x + float2(c.uv) * bc.y) * m.uv.xy + m.uv.zw;
    bool flip = dot(ng, d) > 0.0;
    if (flip) ng = -ng;
    if (dot(nl, ng) < 0.0) nl = -nl;
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float lod = clamp(log2(x.distance + 1.0) * 0.7, 0.0, 6.0);
    float4 base = m.base * ri.tint;
    if (m.tex.x >= 0) base *= texs[m.tex.x].t.sample(s, uv, level(lod));
    float3 n = nl;
    if (m.tex.y >= 0) {
        float3 tn = texs[m.tex.y].t.sample(s, uv, level(lod)).xyz * 2.0 - 1.0;
        tn.xy *= m.p0.y;
        float4 ta = ri.tan[i0], tb = ri.tan[i1], tc = ri.tan[i2];
        float3 T = float3(ta.xyz) * w0 + float3(tb.xyz) * bc.x + float3(tc.xyz) * bc.y;
        float3x3 mm = float3x3(ri.n0.xyz, ri.n1.xyz, ri.n2.xyz);
        T = normalize(mm * T);
        T = normalize(T - nl * dot(nl, T) + 1e-7);
        float3 B = cross(nl, T) * (ta.w < 0.0 ? -1.0 : 1.0);
        n = normalize(T * tn.x + B * tn.y + nl * max(tn.z, 1e-3));
    }
    if (dot(n, -d) < 0.02) n = normalize(n + ng * (0.02 - dot(n, -d)));
    h.hit = true;
    h.t = x.distance;
    h.p = o + d * x.distance;
    h.n = n;
    h.ng = ng;
    h.base = base.rgb;
    h.alpha = base.a;
    h.rough = m.p0.x;
    h.metal = m.emissive.w;
    if (m.tex.z >= 0) {
        float4 mr = texs[m.tex.z].t.sample(s, uv, level(lod));
        h.rough *= mr.g;
        h.metal *= mr.b;
    }
    if (m.p4.y > 0.0) {
        float ck = smoothstep(m.p4.x, m.p4.y, length(h.p - camPos));
        h.base = mix(h.base, canopyColor(h.p.xy, m.p4.z, m.p4.w), ck);
        h.rough = mix(h.rough, 0.9, ck);
    }
    h.rough = clamp(h.rough, 0.03, 1.0);
    h.emissive = m.emissive.rgb;
    if (m.tex2.x >= 0) h.emissive *= texs[m.tex2.x].t.sample(s, uv, level(lod)).rgb;
    h.cc = m.p1.w;
    h.ccr = max(m.p2.x, 0.03);
    h.trans = m.p2.y;
    h.ior = max(m.p2.z, 1.01);
    h.spec = m.p2.w;
    h.thin = m.p3.y;
    h.unlit = m.p1.y > 3.5;
    if (h.trans > 0.0 && flip) h.ior = 1.0 / h.ior;
    return h;
}

static bool ptOccluded(instance_acceleration_structure as, device const RtInst *insts, device const RtMat *mats,
                       device const TexRef *texs, float3 o, float3 d, float tmax) {
    return traceScene(as, insts, mats, texs, o, d, tmax, 0x02, true).hit;
}

static float3 ptEnv(float3 d, constant FrameH &f, texturecube<float> cube, texture2d<float> map) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    int model = int(f.env.p.x);
    if (f.env.sky.y > 0.5) return map.sample(s, dirToEquirect(d, f.env.p.z), level(0.0)).rgb * f.env.p.y;
    if (model == 3 || model == 4) return proceduralEnv(d, f.env) * f.env.p.y;
    return cube.sample(s, d, level(0.0)).rgb;
}

static float envPdf(float3 d, constant FrameH &f, device const float *cond, device const float *marg, uint2 sz) {
    float2 uv = dirToEquirect(d, f.env.p.z);
    uint c = min(uint(uv.x * sz.x), sz.x - 1), r = min(uint(uv.y * sz.y), sz.y - 1);
    float pm = marg[r] - (r > 0 ? marg[r - 1] : 0.0);
    float pc = cond[r * sz.x + c] - (c > 0 ? cond[r * sz.x + c - 1] : 0.0);
    float st = sin((float(r) + 0.5) / sz.y * PI);
    if (st <= 0.0) return 0.0;
    return pm * pc * float(sz.x * sz.y) / (2.0 * PI * PI * st);
}

static uint lowerBound(device const float *a, uint n, float x) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (a[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    return min(lo, n - 1);
}

static float3 envSample(float2 u, constant FrameH &f, device const float *cond, device const float *marg, uint2 sz,
                        thread float &pdf) {
    uint r = lowerBound(marg, sz.y, u.y);
    uint c = lowerBound(cond + r * sz.x, sz.x, u.x);
    float2 uv = (float2(c, r) + 0.5) / float2(sz);
    float3 d = equirectToDir(uv, f.env.p.z);
    pdf = envPdf(d, f, cond, marg, sz);
    return d;
}

struct Bsdf {
    float3 diff;
    float3 f0;
    float a;
    float cc;
    float cca;
    float pSpec;
    float pCc;
};

static Bsdf bsdfOf(PtHit h, float nov) {
    Bsdf b;
    b.diff = h.base * (1.0 - h.metal) * (1.0 - h.trans);
    b.f0 = mix(float3(0.04 * h.spec), h.base, h.metal);
    b.a = max(h.rough * h.rough, 1e-3);
    b.cc = h.cc;
    b.cca = max(h.ccr * h.ccr, 1e-3);
    float fs = luminance(fresnel(b.f0, nov));
    float fd = luminance(b.diff) * (1.0 - fs);
    b.pSpec = clamp(fs / max(fs + fd, 1e-4), 0.08, 0.95);
    if (luminance(b.diff) < 1e-4) b.pSpec = 1.0;
    b.pCc = b.cc > 0.0 ? clamp(0.25 * b.cc, 0.05, 0.5) : 0.0;
    return b;
}

static float3 bsdfEval(Bsdf b, float3 n, float3 v, float3 l, thread float &pdf) {
    float nol = dot(n, l), nov = max(dot(n, v), 1e-4);
    pdf = 0.0;
    if (nol <= 0.0) return 0.0;
    float3 h = normalize(v + l);
    float noh = saturate(dot(n, h)), voh = saturate(dot(v, h));
    float D = ggxD(noh, b.a);
    float3 F = fresnel(b.f0, voh);
    float3 spec = D * visSmith(nol, nov, b.a) * F;
    float3 r = ((1.0 - F) * b.diff / PI + spec) * nol;
    float pdfS = D * smithG1(nov, b.a) / (4.0 * nov);
    float pdfD = nol / PI;
    float pdfC = 0.0;
    if (b.cc > 0.0) {
        float fc = 0.04 + 0.96 * pow(1.0 - voh, 5.0);
        float Dc = ggxD(noh, b.cca);
        r = r * (1.0 - b.cc * fc) + b.cc * Dc * visSmith(nol, nov, b.cca) * fc * nol;
        pdfC = Dc * smithG1(nov, b.cca) / (4.0 * nov);
    }
    pdf = (1.0 - b.pCc) * (b.pSpec * pdfS + (1.0 - b.pSpec) * pdfD) + b.pCc * pdfC;
    return r;
}

static float3 localDir(float3 n, float3 v, thread float3 &t, thread float3 &bt) {
    basisOf(n, t, bt);
    return float3(dot(v, t), dot(v, bt), dot(v, n));
}

kernel void ptTrace(texture2d<float, access::read_write> acc [[texture(0)]],
                    texture2d<float, access::read_write> aux [[texture(1)]],
                    texture2d<float, access::read_write> nrm [[texture(2)]], texturecube<float> cube [[texture(3)]],
                    texture2d<float> map [[texture(4)]], constant FrameH &f [[buffer(0)]],
                    instance_acceleration_structure as [[buffer(1)]], device const RtInst *insts [[buffer(2)]],
                    device const RtMat *mats [[buffer(3)]], device const TexRef *texs [[buffer(4)]],
                    constant Light *lights [[buffer(5)]], device const float *cond [[buffer(6)]],
                    device const float *marg [[buffer(7)]], constant uint4 &u [[buffer(8)]],
                    constant float4 &q [[buffer(9)]], uint2 g [[thread_position_in_grid]]) {
    uint W = acc.get_width(), H = acc.get_height();
    if (g.x >= W || g.y >= H) return;
    uint2 envSz = uint2(1024, 512);
    bool envIs = u.w != 0;
    float4 sumC = u.x == 0 ? float4(0.0) : acc.read(g);
    float4 sumA = u.x == 0 ? float4(0.0) : aux.read(g);
    float4 sumN = u.x == 0 ? float4(0.0) : nrm.read(g);
    float3 toSun = -normalize(f.env.sunDir.xyz);
    float sunR = max(f.env.sunColor.w, 1e-3);
    float sunCos = cos(sunR);
    float sunPdf = 1.0 / (2.0 * PI * (1.0 - sunCos));
    float3 sunL = f.env.sunColor.rgb * sunPdf;
    bool sunOn = f.env.sunDir.w > 0.0 && f.env.sunColor.w >= 0.0;
    int lightCount = min(int(f.misc.y), 16);
    for (uint sIdx = 0; sIdx < u.y; sIdx++) {
        Rng rng = rngAt(g, u.x + sIdx, 7u);
        float2 j = rng.next2();
        float rr = sqrt(-2.0 * log(max(j.x, 1e-6))) * 0.4;
        float2 jit = float2(cos(2.0 * PI * j.y), sin(2.0 * PI * j.y)) * rr;
        float2 px = float2(g) + 0.5 + jit;
        float3 o, d;
        if (f.viewport.z > 0.0) {
            float hh = f.jitter.w * 0.5, hw = hh * float(W) / float(H);
            float2 ndc = px / float2(W, H) * 2.0 - 1.0;
            o = (f.invView * float4(ndc.x * hw, ndc.y * hh, 0.0, 1.0)).xyz;
            d = normalize(f.invView[2].xyz);
        } else {
            float3 oc = float3((px.x - 0.5 - f.intr.z) / f.intr.x, (px.y - 0.5 - f.intr.w) / f.intr.y, 1.0);
            float3 dc = normalize(oc);
            float3 lo = 0.0;
            if (q.y > 0.0) {
                float2 lu = rng.next2();
                float lr = sqrt(lu.x) * q.y * 0.5;
                lo = float3(cos(2.0 * PI * lu.y) * lr, sin(2.0 * PI * lu.y) * lr, 0.0);
                float3 fp = oc * q.z;
                dc = normalize(fp - lo);
            }
            o = (f.invView * float4(lo, 1.0)).xyz;
            d = normalize((f.invView * float4(dc, 0.0)).xyz);
        }
        float3 L = 0.0, T = 1.0;
        float prevPdf = 0.0;
        bool specular = true;
        float3 albedo = 1.0, firstN = 0.0;
        float firstZ = 1e9, fogK = 0.0;
        float3 haze = 0.0;
        for (int depth = 0; depth <= int(u.z); depth++) {
            PtHit h = ptIntersect(as, insts, mats, texs, o, d, f.camPos.xyz);
            if (!h.hit) {
                float3 e = ptEnv(d, f, cube, map);
                if (depth == 0) {
                    e *= f.env.sky.x;
                    if (sunOn && dot(d, toSun) >= sunCos) e += sunL;
                    L += e;
                    break;
                }
                float w = 1.0;
                if (!specular && envIs) {
                    float pe = envPdf(d, f, cond, marg, envSz);
                    w = prevPdf * prevPdf / (prevPdf * prevPdf + pe * pe);
                }
                float3 c = T * e * w;
                if (sunOn && dot(d, toSun) >= sunCos) {
                    float ws = specular ? 1.0 : prevPdf * prevPdf / (prevPdf * prevPdf + sunPdf * sunPdf);
                    c += T * sunL * ws;
                }
                if (depth > 1 && luminance(c) > q.x) c *= q.x / luminance(c);
                L += c;
                break;
            }
            float3 v = -d;
            if (depth == 0) {
                albedo = h.base;
                firstN = h.n;
                firstZ = h.t;
                if (f.env.sky.z > 0.0 && f.viewport.z == 0.0) {
                    constexpr sampler hs(filter::linear, mip_filter::linear);
                    fogK = fogAmount(o, h.p, f.env.sky.z, f.env.sky.w);
                    haze = cube.sample(hs, normalize(float3(d.xy, 0.03)), level(5.0)).rgb;
                }
            }
            if (h.unlit) {
                L += T * (h.base + h.emissive);
                break;
            }
            L += T * h.emissive;
            float3 p = h.p + h.ng * (1e-4 + h.t * 2e-6);
            if (h.trans > 0.0 && rng.next() < h.trans) {
                float cosi = dot(v, h.n);
                float eta = h.ior;
                float Fr = dielectricF(abs(cosi), eta);
                if (rng.next() < Fr) {
                    d = reflect(-v, h.n);
                    o = p;
                } else {
                    float3 rt = refract(-v, h.n, 1.0 / eta);
                    if (dot(rt, rt) < 1e-8) rt = reflect(-v, h.n);
                    d = normalize(rt);
                    o = h.p - h.ng * (1e-4 + h.t * 2e-6);
                    T *= h.base;
                }
                specular = true;
                continue;
            }
            if (h.thin > 0.0 && rng.next() < 0.5 * h.thin) {
                d = cosineSample(rng.next2(), -h.n);
                o = h.p - h.ng * (1e-4 + h.t * 2e-6);
                T *= h.base * (1.0 - h.metal) * 2.0;
                prevPdf = dot(d, -h.n) / PI;
                specular = false;
                continue;
            }
            float nov = max(dot(h.n, v), 1e-4);
            Bsdf b = bsdfOf(h, nov);
            float3 direct = 0.0;
            if (sunOn) {
                float3 l = sunConeSample(toSun, sunR, rng.next2());
                float pdfB;
                float3 fv = bsdfEval(b, h.n, v, l, pdfB);
                if (dot(fv, 1.0) > 0.0 && dot(l, h.ng) > 0.0 && !ptOccluded(as, insts, mats, texs, p, l, 1e6)) {
                    float w = sunPdf * sunPdf / (sunPdf * sunPdf + pdfB * pdfB);
                    direct += fv * sunL / sunPdf * w;
                }
            }
            if (envIs) {
                float pe;
                float3 l = envSample(rng.next2(), f, cond, marg, envSz, pe);
                float pdfB;
                float3 fv = bsdfEval(b, h.n, v, l, pdfB);
                if (pe > 0.0 && dot(fv, 1.0) > 0.0 && dot(l, h.ng) > 0.0 && !ptOccluded(as, insts, mats, texs, p, l, 1e6)) {
                    float w = pe * pe / (pe * pe + pdfB * pdfB);
                    direct += fv * ptEnv(l, f, cube, map) / pe * w;
                }
            }
            for (int i = 0; i < lightCount; i++) {
                Light lt = lights[i];
                float3 tgt = lt.pos.xyz;
                float3 dl = tgt - h.p;
                float dist0 = length(dl);
                if (lt.cone.z > 0.0) tgt += sunConeSample(dl / dist0, 1.0, rng.next2()) * lt.cone.z * 0.5;
                dl = tgt - p;
                float dist2 = max(dot(dl, dl), 1e-6);
                float dist = sqrt(dist2);
                float3 l = dl / dist;
                float att = 1.0 / dist2;
                if (lt.dir.w > 0.0) {
                    float r = saturate(1.0 - pow(dist / lt.dir.w, 4.0));
                    att *= r * r;
                }
                if (lt.pos.w > 0.5) att *= smoothstep(lt.cone.y, lt.cone.x, dot(-l, lt.dir.xyz));
                if (att <= 1e-7) continue;
                float pdfB;
                float3 fv = bsdfEval(b, h.n, v, l, pdfB);
                if (dot(fv, 1.0) <= 0.0) continue;
                if (lt.color.w > 0.5 && ptOccluded(as, insts, mats, texs, p, l, dist - 1e-3)) continue;
                direct += fv * lt.color.rgb * att;
            }
            float3 cd = T * direct;
            if (depth > 0) {
                float lc = luminance(cd);
                if (lc > q.x) cd *= q.x / lc;
            }
            L += cd;
            float3 t, bt;
            float3 vl = localDir(h.n, v, t, bt);
            float3 l;
            float2 xi = rng.next2();
            float pick = rng.next();
            if (pick < b.pCc) {
                float3 hl = sampleVndf(vl, b.cca, xi);
                l = reflect(-v, t * hl.x + bt * hl.y + h.n * hl.z);
            } else if ((pick - b.pCc) / max(1.0 - b.pCc, 1e-4) < b.pSpec) {
                float3 hl = sampleVndf(vl, b.a, xi);
                l = reflect(-v, t * hl.x + bt * hl.y + h.n * hl.z);
            } else {
                l = cosineSample(xi, h.n);
            }
            float pdf;
            float3 fv = bsdfEval(b, h.n, v, l, pdf);
            if (pdf <= 1e-7 || dot(l, h.ng) <= 0.0) break;
            T *= fv / pdf;
            prevPdf = pdf;
            specular = b.a < 0.002 && b.pSpec > 0.99;
            o = p;
            d = l;
            if (depth >= 2) {
                float pr = clamp(max(T.r, max(T.g, T.b)), 0.05, 0.95);
                if (rng.next() > pr) break;
                T /= pr;
            }
        }
        L = mix(max(L, 0.0), haze, fogK);
        if (!all(isfinite(L))) L = 0.0;
        sumC += float4(L, luminance(L) * luminance(L));
        sumA += float4(albedo, 1.0);
        sumN += float4(firstN, firstZ);
    }
    acc.write(sumC, g);
    aux.write(sumA, g);
    nrm.write(sumN, g);
}

kernel void ptResolve(texture2d<float> acc [[texture(0)]], texture2d<float> aux [[texture(1)]],
                      texture2d<float> nrm [[texture(2)]], texture2d<float, access::write> irr [[texture(3)]],
                      texture2d<float, access::write> gbuf [[texture(4)]], constant float4 &p [[buffer(0)]],
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x >= irr.get_width() || g.y >= irr.get_height()) return;
    float inv = p.x;
    float4 c = acc.read(g) * inv;
    float3 a = aux.read(g).rgb * inv;
    float4 n = nrm.read(g) * inv;
    float mean = luminance(c.rgb);
    float var = max(c.a - mean * mean, 0.0) * inv;
    float3 dm = c.rgb / max(a, 0.03);
    float ln = length(n.xyz);
    irr.write(float4(dm, var / max(luminance(max(a, 0.03)) * luminance(max(a, 0.03)), 1e-6)), g);
    gbuf.write(float4(ln > 0.0 ? n.xyz / ln : float3(0.0), n.w), g);
}

kernel void ptAtrous(texture2d<float> src [[texture(0)]], texture2d<float> gbuf [[texture(1)]],
                     texture2d<float, access::write> dst [[texture(2)]], constant float4 &p [[buffer(0)]],
                     uint2 g [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (g.x >= w || g.y >= h) return;
    int step = int(p.x);
    float4 c0 = src.read(g);
    float4 g0 = gbuf.read(g);
    if (dot(g0.xyz, g0.xyz) < 0.01) {
        dst.write(c0, g);
        return;
    }
    float l0 = luminance(c0.rgb);
    float sl = p.y * sqrt(max(c0.a, 0.0)) + 1e-3;
    const float k[3] = {0.375, 0.25, 0.0625};
    float3 sum = 0.0;
    float var = 0.0, ws = 0.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            int2 q = int2(g) + int2(x, y) * step;
            if (q.x < 0 || q.y < 0 || q.x >= int(w) || q.y >= int(h)) continue;
            float4 c = src.read(uint2(q));
            float4 gq = gbuf.read(uint2(q));
            float wn = pow(saturate(dot(gq.xyz, g0.xyz)), 64.0);
            float wz = exp(-abs(gq.w - g0.w) / (0.01 * g0.w * float(step) + 1e-3));
            float wl = exp(-abs(luminance(c.rgb) - l0) / sl);
            float wk = k[abs(x)] * k[abs(y)] * wn * wz * wl;
            sum += c.rgb * wk;
            var += c.a * wk * wk;
            ws += wk;
        }
    dst.write(float4(sum / ws, var / (ws * ws)), g);
}

kernel void ptCompose(texture2d<float> irr [[texture(0)]], texture2d<float> aux [[texture(1)]],
                      texture2d<float, access::write> hdr [[texture(2)]], constant float4 &p [[buffer(0)]],
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x >= hdr.get_width() || g.y >= hdr.get_height()) return;
    float3 a = aux.read(g).rgb * p.x;
    hdr.write(float4(irr.read(g).rgb * max(a, 0.03), 1.0), g);
}
