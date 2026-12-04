// Post-processing for the photoreal modes: accumulation, AO filtering, TAA, per-object motion blur, bloom,
// auto exposure and the AgX/ACES display transform with vignette, grain and sharpening.

kernel void accumAdd(texture2d<float> hdr [[texture(0)]], texture2d<float, access::read_write> acc [[texture(1)]],
                     constant uint4 &u [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= acc.get_width() || g.y >= acc.get_height()) return;
    float4 c = float4(min(hdr.read(g).rgb, 65000.0), 1.0);
    acc.write(u.x == 0 ? c : acc.read(g) + c, g);
}

kernel void accumResolve(texture2d<float> acc [[texture(0)]], texture2d<float, access::write> hdr [[texture(1)]],
                         constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= hdr.get_width() || g.y >= hdr.get_height()) return;
    hdr.write(float4(acc.read(g).rgb * p.x, 1.0), g);
}

kernel void aoBlur(texture2d<float> raw [[texture(0)]], texture2d<float> depth [[texture(1)]],
                   texture2d<float> nr [[texture(2)]], texture2d<float, access::write> out [[texture(3)]],
                   constant FrameH &f [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float z0 = depth.read(g).r;
    float3 n0 = nr.read(g).xyz;
    float lz0 = f.misc.z / max(1.0 - z0 * (1.0 - f.misc.z / f.misc.w), 1e-6);
    float sum = 0.0, ws = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            int2 q = clamp(int2(g) + int2(x, y) * 2, int2(0), int2(w - 1, h - 1));
            float z = depth.read(uint2(q)).r;
            float lz = f.misc.z / max(1.0 - z * (1.0 - f.misc.z / f.misc.w), 1e-6);
            float wz = exp(-abs(lz - lz0) / max(lz0 * 0.02, 1e-4));
            float wn = pow(saturate(dot(nr.read(uint2(q)).xyz, n0)), 16.0);
            float wk = exp(-float(x * x + y * y) / 2.0) * wz * wn;
            sum += raw.read(uint2(q)).r * wk;
            ws += wk;
        }
    out.write(float4(ws > 0.0 ? sum / ws : 1.0), g);
}

kernel void aoTemporal(texture2d<float> cur [[texture(0)]], texture2d<float> hist [[texture(1)]],
                       texture2d<float> vel [[texture(2)]], texture2d<float, access::write> out [[texture(3)]],
                       constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float c = cur.read(g).r;
    float2 uv = (float2(g) + 0.5) / float2(w, h);
    float2 pv = uv - vel.read(g).xy;
    if (p.x > 0.5 || any(pv < 0.0) || any(pv > 1.0)) {
        out.write(float4(c), g);
        return;
    }
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float hv = hist.sample(s, pv).r;
    float lo = 1.0, hi = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            float v = cur.read(uint2(clamp(int2(g) + int2(x, y), int2(0), int2(w - 1, h - 1)))).r;
            lo = min(lo, v);
            hi = max(hi, v);
        }
    hv = clamp(hv, lo - 0.1, hi + 0.1);
    out.write(float4(mix(hv, c, 0.15)), g);
}

static float3 toYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

static float3 fromYCoCg(float3 c) { return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

static float3 histCatmull(texture2d<float> t, float2 uv, float2 size) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 sp = uv * size;
    float2 tc = floor(sp - 0.5) + 0.5;
    float2 f = sp - tc;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 t0 = (tc - 1.0) / size, t3 = (tc + 2.0) / size, t12 = (tc + w2 / w12) / size;
    float3 r = 0.0;
    r += t.sample(s, float2(t12.x, t0.y)).rgb * (w12.x * w0.y);
    r += t.sample(s, float2(t0.x, t12.y)).rgb * (w0.x * w12.y);
    r += t.sample(s, float2(t12.x, t12.y)).rgb * (w12.x * w12.y);
    r += t.sample(s, float2(t3.x, t12.y)).rgb * (w3.x * w12.y);
    r += t.sample(s, float2(t12.x, t3.y)).rgb * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / ws, 0.0);
}

kernel void taaResolve(texture2d<float> cur [[texture(0)]], texture2d<float> hist [[texture(1)]],
                       texture2d<float> depth [[texture(2)]], texture2d<float> vel [[texture(3)]],
                       texture2d<float, access::write> out [[texture(4)]], constant FrameH &f [[buffer(0)]],
                       constant float4 &p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float2 size = float2(w, h);
    float3 c = cur.read(g).rgb;
    float3 m1 = 0.0, m2 = 0.0;
    float best = 2.0;
    int2 bestAt = int2(g);
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            int2 q = clamp(int2(g) + int2(x, y), int2(0), int2(w - 1, h - 1));
            float3 v = toYCoCg(cur.read(uint2(q)).rgb / (1.0 + luminance(cur.read(uint2(q)).rgb)));
            m1 += v;
            m2 += v * v;
            float z = depth.read(uint2(q)).r;
            if (z < best) {
                best = z;
                bestAt = q;
            }
        }
    float2 uv = (float2(g) + 0.5) / size;
    float2 pv;
    if (best >= 1.0) {
        float2 ndc = uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
        float4 wp = f.invViewProj * float4(ndc, 1.0, 1.0);
        float4 pc = f.prevViewProj * float4(normalize(wp.xyz / wp.w - f.camPos.xyz) * 1e4 + f.camPos.xyz, 1.0);
        pv = (pc.xy / pc.w) * float2(0.5, -0.5) + 0.5;
    } else {
        pv = uv - vel.read(uint2(bestAt)).xy;
    }
    if (p.x > 0.5 || any(pv < 0.0) || any(pv > 1.0)) {
        out.write(float4(c, 1.0), g);
        return;
    }
    float3 hc = histCatmull(hist, pv, size);
    float3 mean = m1 / 9.0;
    float3 sd = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
    float3 hy = toYCoCg(hc / (1.0 + luminance(hc)));
    float3 lo = mean - 1.25 * sd, hi = mean + 1.25 * sd;
    float3 center = 0.5 * (lo + hi), ext = max(0.5 * (hi - lo), 1e-5);
    float3 off = hy - center;
    float3 ts = abs(off / ext);
    float mx = max(ts.x, max(ts.y, ts.z));
    if (mx > 1.0) hy = center + off / mx;
    float3 hcl = fromYCoCg(hy);
    hcl = hcl / max(1.0 - luminance(hcl), 1e-4);
    float speed = length(vel.read(uint2(bestAt)).xy * size);
    float alpha = mix(p.y, 0.25, saturate(speed / 20.0));
    float wc = alpha / (1.0 + luminance(c)), wh = (1.0 - alpha) / (1.0 + luminance(hcl));
    out.write(float4((c * wc + hcl * wh) / (wc + wh), 1.0), g);
}

static float linearDepth(float d, constant FrameH &f) {
    float n = f.misc.z, fa = f.misc.w;
    return n * fa / max(fa - d * (fa - n), 1e-6);
}

static float cocOf(float z, constant float4 &p) {
    return min(0.5 * p.x * p.z * abs(z - p.y) / max(z * p.y, 1e-4), 18.0);
}

kernel void dofTile(texture2d<float> depth [[texture(0)]], texture2d<float, access::write> tile [[texture(1)]],
                    constant FrameH &f [[buffer(0)]], constant float4 &p [[buffer(1)]],
                    uint2 g [[thread_position_in_grid]]) {
    if (g.x >= tile.get_width() || g.y >= tile.get_height()) return;
    uint2 size = uint2(depth.get_width(), depth.get_height());
    float best = 0.0;
    for (uint y = 0; y < 16; y += 2)
        for (uint x = 0; x < 16; x += 2) {
            uint2 q = min(g * 16 + uint2(x, y), size - 1);
            float z = linearDepth(depth.read(q).r, f);
            if (z < p.y) best = max(best, cocOf(z, p));
        }
    tile.write(float4(best, 0.0, 0.0, 0.0), g);
}

kernel void dofDilate(texture2d<float> tile [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],
                      uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float best = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            best = max(best, tile.read(uint2(clamp(int2(g) + int2(x, y), int2(0), int2(w - 1, h - 1)))).r);
    out.write(float4(best), g);
}

kernel void dofGather(texture2d<float> src [[texture(0)]], texture2d<float> depth [[texture(1)]],
                      texture2d<float, access::write> out [[texture(2)]], texture2d<float> nearTile [[texture(3)]],
                      constant FrameH &f [[buffer(0)]], constant float4 &p [[buffer(1)]],
                      uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float zc = linearDepth(depth.read(g).r, f);
    float cc = cocOf(zc, p);
    float3 c0 = src.read(g).rgb;
    float R = max(cc, nearTile.read(g / 16).r);
    if (R < 0.5) {
        out.write(float4(c0, 1.0), g);
        return;
    }
    bool centerNear = zc < p.y && cc > 1.0;
    float3 bg = centerNear ? float3(0.0) : c0;
    float bgw = centerNear ? 0.0 : 1.0;
    float3 fg = centerNear ? c0 : float3(0.0);
    float fgw = centerNear ? 1.0 : 0.0;
    float ang = float(pcgHash(g.x * 1973u + g.y * 9277u + uint(p.w) * 26699u) & 1023u) / 1024.0 * 6.2831853;
    const int N = 48;
    for (int i = 0; i < N; i++) {
        float r = sqrt((float(i) + 0.5) / N) * R;
        float a = float(i) * 2.39996 + ang;
        int2 q = clamp(int2(float2(g) + float2(cos(a), sin(a)) * r + 0.5), int2(0), int2(w - 1, h - 1));
        float zs = linearDepth(depth.read(uint2(q)).r, f);
        float cs = cocOf(zs, p);
        float3 col = src.read(uint2(q)).rgb;
        if (zs < p.y && cs > 1.0) {
            float cover = smoothstep(r - 1.0, r + 0.5, cs);
            fg += col * cover;
            fgw += cover;
        } else {
            float cover = centerNear ? 1.0 : smoothstep(r - 1.0, r + 0.5, min(cs, max(cc, 0.5)));
            bg += col * cover;
            bgw += cover;
        }
    }
    float3 bgc = bgw > 0.0 ? bg / bgw : c0;
    float3 fgc = fgw > 0.0 ? fg / fgw : c0;
    float alpha = saturate(fgw / float(N + 1) * (centerNear ? 1.6 : 1.15));
    if (bgw <= 0.0) alpha = 1.0;
    out.write(float4(mix(bgc, fgc, alpha), 1.0), g);
}

kernel void mbTile(texture2d<float> vel [[texture(0)]], texture2d<float, access::write> tile [[texture(1)]],
                   constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= tile.get_width() || g.y >= tile.get_height()) return;
    float2 size = float2(vel.get_width(), vel.get_height());
    float2 best = 0.0;
    for (uint y = 0; y < 16; y++)
        for (uint x = 0; x < 16; x++) {
            uint2 q = min(g * 16 + uint2(x, y), uint2(size) - 1);
            float2 v = vel.read(q).xy * size * p.x;
            if (dot(v, v) > dot(best, best)) best = v;
        }
    tile.write(float4(best, 0.0, 0.0), g);
}

kernel void mbNeighbor(texture2d<float> tile [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],
                       uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float2 best = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            int2 q = clamp(int2(g) + int2(x, y), int2(0), int2(w - 1, h - 1));
            float2 v = tile.read(uint2(q)).xy;
            if (dot(v, v) > dot(best, best)) best = v;
        }
    out.write(float4(best, 0.0, 0.0), g);
}

kernel void mbGather(texture2d<float> cur [[texture(0)]], texture2d<float> depth [[texture(1)]],
                     texture2d<float> vel [[texture(2)]], texture2d<float> nb [[texture(3)]],
                     texture2d<float, access::write> out [[texture(4)]], constant float4 &p [[buffer(0)]],
                     uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float2 size = float2(w, h);
    float3 c = cur.read(g).rgb;
    float2 vn = nb.read(g / 16).xy;
    float ln = length(vn);
    if (ln < 0.75) {
        out.write(float4(c, 1.0), g);
        return;
    }
    if (ln > p.y) vn *= p.y / ln;
    float z0 = depth.read(g).r;
    float2 v0 = vel.read(g).xy * size * p.x;
    float l0 = max(length(v0), 0.5);
    Rng rng = rngAt(g, uint(p.z), 3u);
    float jit = rng.next() - 0.5;
    const int N = 14;
    float3 sum = c / l0;
    float ws = 1.0 / l0;
    for (int i = 0; i < N; i++) {
        float t = mix(-0.5, 0.5, (float(i) + 0.5 + jit) / N);
        float2 q = float2(g) + 0.5 + vn * t;
        if (any(q < 0.0) || any(q >= size)) continue;
        uint2 qi = uint2(q);
        float zs = depth.read(qi).r;
        float ls = max(length(vel.read(qi).xy * size * p.x), 0.5);
        float d = length(vn * t);
        float fore = saturate(1.0 - (zs - z0) * 400.0);
        float back = saturate(1.0 + (zs - z0) * 400.0);
        float wgt = fore * saturate(1.0 - d / ls + 0.5) / ls + back * saturate(1.0 - d / l0 + 0.5) / l0;
        sum += cur.read(qi).rgb * wgt;
        ws += wgt;
    }
    out.write(float4(sum / ws, 1.0), g);
}

kernel void sensorNoise(texture2d<float> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                        constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    float3 c = max(src.read(g).rgb, 0.0);
    Rng rng = rngAt(g, uint(p.z) * 7919u + uint(p.w), 41u);
    float3 n;
    for (int k = 0; k < 3; k++) {
        float2 u = rng.next2();
        n[k] = sqrt(-2.0 * log(max(u.x, 1e-7))) * cos(2.0 * PI * u.y);
    }
    float3 sigma = sqrt(p.x * c + p.y * p.y);
    dst.write(float4(max(c + n * sigma, 0.0), 1.0), g);
}

kernel void bloomDown(texture2d<float> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                      constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (g.x >= w || g.y >= h) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = (float2(g) + 0.5) / float2(w, h);
    float2 t = 1.0 / float2(src.get_width(), src.get_height());
    float3 a = src.sample(s, uv + t * float2(-2, -2)).rgb, b = src.sample(s, uv + t * float2(0, -2)).rgb;
    float3 c = src.sample(s, uv + t * float2(2, -2)).rgb, d = src.sample(s, uv + t * float2(-2, 0)).rgb;
    float3 e = src.sample(s, uv).rgb, ff = src.sample(s, uv + t * float2(2, 0)).rgb;
    float3 gg = src.sample(s, uv + t * float2(-2, 2)).rgb, hh = src.sample(s, uv + t * float2(0, 2)).rgb;
    float3 i = src.sample(s, uv + t * float2(2, 2)).rgb, j = src.sample(s, uv + t * float2(-1, -1)).rgb;
    float3 k = src.sample(s, uv + t * float2(1, -1)).rgb, l = src.sample(s, uv + t * float2(-1, 1)).rgb;
    float3 m = src.sample(s, uv + t * float2(1, 1)).rgb;
    float3 r;
    if (p.x > 0.5) {
        float3 g0 = (a + b + d + e) * 0.25, g1 = (b + c + e + ff) * 0.25, g2 = (d + e + gg + hh) * 0.25;
        float3 g3 = (e + ff + hh + i) * 0.25, g4 = (j + k + l + m) * 0.25;
        float w0 = 1.0 / (1.0 + luminance(g0)), w1 = 1.0 / (1.0 + luminance(g1)), w2 = 1.0 / (1.0 + luminance(g2));
        float w3 = 1.0 / (1.0 + luminance(g3)), w4 = 1.0 / (1.0 + luminance(g4));
        r = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5) /
            (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
        r = min(r, 2000.0);
    } else {
        r = e * 0.125 + (a + c + gg + i) * 0.03125 + (b + d + ff + hh) * 0.0625 + (j + k + l + m) * 0.125;
    }
    dst.write(float4(r, 1.0), g);
}

kernel void bloomUp(texture2d<float> low [[texture(0)]], texture2d<float, access::read_write> dst [[texture(1)]],
                    constant float4 &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (g.x >= w || g.y >= h) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 uv = (float2(g) + 0.5) / float2(w, h);
    float2 t = 1.0 / float2(low.get_width(), low.get_height());
    float3 r = low.sample(s, uv).rgb * 4.0;
    r += (low.sample(s, uv + float2(t.x, 0)).rgb + low.sample(s, uv - float2(t.x, 0)).rgb +
          low.sample(s, uv + float2(0, t.y)).rgb + low.sample(s, uv - float2(0, t.y)).rgb) * 2.0;
    r += low.sample(s, uv + t).rgb + low.sample(s, uv - t).rgb + low.sample(s, uv + float2(t.x, -t.y)).rgb +
         low.sample(s, uv + float2(-t.x, t.y)).rgb;
    dst.write(float4(dst.read(g).rgb + r / 16.0 * p.x, 1.0), g);
}

kernel void exposureReduce(texture2d<float> hdr [[texture(0)]], device float *state [[buffer(0)]],
                           constant float4 &p [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float accL[256];
    threadgroup float accW[256];
    float sl = 0.0, sw = 0.0;
    float2 size = float2(hdr.get_width(), hdr.get_height());
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    for (uint i = tid; i < 64 * 36; i += 256) {
        float2 uv = (float2(i % 64, i / 64) + 0.5) / float2(64, 36);
        float l = luminance(hdr.sample(s, uv).rgb);
        float2 d = uv - 0.5;
        float wgt = exp(-dot(d, d) * 6.0);
        sl += log2(max(l, 1e-4)) * wgt;
        sw += wgt;
    }
    accL[tid] = sl;
    accW[tid] = sw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            accL[tid] += accL[tid + st];
            accW[tid] += accW[tid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float avg = accL[0] / max(accW[0], 1e-6);
        float target = log2(0.18) - clamp(avg, -10.0, 14.0);
        float cur = state[0];
        state[0] = p.x > 0.5 ? target : mix(cur, target, p.y);
    }
}

fragment float4 fsTonemapHq(FsOut in [[stage_in]], texture2d<float> hdr [[texture(0)]],
                            texture2d<float> bloom [[texture(1)]], constant float4 *p [[buffer(0)]],
                            device const float *expo [[buffer(1)]]) {
    uint2 at = uint2(in.pos.xy);
    uint w = hdr.get_width(), h = hdr.get_height();
    float3 c = hdr.read(at).rgb;
    float sharp = p[1].w;
    if (sharp > 0.0) {
        float3 n4 = hdr.read(uint2(min(at.x + 1, w - 1), at.y)).rgb + hdr.read(uint2(max(int(at.x) - 1, 0), at.y)).rgb +
                    hdr.read(uint2(at.x, min(at.y + 1, h - 1))).rgb + hdr.read(uint2(at.x, max(int(at.y) - 1, 0))).rgb;
        float3 sh = c + (c - n4 * 0.25) * sharp;
        c = max(mix(c, sh, saturate(1.0 - luminance(c) * 0.1)), 0.0);
    }
    float2 uv = (in.pos.xy) / float2(w, h);
    if (p[0].z > 0.0) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        c = mix(c, bloom.sample(s, uv).rgb, p[0].z);
    }
    float ev = p[0].x * exp2(p[0].y);
    if (p[1].x > 0.5) ev *= exp2(expo[0]);
    c *= ev;
    if (p[0].w > 0.0) {
        float2 d = uv - 0.5;
        d.x *= float(w) / float(h);
        c *= mix(1.0, smoothstep(1.2, 0.2, length(d)), p[0].w);
    }
    int tm = int(p[1].y);
    float3 o = tm == 0 ? aces3(c) : agx(c, tm == 2 ? 1 : 0);
    uint hsh = pcgHash(at.x * 1973u + at.y * 9277u + uint(p[1].z) * 26699u);
    float n = float(hsh & 0xFFFFu) / 65535.0 - 0.5;
    float grain = p[2].x;
    if (grain > 0.0) o *= 1.0 + n * grain * 2.0 / (1.0 + 4.0 * luminance(o));
    o += n / 255.0 * 0.8 * sqrt(max(o, 1e-4)) * 2.0 / 16.0;
    return float4(saturate(o), 1.0);
}
