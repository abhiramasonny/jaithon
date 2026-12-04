// Environment baking (radiance cube, GGX prefilter, SH irradiance, BRDF table, lat-long sampling table)
// and the GPU generator for procedural PBR surface textures.

kernel void envBake(texturecube<float, access::write> out [[texture(0)]], texture2d<float> map [[texture(1)]],
                    constant EnvP &e [[buffer(0)]], constant uint4 &u [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint size = u.x;
    if (g.x >= size || g.y >= size) return;
    float3 d = cubeDir(g.z, (float2(g.xy) + 0.5) / float(size));
    float3 c;
    if (u.y != 0) {
        constexpr sampler s(filter::linear, address::repeat, mip_filter::none);
        c = map.sample(s, dirToEquirect(d, e.p.z), level(0.0)).rgb;
    } else {
        c = proceduralEnv(d, e);
    }
    out.write(float4(min(c * e.p.y, 60000.0), 1.0), g.xy, g.z);
}

kernel void envPrefilter(texturecube<float> src [[texture(0)]], texturecube<float, access::write> dst [[texture(1)]],
                         constant float4 &q [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
    uint size = uint(q.w);
    if (g.x >= size || g.y >= size) return;
    float3 n = cubeDir(g.z, (float2(g.xy) + 0.5) / float(size));
    float a = max(q.x * q.x, 1e-3);
    constexpr sampler s(filter::linear, mip_filter::linear);
    if (q.x < 0.02) {
        dst.write(float4(src.sample(s, n, level(0.0)).rgb, 1.0), g.xy, g.z);
        return;
    }
    float3 t, b;
    basisOf(n, t, b);
    uint count = uint(q.z);
    float3 sum = 0.0;
    float wsum = 0.0;
    float texelSolid = 4.0 * PI / (6.0 * q.y * q.y);
    for (uint i = 0; i < count; i++) {
        float2 xi = float2(float(i) / float(count), float(reverse_bits(i)) * 2.3283064365386963e-10);
        float3 hl = sampleVndf(float3(0, 0, 1), a, xi);
        float3 h = t * hl.x + b * hl.y + n * hl.z;
        float3 l = reflect(-n, h);
        float nol = dot(n, l);
        if (nol <= 0.0) continue;
        float noh = saturate(hl.z);
        float pdf = ggxD(noh, a) * 0.25;
        float sampleSolid = 1.0 / (float(count) * pdf + 1e-6);
        float mip = max(0.5 * log2(sampleSolid / texelSolid) + 1.0, 0.0);
        sum += min(src.sample(s, l, level(mip)).rgb, 2000.0) * nol;
        wsum += nol;
    }
    dst.write(float4(sum / max(wsum, 1e-6), 1.0), g.xy, g.z);
}

kernel void envSH(texturecube<float> src [[texture(0)]], device float4 *out [[buffer(0)]],
                  constant uint4 &u [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 acc[128][9];
    float3 c[9];
    for (int k = 0; k < 9; k++) c[k] = 0.0;
    uint size = u.x;
    float lvl = float(u.y);
    constexpr sampler s(filter::linear, mip_filter::nearest);
    uint total = 6 * size * size;
    for (uint i = tid; i < total; i += 128) {
        uint face = i / (size * size), r = i % (size * size);
        float2 uv = (float2(r % size, r / size) + 0.5) / float(size);
        float3 d = cubeDir(face, uv);
        float2 p = uv * 2.0 - 1.0;
        float tmp = 1.0 + dot(p, p);
        float w = (4.0 / float(size * size)) / (tmp * sqrt(tmp));
        float3 L = min(src.sample(s, d, level(lvl)).rgb, 5000.0) * w;
        c[0] += L * 0.282095;
        c[1] += L * 0.488603 * d.y;
        c[2] += L * 0.488603 * d.z;
        c[3] += L * 0.488603 * d.x;
        c[4] += L * 1.092548 * d.x * d.y;
        c[5] += L * 1.092548 * d.y * d.z;
        c[6] += L * 0.315392 * (3.0 * d.z * d.z - 1.0);
        c[7] += L * 1.092548 * d.x * d.z;
        c[8] += L * 0.546274 * (d.x * d.x - d.y * d.y);
    }
    for (int k = 0; k < 9; k++) acc[tid][k] = c[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride)
            for (int k = 0; k < 9; k++) acc[tid][k] += acc[tid + stride][k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 9) out[tid] = float4(acc[0][tid] / PI, 0.0);
}

kernel void envIrradiance(texturecube<float> src [[texture(0)]], texturecube<float, access::write> dst [[texture(1)]],
                          constant uint4 &u [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
    uint size = dst.get_width();
    if (g.x >= size || g.y >= size) return;
    float3 n = cubeDir(g.z, (float2(g.xy) + 0.5) / float(size));
    uint ss = u.x;
    float lvl = float(u.y);
    constexpr sampler s(filter::linear, mip_filter::nearest);
    float3 sum = 0.0;
    for (uint face = 0; face < 6; face++)
        for (uint y = 0; y < ss; y++)
            for (uint x = 0; x < ss; x++) {
                float2 uv = (float2(x, y) + 0.5) / float(ss);
                float3 d = cubeDir(face, uv);
                float c = dot(d, n);
                if (c <= 0.0) continue;
                float2 p = uv * 2.0 - 1.0;
                float tmp = 1.0 + dot(p, p);
                float w = (4.0 / float(ss * ss)) / (tmp * sqrt(tmp));
                sum += min(src.sample(s, d, level(lvl)).rgb, 5000.0) * (c * w);
            }
    dst.write(float4(sum / PI, 1.0), g.xy, g.z);
}

kernel void brdfLut(texture2d<float, access::write> out [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (g.x >= n || g.y >= n) return;
    float nov = max((float(g.x) + 0.5) / float(n), 1e-3);
    float rough = (float(g.y) + 0.5) / float(n);
    float a = rough * rough;
    float3 v = float3(sqrt(1.0 - nov * nov), 0.0, nov);
    float A = 0.0, B = 0.0;
    const uint N = 512;
    for (uint i = 0; i < N; i++) {
        float2 xi = float2(float(i) / float(N), float(reverse_bits(i)) * 2.3283064365386963e-10);
        float3 h = sampleVndf(v, a, xi);
        float3 l = reflect(-v, h);
        float nol = saturate(l.z);
        if (nol <= 0.0) continue;
        float voh = saturate(dot(v, h));
        float gv = smithG1(nol, a);
        float fc = pow(1.0 - voh, 5.0);
        A += (1.0 - fc) * gv;
        B += fc * gv;
    }
    out.write(float4(A / N, B / N, 0.0, 1.0), g);
}

kernel void envLatLong(texturecube<float> cube [[texture(0)]], texture2d<float> map [[texture(1)]],
                       texture2d<float, access::write> out [[texture(2)]], device float *weight [[buffer(0)]],
                       constant EnvP &e [[buffer(1)]], constant uint4 &u [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (g.x >= w || g.y >= h) return;
    float2 uv = (float2(g) + 0.5) / float2(w, h);
    float3 d = equirectToDir(uv, e.p.z);
    float3 c;
    constexpr sampler s(filter::linear, address::repeat, mip_filter::linear);
    if (u.y != 0) c = map.sample(s, uv, level(0.0)).rgb * e.p.y;
    else c = cube.sample(s, d, level(0.0)).rgb;
    c = min(c, 60000.0);
    out.write(float4(c, 1.0), g);
    weight[g.y * w + g.x] = (luminance(c) + 1e-4) * sin(uv.y * PI);
}

kernel void envCdfRows(device float *weight [[buffer(0)]], device float *rowSum [[buffer(1)]],
                       constant uint4 &u [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint w = u.x;
    if (row >= u.y) return;
    device float *p = weight + row * w;
    float acc = 0.0;
    for (uint i = 0; i < w; i++) {
        acc += p[i];
        p[i] = acc;
    }
    rowSum[row] = acc;
    float inv = acc > 0.0 ? 1.0 / acc : 0.0;
    for (uint i = 0; i < w; i++) p[i] *= inv;
}

kernel void envCdfMarginal(device float *rowSum [[buffer(0)]], constant uint4 &u [[buffer(1)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float acc = 0.0;
    for (uint i = 0; i < u.y; i++) {
        acc += rowSum[i];
        rowSum[i] = acc;
    }
    float inv = acc > 0.0 ? 1.0 / acc : 0.0;
    for (uint i = 0; i < u.y; i++) rowSum[i] *= inv;
    rowSum[u.y] = acc;
}

static float hashP(int2 p, int period, uint seed) {
    p = ((p % period) + period) % period;
    return float(pcgHash(uint(p.x) * 1973u + uint(p.y) * 9277u + seed * 26699u) & 0xFFFFFFu) / 16777215.0;
}

static float vnoise(float2 x, int period, uint seed) {
    float2 i = floor(x), f = fract(x);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    int2 ii = int2(i);
    float a = hashP(ii, period, seed), b = hashP(ii + int2(1, 0), period, seed);
    float c = hashP(ii + int2(0, 1), period, seed), d = hashP(ii + int2(1, 1), period, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

static float fbm(float2 uv, int base, int oct, uint seed) {
    float s = 0.0, amp = 0.5;
    int p = base;
    for (int i = 0; i < oct; i++) {
        s += amp * vnoise(uv * float(p), p, seed + uint(i) * 31u);
        p *= 2;
        amp *= 0.5;
    }
    return s;
}

static float cellDist(float2 uv, int period, uint seed) {
    float2 x = uv * float(period);
    float2 i = floor(x);
    float best = 9.0;
    for (int y = -1; y <= 1; y++)
        for (int k = -1; k <= 1; k++) {
            int2 c = int2(i) + int2(k, y);
            float2 o = float2(hashP(c, period, seed), hashP(c, period, seed + 7u));
            best = min(best, length(float2(c) + o - x));
        }
    return best;
}

struct Surf { float3 albedo; float h; float rough; float metal; float ao; };

static Surf surfaceAt(int kind, float2 uv, uint seed) {
    Surf s;
    s.metal = 0.0;
    s.ao = 1.0;
    if (kind == 0) {
        float macro = fbm(uv, 4, 4, seed);
        float mid = fbm(uv, 32, 3, seed + 3u);
        float blades = fbm(uv * float2(1.0, 0.35), 256, 3, seed + 9u);
        float dry = smoothstep(0.45, 0.75, macro + 0.3 * (mid - 0.5));
        float3 green = mix(float3(0.035, 0.075, 0.018), float3(0.085, 0.13, 0.03), blades);
        float3 straw = mix(float3(0.16, 0.14, 0.06), float3(0.26, 0.22, 0.1), blades);
        s.albedo = mix(green, straw, dry * 0.6) * (0.75 + 0.5 * mid);
        float gap = smoothstep(0.25, 0.05, blades);
        s.albedo = mix(s.albedo, float3(0.05, 0.04, 0.025), gap * 0.6);
        s.h = blades * 0.7 + mid * 0.3;
        s.rough = 0.82 + 0.12 * (1.0 - blades);
        s.ao = 0.6 + 0.4 * blades;
    } else if (kind == 1) {
        float n = fbm(uv, 16, 5, seed);
        float grain = fbm(uv, 512, 2, seed + 5u);
        float stones = smoothstep(0.78, 0.9, fbm(uv, 256, 2, seed + 11u));
        float patchy = fbm(uv, 4, 3, seed + 17u);
        s.albedo = float3(0.045, 0.044, 0.042) * (0.7 + 0.6 * n) * (0.85 + 0.3 * patchy);
        s.albedo = mix(s.albedo, float3(0.22, 0.21, 0.2), stones * 0.7);
        s.h = grain * 0.6 + stones * 0.4 + n * 0.2;
        s.rough = mix(0.88, 0.62, stones) - 0.1 * smoothstep(0.6, 0.8, patchy);
        s.ao = 0.7 + 0.3 * grain;
    } else if (kind == 2) {
        float n = fbm(uv, 8, 5, seed);
        float fine = fbm(uv, 256, 3, seed + 3u);
        float stain = smoothstep(0.55, 0.8, fbm(uv, 4, 4, seed + 9u));
        float crack = 1.0 - smoothstep(0.0, 0.02, abs(fbm(uv, 6, 4, seed + 21u) - 0.5));
        s.albedo = float3(0.36, 0.35, 0.33) * (0.8 + 0.35 * n) * (1.0 - 0.3 * stain) * (1.0 - 0.6 * crack);
        s.h = fine * 0.5 + n * 0.3 - crack * 0.6;
        s.rough = 0.78 + 0.15 * fine - 0.25 * stain;
        s.ao = 1.0 - 0.5 * crack;
    } else if (kind == 3) {
        float n = fbm(uv, 8, 5, seed);
        float pebble = 1.0 - smoothstep(0.0, 0.25, cellDist(uv, 48, seed + 4u));
        float fine = fbm(uv, 256, 3, seed + 8u);
        s.albedo = mix(float3(0.12, 0.085, 0.055), float3(0.2, 0.16, 0.11), n) * (0.85 + 0.3 * fine);
        s.albedo = mix(s.albedo, float3(0.25, 0.23, 0.2), pebble * 0.5);
        s.h = fine * 0.4 + pebble * 0.6;
        s.rough = 0.9 - 0.2 * pebble;
        s.ao = 0.75 + 0.25 * fine;
    } else {
        float2 p = uv * 24.0;
        float2 cell = floor(p);
        float2 f = fract(p);
        bool horiz = (int(cell.x + cell.y * 2.0) & 3) < 2;
        float along = horiz ? f.x : f.y;
        float across = horiz ? f.y : f.x;
        float tow = sin(across * PI);
        float fib = fbm(uv * (horiz ? float2(1.0, 8.0) : float2(8.0, 1.0)), 64, 2, seed);
        s.albedo = float3(0.018, 0.019, 0.021) * (0.7 + 0.6 * tow) * (0.9 + 0.2 * fib);
        s.h = tow * 0.8 + along * 0.05 + fib * 0.1;
        s.rough = 0.32 + 0.1 * (1.0 - tow);
        s.ao = 0.75 + 0.25 * tow;
    }
    return s;
}

static float srgbOf(float c) { return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055; }

kernel void texGen(texture2d<float, access::write> albedo [[texture(0)]],
                   texture2d<float, access::write> normal [[texture(1)]],
                   texture2d<float, access::write> orm [[texture(2)]], constant uint4 &u [[buffer(0)]],
                   constant float4 &p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    uint n = u.x;
    if (g.x >= n || g.y >= n) return;
    int kind = int(u.y);
    uint seed = u.z;
    float2 uv = (float2(g) + 0.5) / float(n);
    float e = 1.0 / float(n);
    Surf s = surfaceAt(kind, uv, seed);
    float hx = surfaceAt(kind, uv + float2(e, 0), seed).h - surfaceAt(kind, uv - float2(e, 0), seed).h;
    float hy = surfaceAt(kind, uv + float2(0, e), seed).h - surfaceAt(kind, uv - float2(0, e), seed).h;
    float strength = p.x > 0.0 ? p.x : 2.0;
    float3 nn = normalize(float3(-hx * strength * float(n) / 512.0, hy * strength * float(n) / 512.0, 1.0));
    float3 a = saturate(s.albedo * (p.y > 0.0 ? p.y : 1.0));
    albedo.write(float4(srgbOf(a.r), srgbOf(a.g), srgbOf(a.b), 1.0), g);
    normal.write(float4(nn * 0.5 + 0.5, 1.0), g);
    orm.write(float4(saturate(s.ao), saturate(s.rough), saturate(s.metal), 1.0), g);
}
