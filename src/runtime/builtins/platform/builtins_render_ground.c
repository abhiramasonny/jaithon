// __prim__.render_terrain_* and render_grass_mesh: rolling-hill heightfields and dense grass blade fields generated in C
// and uploaded as std.render meshes; the height query is portable so scene code can place things on the ground anywhere.

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "vm/gc.h"

#define TERRAIN_FLOATS 9
#define GRASS_FLOATS 10

typedef struct {
    double size, height, scale, flatRadius, flatBlend, cx, cy;
    int resolution;
    uint32_t seed;
} Terrain;

typedef struct {
    double radius, nearRadius, nearDensity, farDensity, bladeHeight, bladeWidth, cx, cy, patchiness;
    uint32_t seed;
} Grass;

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static double hash2(int64_t x, int64_t y, uint32_t seed) {
    uint32_t h = mix32((uint32_t)x * 1973u ^ mix32((uint32_t)y * 9277u ^ mix32(seed * 26699u + 17u)));
    return (double)(h >> 8) / 16777216.0;
}

static double smooth01(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

static double vnoise(double x, double y, uint32_t seed) {
    double fx = floor(x), fy = floor(y);
    int64_t ix = (int64_t)fx, iy = (int64_t)fy;
    double ux = smooth01(x - fx), uy = smooth01(y - fy);
    double a = hash2(ix, iy, seed), b = hash2(ix + 1, iy, seed);
    double c = hash2(ix, iy + 1, seed), d = hash2(ix + 1, iy + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

static double smoothstep(double a, double b, double x) {
    double t = (x - a) / (b - a);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    return t * t * (3.0 - 2.0 * t);
}

static double terrainHeight(const Terrain *t, double x, double y) {
    if (t->height == 0.0) return 0.0;
    double n = 0, amp = 1, norm = 0, freq = 1.0 / (t->scale > 0 ? t->scale : 50.0);
    for (int o = 0; o < 5; o++) {
        n += amp * (vnoise(x * freq + 13.1 * o, y * freq - 7.7 * o, t->seed + (uint32_t)o) * 2.0 - 1.0);
        norm += amp;
        amp *= 0.45;
        freq *= 2.07;
    }
    double d = hypot(x - t->cx, y - t->cy);
    return t->height * (n / norm) * smoothstep(t->flatRadius, t->flatRadius + t->flatBlend, d);
}

static bool terrainArg(Value v, int index, const char *fnName, Terrain *t) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return false;
    if (list->count != TERRAIN_FLOATS)
        return jaiThrow(vm.cValueError, "%s(): the terrain record holds %d numbers", fnName, TERRAIN_FLOATS);
    double f[TERRAIN_FLOATS];
    for (int i = 0; i < TERRAIN_FLOATS; i++) {
        Value x = jaiListGet(list, i);
        if (IS_INT(x)) f[i] = (double)AS_INT(x);
        else if (IS_FLOAT(x)) f[i] = AS_FLOAT(x);
        else return jaiThrow(vm.cTypeError, "%s(): terrain item %d is not a number", fnName, i);
    }
    t->size = f[0];
    t->resolution = (int)f[1];
    t->seed = (uint32_t)f[2];
    t->height = f[3];
    t->scale = f[4];
    t->flatRadius = f[5];
    t->flatBlend = f[6] > 0 ? f[6] : 1.0;
    t->cx = f[7];
    t->cy = f[8];
    if (!(t->size > 0) || t->resolution < 2 || t->resolution > 4096)
        return jaiThrow(vm.cValueError, "%s(): terrain size must be positive and resolution 2 to 4096", fnName);
    return true;
}

static bool meshResult(float *v, uint32_t vcount, uint32_t *idx, uint32_t icount, const char *fnName, Value *out) {
    void *mesh = jaiRenderMeshNew(v, vcount, idx, icount, 0);
    free(v);
    free(idx);
    if (mesh == NULL) return jaiThrow(vm.cRuntimeError, "%s(): %s", fnName, jaiRenderError());
    Value pair[2] = {INT_VAL(jaiHandleAdd(HANDLE_RENDER_MESH, mesh)), INT_VAL((int64_t)icount / 3)};
    *out = OBJ_VAL(jaiTupleNew(pair, 2));
    return true;
}

static bool nRenderTerrainHeight(int argc, Value *args, Value *out) {
    (void)argc;
    Terrain t;
    double x, y;
    if (!terrainArg(args[0], 1, "render_terrain_height", &t)) return false;
    if (!jaiArgNumber(args[1], 2, "render_terrain_height", &x) || !jaiArgNumber(args[2], 3, "render_terrain_height", &y))
        return false;
    *out = FLOAT_VAL(terrainHeight(&t, x, y));
    return true;
}

static bool nRenderTerrainMesh(int argc, Value *args, Value *out) {
    (void)argc;
    if (!jaiRenderAvailable())
        return jaiThrow(vm.cRuntimeError, "render_terrain_mesh(): rendering needs a Metal GPU, which this machine does not have");
    Terrain t;
    if (!terrainArg(args[0], 1, "render_terrain_mesh", &t)) return false;
    int n = t.resolution;
    size_t vcount = (size_t)n * (size_t)n;
    float *v = malloc(vcount * 8 * sizeof(float));
    uint32_t *idx = malloc((size_t)(n - 1) * (size_t)(n - 1) * 6 * sizeof(uint32_t));
    if (v == NULL || idx == NULL) {
        free(v);
        free(idx);
        return jaiThrow(vm.cRuntimeError, "render_terrain_mesh(): out of memory");
    }
    double step = t.size / (n - 1), e = step * 0.5;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            double x = t.cx - t.size / 2 + i * step, y = t.cy - t.size / 2 + j * step;
            double h = terrainHeight(&t, x, y);
            double dx = (terrainHeight(&t, x + e, y) - terrainHeight(&t, x - e, y)) / (2 * e);
            double dy = (terrainHeight(&t, x, y + e) - terrainHeight(&t, x, y - e)) / (2 * e);
            double l = sqrt(dx * dx + dy * dy + 1.0);
            float *p = v + ((size_t)j * n + i) * 8;
            p[0] = (float)x;
            p[1] = (float)y;
            p[2] = (float)h;
            p[3] = (float)(-dx / l);
            p[4] = (float)(-dy / l);
            p[5] = (float)(1.0 / l);
            p[6] = (float)x;
            p[7] = (float)-y;
        }
    }
    uint32_t k = 0;
    for (int j = 0; j < n - 1; j++) {
        for (int i = 0; i < n - 1; i++) {
            uint32_t a = (uint32_t)(j * n + i), b = a + 1, c = a + (uint32_t)n, d = c + 1;
            idx[k++] = a;
            idx[k++] = b;
            idx[k++] = d;
            idx[k++] = a;
            idx[k++] = d;
            idx[k++] = c;
        }
    }
    return meshResult(v, (uint32_t)vcount, idx, k, "render_terrain_mesh", out);
}

typedef struct {
    float *v;
    uint32_t *idx;
    size_t vcount, icount, vcap, icap;
} Builder;

static bool reserve(Builder *b, size_t verts, size_t indices) {
    if (b->vcount + verts > b->vcap) {
        size_t cap = b->vcap ? b->vcap * 2 : 65536;
        while (cap < b->vcount + verts) cap *= 2;
        float *nv = realloc(b->v, cap * 8 * sizeof(float));
        if (nv == NULL) return false;
        b->v = nv;
        b->vcap = cap;
    }
    if (b->icount + indices > b->icap) {
        size_t cap = b->icap ? b->icap * 2 : 131072;
        while (cap < b->icount + indices) cap *= 2;
        uint32_t *ni = realloc(b->idx, cap * sizeof(uint32_t));
        if (ni == NULL) return false;
        b->idx = ni;
        b->icap = cap;
    }
    return true;
}

static void vertex(Builder *b, const double *p, const double *n, double u, double vv) {
    float *o = b->v + b->vcount * 8;
    for (int k = 0; k < 3; k++) {
        o[k] = (float)p[k];
        o[3 + k] = (float)n[k];
    }
    o[6] = (float)u;
    o[7] = (float)vv;
    b->vcount++;
}

static bool blade(Builder *b, const Terrain *t, double x, double y, double h, double w, double facing, double lean,
                  double variant, int segs) {
    if (!reserve(b, 7, 15)) return false;
    double z = terrainHeight(t, x, y);
    double sx = cos(facing), sy = sin(facing);
    double bx = cos(facing + 1.5707963 + (lean - 0.5) * 0.9), by = sin(facing + 1.5707963 + (lean - 0.5) * 0.9);
    double bend = 0.15 + 0.55 * lean;
    uint32_t base = (uint32_t)b->vcount;
    for (int r = 0; r <= segs; r++) {
        double s = r / (double)segs;
        double c[3] = {x + bx * bend * h * s * s, y + by * bend * h * s * s, z + h * (s - 0.25 * bend * s * s)};
        double tx = bx * 2 * bend * h * s, ty = by * 2 * bend * h * s, tz = h * (1 - 0.5 * bend * s);
        double nx = sy * tz, ny = -sx * tz, nz = sx * ty - sy * tx;
        double nl = sqrt(nx * nx + ny * ny + nz * nz);
        double nrm[3] = {nx / nl * 0.6, ny / nl * 0.6, nz / nl * 0.6 + 0.4};
        double ql = sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        for (int k = 0; k < 3; k++) nrm[k] /= ql;
        if (r == segs) {
            vertex(b, c, nrm, variant, 1.0);
            break;
        }
        double half = 0.5 * w * pow(1.0 - s, 0.7);
        double l[3] = {c[0] - sx * half, c[1] - sy * half, c[2]}, rr[3] = {c[0] + sx * half, c[1] + sy * half, c[2]};
        vertex(b, l, nrm, variant, s);
        vertex(b, rr, nrm, variant, s);
    }
    uint32_t *o = b->idx + b->icount;
    for (int r = 0; r < segs - 1; r++) {
        uint32_t a = base + (uint32_t)(r * 2);
        o[0] = a;
        o[1] = a + 1;
        o[2] = a + 3;
        o[3] = a;
        o[4] = a + 3;
        o[5] = a + 2;
        o += 6;
    }
    uint32_t tip = base + (uint32_t)(2 * segs);
    o[0] = tip - 2;
    o[1] = tip - 1;
    o[2] = tip;
    b->icount += (size_t)(6 * (segs - 1) + 3);
    return true;
}

static bool excluded(const double *ex, int count, double x, double y) {
    for (int i = 0; i < count; i++) {
        double dx = x - ex[i * 3], dy = y - ex[i * 3 + 1];
        if (dx * dx + dy * dy < ex[i * 3 + 2] * ex[i * 3 + 2]) return true;
    }
    return false;
}

static bool scatter(Builder *b, const Terrain *t, const Grass *g, const double *ex, int exCount, double rIn, double rOut,
                    double density, double widthScale, uint32_t salt, int segs) {
    double s = 1.0 / sqrt(density);
    int64_t lo = (int64_t)floor(-rOut / s) - 1, hi = (int64_t)ceil(rOut / s) + 1;
    for (int64_t j = lo; j <= hi; j++) {
        for (int64_t i = lo; i <= hi; i++) {
            uint32_t sd = g->seed * 7919u + salt;
            double x = g->cx + (i + hash2(i, j, sd)) * s, y = g->cy + (j + hash2(i, j, sd + 1u)) * s;
            double d = hypot(x - g->cx, y - g->cy);
            if (d < rIn || d >= rOut || excluded(ex, exCount, x, y)) continue;
            double patch = 0.65 * vnoise(x / 2.7, y / 2.7, g->seed + 3u) + 0.35 * vnoise(x / 0.6, y / 0.6, g->seed + 5u);
            double keep = 1.0 - g->patchiness * (1.0 - smoothstep(0.2, 0.62, patch));
            if (hash2(i, j, sd + 2u) > keep) continue;
            double fade = 1.0 - smoothstep(0.72 * g->radius, g->radius, d);
            double h = g->bladeHeight * (0.55 + 0.9 * hash2(i, j, sd + 3u)) * (0.7 + 0.6 * patch) * fade;
            if (h < 0.01) continue;
            double w = g->bladeWidth * widthScale * (0.7 + 0.6 * hash2(i, j, sd + 4u));
            double hue = vnoise(x / 5.5, y / 5.5, g->seed + 9u) * 1.5 - 0.25 + (hash2(i, j, sd + 7u) - 0.5) * 0.45;
            hue = hue < 0 ? 0 : hue > 0.999 ? 0.999 : hue;
            if (!blade(b, t, x, y, h, w, hash2(i, j, sd + 5u) * 6.2831853, hash2(i, j, sd + 6u),
                       (floor(hue * 8.0) + 0.5) / 8.0, segs))
                return false;
        }
    }
    return true;
}

static bool nRenderGrassMesh(int argc, Value *args, Value *out) {
    (void)argc;
    if (!jaiRenderAvailable())
        return jaiThrow(vm.cRuntimeError, "render_grass_mesh(): rendering needs a Metal GPU, which this machine does not have");
    Terrain t;
    if (!terrainArg(args[0], 1, "render_grass_mesh", &t)) return false;
    ObjList *gl, *el;
    if (!jaiArgList(args[1], 2, "render_grass_mesh", &gl) || !jaiArgList(args[2], 3, "render_grass_mesh", &el))
        return false;
    if (gl->count != GRASS_FLOATS || el->count % 3 != 0)
        return jaiThrow(vm.cValueError, "render_grass_mesh(): expected %d grass numbers and x, y, r exclusion triples",
                        GRASS_FLOATS);
    double f[GRASS_FLOATS];
    for (int i = 0; i < GRASS_FLOATS; i++) {
        Value x = jaiListGet(gl, i);
        f[i] = IS_INT(x) ? (double)AS_INT(x) : IS_FLOAT(x) ? AS_FLOAT(x) : 0.0;
    }
    Grass g = {f[0], f[1], f[2], f[3], f[4], f[5], f[7], f[8], f[9], (uint32_t)f[6]};
    if (!(g.radius > 0) || !(g.nearDensity > 0) || !(g.farDensity > 0) || g.nearDensity * g.radius * g.radius > 4e7)
        return jaiThrow(vm.cValueError, "render_grass_mesh(): radius and densities must be positive and the field under 40M blades");
    double *ex = malloc(sizeof(double) * (size_t)(el->count ? el->count : 1));
    if (ex == NULL) return jaiThrow(vm.cRuntimeError, "render_grass_mesh(): out of memory");
    for (int i = 0; i < el->count; i++) {
        Value x = jaiListGet(el, i);
        ex[i] = IS_INT(x) ? (double)AS_INT(x) : IS_FLOAT(x) ? AS_FLOAT(x) : 0.0;
    }
    Builder b = {0};
    double near = g.nearRadius < g.radius ? g.nearRadius : g.radius;
    bool ok = scatter(&b, &t, &g, ex, el->count / 3, 0.0, near, g.nearDensity, 1.0, 11u, near > 3.0 ? 2 : 3) &&
              scatter(&b, &t, &g, ex, el->count / 3, near, g.radius, g.farDensity,
                      sqrt(g.nearDensity / g.farDensity) * 0.5, 23u, 2);
    free(ex);
    if (!ok || b.vcount == 0) {
        free(b.v);
        free(b.idx);
        if (!ok) return jaiThrow(vm.cRuntimeError, "render_grass_mesh(): out of memory");
        return jaiThrow(vm.cValueError, "render_grass_mesh(): no blades were placed");
    }
    return meshResult(b.v, (uint32_t)b.vcount, b.idx, (uint32_t)b.icount, "render_grass_mesh", out);
}

void jaiRegisterRenderGroundPrimitives(void) {
    jaiDefineNative("__prim__.render_terrain_height", nRenderTerrainHeight, 3, 3);
    jaiDefineNative("__prim__.render_terrain_mesh", nRenderTerrainMesh, 1, 1);
    jaiDefineNative("__prim__.render_grass_mesh", nRenderGrassMesh, 3, 3);
}
