// __prim__.render_terrain_* and render_grass_tile: rolling-hill heightfields and clumped grass, clover and weed tiles generated in C
// and uploaded as std.render meshes; the height query is portable so scene code can place things on the ground anywhere.

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "vm/gc.h"

#define TERRAIN_FLOATS 9
#define GRASS_FLOATS 17

typedef struct {
    double size, height, scale, flatRadius, flatBlend, cx, cy;
    int resolution;
    uint32_t seed;
} Terrain;

typedef struct {
    double x0, y0, x1, y1, density, height, heightVar, width, clumping, clumpSize, weeds, clover, dryness, edge,
        widthScale;
    int segs;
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

static void leaf(Builder *b, double x, double y, double z, double len, double w, double dir, double lift,
                 double variant) {
    double dx = cos(dir), dy = sin(dir), sx = -dy, sy = dx;
    double nrm[3] = {-dx * lift * 0.6, -dy * lift * 0.6, 1.0};
    double nl = sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + 1.0);
    for (int k = 0; k < 3; k++) nrm[k] /= nl;
    uint32_t base = (uint32_t)b->vcount;
    double p0[3] = {x, y, z};
    double mz = z + lift * len * 0.45;
    double m[3] = {x + dx * len * 0.5, y + dy * len * 0.5, mz};
    double l[3] = {m[0] - sx * w * 0.5, m[1] - sy * w * 0.5, mz}, r[3] = {m[0] + sx * w * 0.5, m[1] + sy * w * 0.5, mz};
    double tip[3] = {x + dx * len, y + dy * len, z + lift * len * 0.6};
    vertex(b, p0, nrm, variant, 0.15);
    vertex(b, l, nrm, variant, 0.55);
    vertex(b, r, nrm, variant, 0.55);
    vertex(b, tip, nrm, variant, 0.95);
    uint32_t *o = b->idx + b->icount;
    o[0] = base;
    o[1] = base + 2;
    o[2] = base + 1;
    o[3] = base + 1;
    o[4] = base + 2;
    o[5] = base + 3;
    b->icount += 6;
}

static double edgeDistance(const double *ex, int count, double x, double y) {
    double best = 1e30;
    for (int i = 0; i < count; i++) {
        const double *e = ex + i * 4;
        double d;
        if (e[3] <= 0.0) {
            d = hypot(x - e[0], y - e[1]) - e[2];
        } else {
            double qx = fabs(x - e[0]) - e[2], qy = fabs(y - e[1]) - e[3];
            double ox = qx > 0 ? qx : 0, oy = qy > 0 ? qy : 0;
            d = sqrt(ox * ox + oy * oy) + (qx > qy ? (qx < 0 ? qx : 0) : (qy < 0 ? qy : 0));
        }
        if (d < best) best = d;
    }
    return best;
}

static double clamp01(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

static bool tile(Builder *b, const Terrain *t, const Grass *g, const double *ex, int exCount) {
    double cs = g->clumpSize > 0.02 ? g->clumpSize : 0.25;
    int64_t i0 = (int64_t)floor(g->x0 / cs), i1 = (int64_t)floor(g->x1 / cs);
    int64_t j0 = (int64_t)floor(g->y0 / cs), j1 = (int64_t)floor(g->y1 / cs);
    double perClump = g->density * cs * cs;
    double spread = cs * (1.0 - 0.75 * g->clumping) * 0.6;
    uint32_t sd = g->seed * 7919u + 101u;
    for (int64_t j = j0; j <= j1; j++) {
        for (int64_t i = i0; i <= i1; i++) {
            double cx = (i + hash2(i, j, sd)) * cs, cy = (j + hash2(i, j, sd + 1u)) * cs;
            if (cx < g->x0 || cx >= g->x1 || cy < g->y0 || cy >= g->y1) continue;
            double edge = exCount > 0 ? edgeDistance(ex, exCount, cx, cy) : 1e30;
            if (edge < 0) continue;
            double near = g->edge > 0 ? smoothstep(0.0, 2.5 * g->edge, edge) : 1.0;
            if (hash2(i, j, sd + 2u) > 0.12 + 0.88 * near * near) continue;
            double patch = vnoise(cx / 3.1, cy / 3.1, g->seed + 3u);
            double dense = 1.0 - 0.6 * g->clumping * (1.0 - smoothstep(0.25, 0.65, patch));
            double ch = g->height * (1.0 + g->heightVar * (hash2(i, j, sd + 3u) * 2.0 - 1.0)) *
                        (0.85 + 0.3 * patch) * (0.35 + 0.65 * smoothstep(0.0, 1.5, edge / (g->edge > 0 ? g->edge : 1.0)));
            double worn = g->edge > 0 ? (1.0 - smoothstep(0.0, 2.0 * g->edge, edge)) : 0.0;
            double hueBase = clamp01(vnoise(cx / 5.5, cy / 5.5, g->seed + 9u) * 1.2 - 0.2 + g->dryness + 0.6 * worn);
            double kind = hash2(i, j, sd + 4u);
            if (kind < g->clover) {
                int n = 3 + (int)(hash2(i, j, sd + 5u) * 4.0);
                for (int k = 0; k < n; k++) {
                    double a = hash2(i, j, sd + 20u + (uint32_t)k) * 6.2831853;
                    double r = hash2(i, j, sd + 40u + (uint32_t)k) * cs * 0.35;
                    double x = cx + cos(a) * r, y = cy + sin(a) * r;
                    double z = terrainHeight(t, x, y) + 0.02 + 0.03 * hash2(i, j, sd + 60u + (uint32_t)k);
                    double len = 0.012 + 0.008 * hash2(i, j, sd + 80u + (uint32_t)k);
                    if (!reserve(b, 12, 18)) return false;
                    for (int f = 0; f < 3; f++) leaf(b, x, y, z, len, len * 0.9, a + f * 2.0943951, 0.15, 6.5 / 8.0);
                }
                continue;
            }
            if (kind < g->clover + g->weeds) {
                int n = 5 + (int)(hash2(i, j, sd + 5u) * 3.0);
                double z = terrainHeight(t, cx, cy) + 0.004;
                double len = 0.05 + 0.06 * hash2(i, j, sd + 6u);
                if (!reserve(b, (size_t)n * 4, (size_t)n * 6)) return false;
                for (int k = 0; k < n; k++)
                    leaf(b, cx, cy, z, len * (0.75 + 0.5 * hash2(i, j, sd + 20u + (uint32_t)k)), len * 0.35,
                         k * 6.2831853 / n + hash2(i, j, sd + 7u), 0.35, 7.5 / 8.0);
                continue;
            }
            int count = (int)(perClump * dense * (0.35 + 0.65 * near) * (0.6 + 0.8 * hash2(i, j, sd + 8u)) + 0.5);
            for (int k = 0; k < count; k++) {
                uint32_t kk = (uint32_t)k * 13u;
                double u1 = hash2(i, j, sd + 100u + kk), u2 = hash2(i, j, sd + 101u + kk);
                double rr = sqrt(-2.0 * log(u1 > 1e-6 ? u1 : 1e-6)) * spread;
                double x = cx + cos(6.2831853 * u2) * rr, y = cy + sin(6.2831853 * u2) * rr;
                if (exCount > 0 && edgeDistance(ex, exCount, x, y) < 0) continue;
                double h = ch * (1.0 + 0.5 * g->heightVar * (hash2(i, j, sd + 102u + kk) * 2.0 - 1.0));
                if (h < 0.008) continue;
                double w = g->width * g->widthScale * (0.7 + 0.6 * hash2(i, j, sd + 103u + kk));
                double hue = clamp01(hueBase + (hash2(i, j, sd + 104u + kk) - 0.5) * 0.35);
                double variant = (floor(hue * 5.999) + 0.5) / 8.0;
                if (!blade(b, t, x, y, h, w, hash2(i, j, sd + 105u + kk) * 6.2831853, hash2(i, j, sd + 106u + kk),
                           variant, g->segs))
                    return false;
            }
        }
    }
    return true;
}

typedef struct {
    Terrain t;
    Grass g;
    double *ex;
    int exCount;
    int state;
    bool cancelled, running;
    void *mesh;
    uint32_t tris;
    int64_t id;
} TileJob;

static bool tileJobArgs(Value *args, const char *fnName, TileJob *job) {
    memset(job, 0, sizeof *job);
    if (!terrainArg(args[0], 1, fnName, &job->t)) return false;
    ObjList *gl, *el;
    if (!jaiArgList(args[1], 2, fnName, &gl) || !jaiArgList(args[2], 3, fnName, &el)) return false;
    if (gl->count != GRASS_FLOATS || el->count % 4 != 0)
        return jaiThrow(vm.cValueError, "%s(): expected %d grass numbers and x, y, hx, hy exclusions", fnName,
                        GRASS_FLOATS);
    double f[GRASS_FLOATS];
    for (int i = 0; i < GRASS_FLOATS; i++) {
        Value x = jaiListGet(gl, i);
        f[i] = IS_INT(x) ? (double)AS_INT(x) : IS_FLOAT(x) ? AS_FLOAT(x) : 0.0;
    }
    Grass g = {f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[10], f[11], f[12], f[13], f[14], f[15], f[16],
               (int)f[8], (uint32_t)f[9]};
    if (g.segs < 1) g.segs = 1;
    if (g.segs > 3) g.segs = 3;
    double area = (g.x1 - g.x0) * (g.y1 - g.y0);
    if (!(area > 0) || !(g.density > 0) || g.density * area > 4e6 || !(g.height > 0))
        return jaiThrow(vm.cValueError, "%s(): the tile, density and height must be positive and under 4M blades", fnName);
    job->g = g;
    job->ex = malloc(sizeof(double) * (size_t)(el->count ? el->count : 1));
    if (job->ex == NULL) return jaiThrow(vm.cRuntimeError, "%s(): out of memory", fnName);
    for (int i = 0; i < el->count; i++) {
        Value x = jaiListGet(el, i);
        job->ex[i] = IS_INT(x) ? (double)AS_INT(x) : IS_FLOAT(x) ? AS_FLOAT(x) : 0.0;
    }
    job->exCount = el->count / 4;
    return true;
}

enum { JOB_QUEUED, JOB_DONE, JOB_EMPTY, JOB_FAILED };

static void runJob(TileJob *job) {
    Builder b = {0};
    bool ok = tile(&b, &job->t, &job->g, job->ex, job->exCount);
    free(job->ex);
    job->ex = NULL;
    if (!ok) {
        free(b.v);
        free(b.idx);
        job->state = JOB_FAILED;
        return;
    }
    if (b.vcount == 0) {
        free(b.v);
        free(b.idx);
        job->state = JOB_EMPTY;
        return;
    }
    job->mesh = jaiRenderMeshNew(b.v, (uint32_t)b.vcount, b.idx, (uint32_t)b.icount, 0);
    job->tris = (uint32_t)(b.icount / 3);
    free(b.v);
    free(b.idx);
    job->state = job->mesh != NULL ? JOB_DONE : JOB_FAILED;
}

static bool nRenderGrassTile(int argc, Value *args, Value *out) {
    (void)argc;
    if (!jaiRenderAvailable())
        return jaiThrow(vm.cRuntimeError, "render_grass_tile(): rendering needs a Metal GPU, which this machine does not have");
    TileJob job;
    if (!tileJobArgs(args, "render_grass_tile", &job)) return false;
    runJob(&job);
    if (job.state == JOB_EMPTY) {
        *out = NULL_VAL;
        return true;
    }
    if (job.state != JOB_DONE) return jaiThrow(vm.cRuntimeError, "render_grass_tile(): %s", jaiRenderError());
    Value pair[2] = {INT_VAL(jaiHandleAdd(HANDLE_RENDER_MESH, job.mesh)), INT_VAL((int64_t)job.tris)};
    *out = OBJ_VAL(jaiTupleNew(pair, 2));
    return true;
}

#define POOL_THREADS 4

static pthread_mutex_t gJobLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gJobWake = PTHREAD_COND_INITIALIZER;
static pthread_cond_t gJobDone = PTHREAD_COND_INITIALIZER;
static TileJob **gJobs;
static int gJobCount, gJobCap;
static int64_t gNextJob = 1;
static bool gPoolStarted;

static int findJob(int64_t id) {
    for (int i = 0; i < gJobCount; i++)
        if (gJobs[i]->id == id) return i;
    return -1;
}

static void dropJob(int at) {
    free(gJobs[at]->ex);
    free(gJobs[at]);
    gJobs[at] = gJobs[--gJobCount];
}

static void *poolMain(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&gJobLock);
        TileJob *next = NULL;
        for (;;) {
            for (int i = 0; i < gJobCount && next == NULL; i++)
                if (gJobs[i]->state == JOB_QUEUED && !gJobs[i]->running) next = gJobs[i];
            if (next != NULL) break;
            pthread_cond_wait(&gJobWake, &gJobLock);
        }
        next->running = true;
        pthread_mutex_unlock(&gJobLock);
        runJob(next);
        pthread_mutex_lock(&gJobLock);
        next->running = false;
        if (next->cancelled) {
            if (next->mesh != NULL) jaiRenderMeshFree(next->mesh);
            int at = findJob(next->id);
            if (at >= 0) dropJob(at);
        }
        pthread_cond_broadcast(&gJobDone);
        pthread_mutex_unlock(&gJobLock);
    }
    return NULL;
}

static bool nRenderGrassTileAsync(int argc, Value *args, Value *out) {
    (void)argc;
    if (!jaiRenderAvailable())
        return jaiThrow(vm.cRuntimeError, "render_grass_tile_async(): rendering needs a Metal GPU, which this machine does not have");
    TileJob *job = malloc(sizeof *job);
    if (job == NULL) return jaiThrow(vm.cRuntimeError, "render_grass_tile_async(): out of memory");
    if (!tileJobArgs(args, "render_grass_tile_async", job)) {
        free(job);
        return false;
    }
    pthread_mutex_lock(&gJobLock);
    if (!gPoolStarted) {
        gPoolStarted = true;
        for (int i = 0; i < POOL_THREADS; i++) {
            pthread_t th;
            if (pthread_create(&th, NULL, poolMain, NULL) == 0) pthread_detach(th);
        }
    }
    if (gJobCount == gJobCap) {
        int cap = gJobCap ? gJobCap * 2 : 64;
        TileJob **grown = realloc(gJobs, sizeof *grown * (size_t)cap);
        if (grown == NULL) {
            pthread_mutex_unlock(&gJobLock);
            free(job->ex);
            free(job);
            return jaiThrow(vm.cRuntimeError, "render_grass_tile_async(): out of memory");
        }
        gJobs = grown;
        gJobCap = cap;
    }
    job->id = gNextJob++;
    job->state = JOB_QUEUED;
    gJobs[gJobCount++] = job;
    pthread_cond_signal(&gJobWake);
    pthread_mutex_unlock(&gJobLock);
    *out = INT_VAL(job->id);
    return true;
}

static bool nRenderGrassPoll(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t id;
    bool wait;
    if (!jaiArgInt(args[0], 1, "render_grass_poll", &id) || !jaiArgBool(args[1], 2, "render_grass_poll", &wait))
        return false;
    pthread_mutex_lock(&gJobLock);
    int at = findJob(id);
    while (wait && at >= 0 && gJobs[at]->state == JOB_QUEUED) {
        pthread_cond_wait(&gJobDone, &gJobLock);
        at = findJob(id);
    }
    if (at < 0) {
        pthread_mutex_unlock(&gJobLock);
        return jaiThrow(vm.cValueError, "render_grass_poll(): no tile job %lld", (long long)id);
    }
    TileJob *job = gJobs[at];
    if (job->state == JOB_QUEUED) {
        pthread_mutex_unlock(&gJobLock);
        *out = NULL_VAL;
        return true;
    }
    int state = job->state;
    void *mesh = job->mesh;
    uint32_t tris = job->tris;
    dropJob(at);
    pthread_mutex_unlock(&gJobLock);
    if (state == JOB_FAILED) return jaiThrow(vm.cRuntimeError, "render_grass_poll(): the tile did not build");
    if (state == JOB_EMPTY) {
        *out = BOOL_VAL(false);
        return true;
    }
    Value pair[2] = {INT_VAL(jaiHandleAdd(HANDLE_RENDER_MESH, mesh)), INT_VAL((int64_t)tris)};
    *out = OBJ_VAL(jaiTupleNew(pair, 2));
    return true;
}

static bool nRenderGrassCancel(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t id;
    if (!jaiArgInt(args[0], 1, "render_grass_cancel", &id)) return false;
    pthread_mutex_lock(&gJobLock);
    int at = findJob(id);
    if (at >= 0) {
        TileJob *job = gJobs[at];
        if (job->running) {
            job->cancelled = true;
        } else if (job->state == JOB_QUEUED) {
            dropJob(at);
        } else {
            if (job->mesh != NULL) jaiRenderMeshFree(job->mesh);
            dropJob(at);
        }
    }
    pthread_mutex_unlock(&gJobLock);
    *out = NULL_VAL;
    return true;
}

void jaiRegisterRenderGroundPrimitives(void) {
    jaiDefineNative("__prim__.render_terrain_height", nRenderTerrainHeight, 3, 3);
    jaiDefineNative("__prim__.render_terrain_mesh", nRenderTerrainMesh, 1, 1);
    jaiDefineNative("__prim__.render_grass_tile", nRenderGrassTile, 3, 3);
    jaiDefineNative("__prim__.render_grass_tile_async", nRenderGrassTileAsync, 3, 3);
    jaiDefineNative("__prim__.render_grass_poll", nRenderGrassPoll, 2, 2);
    jaiDefineNative("__prim__.render_grass_cancel", nRenderGrassCancel, 1, 1);
}
