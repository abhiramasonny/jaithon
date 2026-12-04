// __prim__.render_* primitives behind std.render: meshes, scenes, targets, frame passes, sensors and PNG encoding.
// Arrays are std.gpu arrays whose shared MTLBuffer the renderer writes in place.

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "vm/gc.h"

#define VIEW_FLOATS 33
#define LIDAR_FLOATS 27
#define ENV_FLOATS 19
#define ENV_FLOATS_FULL 34
#define MATERIAL_FLOATS 13
#define MATERIAL_FLOATS_FULL 35
#define SETTINGS_FLOATS 27
#define LIGHT_FLOATS 16

static bool renderFail(const char *fnName) {
    return jaiThrow(vm.cRuntimeError, "%s(): %s", fnName, jaiRenderError());
}

static bool needRender(const char *fnName) {
    if (jaiRenderAvailable()) return true;
    return jaiThrow(vm.cRuntimeError, "%s(): rendering needs a Metal GPU, which this machine does not have",
                    fnName);
}

static bool handleArg(Value v, int index, HandleKind kind, const char *fnName, void **out) {
    return jaiHandleGet(v, index, kind, fnName, out);
}

static bool numberAt(ObjList *list, int i, const char *fnName, double *out) {
    Value v = jaiListGet(list, i);
    if (IS_INT(v)) *out = (double)AS_INT(v);
    else if (IS_FLOAT(v)) *out = AS_FLOAT(v);
    else if (IS_BOOL(v)) *out = AS_BOOL(v) ? 1.0 : 0.0;
    else return jaiThrow(vm.cTypeError, "%s(): item %d is %s, expected a number", fnName, i, jaiTypeNameStatic(v));
    return true;
}

static bool floatsArg(Value v, int index, const char *fnName, int want, float *out) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return false;
    if (list->count != want)
        return jaiThrow(vm.cValueError, "%s() argument %d: expected %d numbers, got %d", fnName, index, want,
                        list->count);
    for (int i = 0; i < want; i++) {
        double d;
        if (!numberAt(list, i, fnName, &d)) return false;
        out[i] = (float)d;
    }
    return true;
}

static bool arrayArg(Value v, int index, const char *fnName, size_t needBytes, bool optional, void **out) {
    *out = NULL;
    if (optional && IS_NULL(v)) return true;
    if (!IS_LIST(v) || !JAI_LIST_DEVICE_ITEMS(AS_LIST(v)))
        return jaiThrow(vm.cTypeError, "%s() argument %d: expected a GPU array, got %s", fnName, index,
                        jaiTypeNameStatic(v));
    ObjList *list = AS_LIST(v);
    size_t have = (size_t)list->count * jaiListStoreWidth(list->stg);
    if (have < needBytes)
        return jaiThrow(vm.cValueError, "%s() argument %d: the array holds %zu bytes, %zu are needed", fnName,
                        index, have, needBytes);
    *out = jaiGpuArrayBufferOf(list);
    if (*out == NULL) return jaiThrow(vm.cValueError, "%s() argument %d: the array has no device buffer", fnName, index);
    jaiListTouch(list);
    return true;
}

static bool slotResult(int slot, const char *fnName, Value *out) {
    if (slot == -1) return renderFail(fnName);
    *out = INT_VAL(slot < 0 ? -1 : slot);
    return true;
}

static bool floatListArg(Value v, int index, const char *fnName, int a, int b, float *out, int *count) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return false;
    if (list->count != a && list->count != b)
        return jaiThrow(vm.cValueError, "%s() argument %d: expected %d or %d numbers, got %d", fnName, index, a, b,
                        list->count);
    for (int i = 0; i < list->count; i++) {
        double d;
        if (!numberAt(list, i, fnName, &d)) return false;
        out[i] = (float)d;
    }
    *count = list->count;
    return true;
}

static bool viewArg(Value v, int index, const char *fnName, JaiRenderView *view) {
    float f[VIEW_FLOATS];
    if (!floatsArg(v, index, fnName, VIEW_FLOATS, f)) return false;
    memcpy(view->pose, f, sizeof view->pose);
    view->fx = f[16];
    view->fy = f[17];
    view->cx = f[18];
    view->cy = f[19];
    view->nearZ = f[20];
    view->farZ = f[21];
    view->orthoHeight = f[22];
    view->exposure = f[23];
    view->k1 = f[24];
    view->k2 = f[25];
    view->k3 = f[26];
    view->p1 = f[27];
    view->p2 = f[28];
    view->width = (int)f[29];
    view->height = (int)f[30];
    view->ortho = f[31] != 0.0f;
    view->samples = (int)f[32];
    if (view->width <= 0 || view->height <= 0 || view->width > 16384 || view->height > 16384)
        return jaiThrow(vm.cValueError, "%s(): image size %dx%d is out of range", fnName, view->width, view->height);
    if (!(view->nearZ > 0.0f) || !(view->farZ > view->nearZ))
        return jaiThrow(vm.cValueError, "%s(): need 0 < near < far", fnName);
    if (!view->ortho && (!(view->fx > 0.0f) || !(view->fy > 0.0f)))
        return jaiThrow(vm.cValueError, "%s(): focal lengths must be positive", fnName);
    return true;
}

static bool nRenderAvailable(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(jaiRenderAvailable());
    return true;
}

static bool nRenderRaytracing(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(jaiRenderRaytracing());
    return true;
}

static bool nRenderCacheDir(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path;
    if (!jaiArgString(args[0], 1, "render_cache_dir", &path)) return false;
    jaiRenderSetCacheDir(jaiStringCStr(path));
    *out = NULL_VAL;
    return true;
}

static bool nRenderCacheStats(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    int64_t stats[8];
    jaiRenderCacheStats(stats, 8);
    ObjList *list = jaiListNew(8);
    jaiGCPushRoot(OBJ_VAL(list));
    for (int i = 0; i < 8; i++) jaiListPush(list, INT_VAL(stats[i]));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nRenderMeshNew(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_mesh_new")) return false;
    ObjList *pos, *nrm, *uv, *idx;
    int64_t prim;
    if (!jaiArgList(args[0], 1, "render_mesh_new", &pos) || !jaiArgList(args[1], 2, "render_mesh_new", &nrm) ||
        !jaiArgList(args[2], 3, "render_mesh_new", &uv) || !jaiArgList(args[3], 4, "render_mesh_new", &idx) ||
        !jaiArgInt(args[4], 5, "render_mesh_new", &prim))
        return false;
    if (pos->count % 3 != 0)
        return jaiThrow(vm.cValueError, "render_mesh_new(): positions hold 3 floats each, got %d", pos->count);
    uint32_t vcount = (uint32_t)(pos->count / 3);
    if ((nrm->count != 0 && nrm->count != pos->count) || (uv->count != 0 && uv->count != (int)vcount * 2))
        return jaiThrow(vm.cValueError, "render_mesh_new(): normals and uvs must match the %u vertices", vcount);
    float *v = calloc((size_t)(vcount ? vcount : 1) * 8, sizeof(float));
    uint32_t *ix = malloc(sizeof(uint32_t) * (size_t)(idx->count ? idx->count : 1));
    bool ok = v != NULL && ix != NULL;
    for (uint32_t i = 0; ok && i < vcount; i++) {
        double d;
        for (int k = 0; ok && k < 3; k++) {
            ok = numberAt(pos, (int)(i * 3 + (uint32_t)k), "render_mesh_new", &d);
            v[i * 8 + (uint32_t)k] = (float)d;
            if (ok && nrm->count != 0) {
                ok = numberAt(nrm, (int)(i * 3 + (uint32_t)k), "render_mesh_new", &d);
                v[i * 8 + 3 + (uint32_t)k] = (float)d;
            }
        }
        if (nrm->count == 0) v[i * 8 + 5] = 1.0f;
        for (int k = 0; ok && uv->count != 0 && k < 2; k++) {
            ok = numberAt(uv, (int)(i * 2 + (uint32_t)k), "render_mesh_new", &d);
            v[i * 8 + 6 + (uint32_t)k] = (float)d;
        }
    }
    for (int i = 0; ok && i < idx->count; i++) {
        Value x = jaiListGet(idx, i);
        if (!IS_INT(x) || AS_INT(x) < 0 || (uint64_t)AS_INT(x) >= vcount) {
            ok = false;
            jaiThrow(vm.cValueError, "render_mesh_new(): index %d is not a vertex of this mesh", i);
            break;
        }
        ix[i] = (uint32_t)AS_INT(x);
    }
    void *mesh = ok ? jaiRenderMeshNew(v, vcount, ix, (uint32_t)idx->count, (int)prim) : NULL;
    free(v);
    free(ix);
    if (!ok) return false;
    if (mesh == NULL) return renderFail("render_mesh_new");
    *out = INT_VAL(jaiHandleAdd(HANDLE_RENDER_MESH, mesh));
    return true;
}

static bool nRenderMeshFree(int argc, Value *args, Value *out) {
    (void)argc;
    void *mesh;
    if (!handleArg(args[0], 1, HANDLE_RENDER_MESH, "render_mesh_free", &mesh)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiRenderMeshFree(mesh);
    *out = NULL_VAL;
    return true;
}

static bool nRenderTextureNew(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_texture_new")) return false;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "render_texture_new(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    ObjBytes *b = AS_BYTES(args[0]);
    int64_t flags;
    if (!jaiArgInt(args[1], 2, "render_texture_new", &flags)) return false;
    void *tex = jaiRenderTextureNew(b->data, b->length, (int)flags);
    if (tex == NULL) return renderFail("render_texture_new");
    *out = INT_VAL(jaiHandleAdd(HANDLE_RENDER_TEXTURE, tex));
    return true;
}

static bool nRenderTextureHdr(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_texture_hdr")) return false;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "render_texture_hdr(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    double clip;
    if (!jaiArgNumber(args[1], 2, "render_texture_hdr", &clip)) return false;
    ObjBytes *b = AS_BYTES(args[0]);
    float info[9] = {0};
    void *tex = jaiRenderTextureHdr(b->data, b->length, (float)clip, info);
    if (tex == NULL) return renderFail("render_texture_hdr");
    ObjList *list = jaiListNew(10);
    jaiGCPushRoot(OBJ_VAL(list));
    jaiListPush(list, INT_VAL(jaiHandleAdd(HANDLE_RENDER_TEXTURE, tex)));
    for (int i = 0; i < 9; i++) jaiListPush(list, FLOAT_VAL(info[i]));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nRenderTextureProcedural(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_texture_procedural")) return false;
    int64_t kind, size, seed;
    float params[4];
    if (!jaiArgInt(args[0], 1, "render_texture_procedural", &kind) ||
        !jaiArgInt(args[1], 2, "render_texture_procedural", &size) ||
        !jaiArgInt(args[2], 3, "render_texture_procedural", &seed) ||
        !floatsArg(args[3], 4, "render_texture_procedural", 4, params))
        return false;
    if (size < 16 || size > 8192 || kind < 0 || kind > 6)
        return jaiThrow(vm.cValueError, "render_texture_procedural(): bad kind or size");
    void *tex[3] = {NULL, NULL, NULL};
    if (!jaiRenderTextureProcedural((int)kind, (int)size, (uint32_t)seed, params, tex))
        return renderFail("render_texture_procedural");
    ObjList *list = jaiListNew(3);
    jaiGCPushRoot(OBJ_VAL(list));
    for (int i = 0; i < 3; i++) jaiListPush(list, INT_VAL(jaiHandleAdd(HANDLE_RENDER_TEXTURE, tex[i])));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nRenderTextureFree(int argc, Value *args, Value *out) {
    (void)argc;
    void *tex;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TEXTURE, "render_texture_free", &tex)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiRenderTextureFree(tex);
    *out = NULL_VAL;
    return true;
}

static bool nRenderSceneNew(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    if (!needRender("render_scene_new")) return false;
    void *scene = jaiRenderSceneNew();
    if (scene == NULL) return renderFail("render_scene_new");
    *out = INT_VAL(jaiHandleAdd(HANDLE_RENDER_SCENE, scene));
    return true;
}

static bool nRenderSceneFree(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_scene_free", &scene)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiRenderSceneFree(scene);
    *out = NULL_VAL;
    return true;
}

static bool sceneNode(Value *args, const char *fnName, void **scene, int *node) {
    int64_t n;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, fnName, scene)) return false;
    if (!jaiArgInt(args[1], 2, fnName, &n)) return false;
    *node = (int)n;
    return true;
}

static bool nRenderNodeAdd(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *mesh = NULL;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_node_add", &scene)) return false;
    if (!IS_NULL(args[1]) && !handleArg(args[1], 2, HANDLE_RENDER_MESH, "render_node_add", &mesh)) return false;
    *out = INT_VAL(jaiRenderNodeAdd(scene, mesh));
    return true;
}

static bool nRenderNodeMatrix(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    int node;
    float m[16];
    if (!sceneNode(args, "render_node_matrix", &scene, &node)) return false;
    if (!floatsArg(args[2], 3, "render_node_matrix", 16, m)) return false;
    if (!jaiRenderNodeMatrix(scene, node, m)) return renderFail("render_node_matrix");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodeMaterial(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *tex[5] = {NULL, NULL, NULL, NULL, NULL};
    int node, count;
    float f[MATERIAL_FLOATS_FULL] = {0};
    if (!sceneNode(args, "render_node_material", &scene, &node)) return false;
    if (!floatListArg(args[2], 3, "render_node_material", MATERIAL_FLOATS, MATERIAL_FLOATS_FULL, f, &count))
        return false;
    if (IS_LIST(args[3])) {
        ObjList *tl = AS_LIST(args[3]);
        for (int i = 0; i < tl->count && i < 5; i++) {
            Value tv = jaiListGet(tl, i);
            if (!IS_NULL(tv) && !handleArg(tv, 4, HANDLE_RENDER_TEXTURE, "render_node_material", &tex[i])) return false;
        }
    } else if (!IS_NULL(args[3]) && !handleArg(args[3], 4, HANDLE_RENDER_TEXTURE, "render_node_material", &tex[0])) {
        return false;
    }
    JaiRenderMaterial m;
    memset(&m, 0, sizeof m);
    memcpy(m.base, f, sizeof m.base);
    memcpy(m.emissive, f + 4, sizeof m.emissive);
    m.metallic = f[7];
    m.roughness = f[8];
    m.pointSize = f[9];
    m.retro = f[10];
    m.unlit = f[11] != 0.0f;
    m.castShadows = f[12] != 0.0f;
    m.normalScale = 1.0f;
    m.occlusion = 1.0f;
    m.alphaCutoff = 0.5f;
    m.ior = 1.5f;
    m.specular = 1.0f;
    m.uv[0] = m.uv[1] = 1.0f;
    if (count == MATERIAL_FLOATS_FULL) {
        m.normalScale = f[13];
        m.occlusion = f[14];
        m.alphaCutoff = f[15];
        m.alphaMode = (int)f[16];
        m.doubleSided = f[17] != 0.0f;
        m.clearcoat = f[18];
        m.clearcoatRoughness = f[19];
        m.transmission = f[20];
        m.ior = f[21];
        m.specular = f[22];
        memcpy(m.uv, f + 23, sizeof m.uv);
        m.detail = f[27];
        m.translucency = f[28];
        m.wind = f[29];
        m.fade = f[30];
        memcpy(m.canopy, f + 31, sizeof m.canopy);
    }
    if (!jaiRenderNodeMaterial(scene, node, &m, tex)) return renderFail("render_node_material");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodeIds(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    int node;
    int64_t inst, cls;
    bool per;
    if (!sceneNode(args, "render_node_ids", &scene, &node)) return false;
    if (!jaiArgInt(args[2], 3, "render_node_ids", &inst) || !jaiArgInt(args[3], 4, "render_node_ids", &cls) ||
        !jaiArgBool(args[4], 5, "render_node_ids", &per))
        return false;
    if (inst < 0 || inst > UINT32_MAX || cls < 0 || cls > UINT32_MAX)
        return jaiThrow(vm.cValueError, "render_node_ids(): ids are unsigned 32-bit");
    if (!jaiRenderNodeIds(scene, node, (uint32_t)inst, (uint32_t)cls, per)) return renderFail("render_node_ids");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodeVisible(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    int node;
    bool visible;
    if (!sceneNode(args, "render_node_visible", &scene, &node)) return false;
    if (!jaiArgBool(args[2], 3, "render_node_visible", &visible)) return false;
    if (!jaiRenderNodeVisible(scene, node, visible)) return renderFail("render_node_visible");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodeInstances(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *buf = NULL, *colors = NULL;
    int node;
    int64_t count, format;
    if (!sceneNode(args, "render_node_instances", &scene, &node)) return false;
    if (!jaiArgInt(args[3], 4, "render_node_instances", &count) ||
        !jaiArgInt(args[4], 5, "render_node_instances", &format))
        return false;
    if (count < 0 || count > INT32_MAX || format < 0 || format > 2)
        return jaiThrow(vm.cValueError, "render_node_instances(): bad count or format");
    size_t per = format == 1 ? 64 : 32;
    if (format != 0 && !arrayArg(args[2], 3, "render_node_instances", per * (size_t)count, true, &buf)) return false;
    if (!arrayArg(args[5], 6, "render_node_instances", 16 * (size_t)count, true, &colors)) return false;
    if (!jaiRenderNodeInstances(scene, node, format != 0 ? buf : NULL, (uint32_t)count, (int)format, colors))
        return renderFail("render_node_instances");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodePoints(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *buf = NULL, *colors = NULL;
    int node;
    int64_t count, stride, cstride;
    if (!sceneNode(args, "render_node_points", &scene, &node)) return false;
    if (!jaiArgInt(args[3], 4, "render_node_points", &count) || !jaiArgInt(args[4], 5, "render_node_points", &stride) ||
        !jaiArgInt(args[6], 7, "render_node_points", &cstride))
        return false;
    if (count < 0 || count > INT32_MAX || stride < 3 || stride > 64 || cstride < 0 || cstride > 64)
        return jaiThrow(vm.cValueError, "render_node_points(): bad count or stride");
    if (!arrayArg(args[2], 3, "render_node_points", 4 * (size_t)(count * stride), true, &buf)) return false;
    if (!arrayArg(args[5], 6, "render_node_points", 4 * (size_t)(count * cstride), true, &colors)) return false;
    if (!jaiRenderNodePoints(scene, node, buf, buf != NULL ? (uint32_t)count : 0, (uint32_t)stride, colors,
                             (uint32_t)cstride))
        return renderFail("render_node_points");
    *out = NULL_VAL;
    return true;
}

static bool nRenderNodeRemove(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    int node;
    if (!sceneNode(args, "render_node_remove", &scene, &node)) return false;
    if (!jaiRenderNodeRemove(scene, node)) return renderFail("render_node_remove");
    *out = NULL_VAL;
    return true;
}

static bool nRenderSceneLights(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    ObjList *list;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_scene_lights", &scene)) return false;
    if (!jaiArgList(args[1], 2, "render_scene_lights", &list)) return false;
    if (list->count % LIGHT_FLOATS != 0)
        return jaiThrow(vm.cValueError, "render_scene_lights(): lights hold %d floats each", LIGHT_FLOATS);
    float *f = malloc(sizeof(float) * (size_t)(list->count ? list->count : 1));
    if (f == NULL) return jaiThrow(vm.cRuntimeError, "render_scene_lights(): out of memory");
    for (int i = 0; i < list->count; i++) {
        double d;
        if (!numberAt(list, i, "render_scene_lights", &d)) {
            free(f);
            return false;
        }
        f[i] = (float)d;
    }
    jaiRenderSceneLights(scene, f, list->count / LIGHT_FLOATS);
    free(f);
    *out = NULL_VAL;
    return true;
}

static bool nRenderSceneEnv(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *map = NULL;
    int count;
    float f[ENV_FLOATS_FULL] = {0};
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_scene_env", &scene)) return false;
    if (!floatListArg(args[1], 2, "render_scene_env", ENV_FLOATS, ENV_FLOATS_FULL, f, &count)) return false;
    if (!IS_NULL(args[2]) && !handleArg(args[2], 3, HANDLE_RENDER_TEXTURE, "render_scene_env", &map)) return false;
    JaiRenderEnv env;
    memset(&env, 0, sizeof env);
    memcpy(env.sunDir, f, sizeof env.sunDir);
    memcpy(env.sunColor, f + 3, sizeof env.sunColor);
    memcpy(env.zenith, f + 6, sizeof env.zenith);
    memcpy(env.horizon, f + 9, sizeof env.horizon);
    memcpy(env.ground, f + 12, sizeof env.ground);
    env.ambient = f[15];
    env.shadowDistance = f[16];
    env.shadowBias = f[17];
    env.cascades = (int)f[18];
    env.intensity = 1.0f;
    env.background = 1.0f;
    if (count == ENV_FLOATS_FULL) {
        env.model = (int)f[19];
        env.intensity = f[20];
        env.rotation = f[21];
        env.turbidity = f[22];
        env.sunRadius = f[23];
        env.blur = f[24];
        env.background = f[25];
        memcpy(env.groundAlbedo, f + 26, sizeof env.groundAlbedo);
        env.fog = f[29];
        env.wind[0] = f[30];
        env.wind[1] = f[31];
        env.gust = f[32];
        env.fogHeight = f[33];
    }
    jaiRenderSceneEnv(scene, &env, map);
    *out = NULL_VAL;
    return true;
}

static bool nRenderSceneTime(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    double t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_scene_time", &scene)) return false;
    if (!jaiArgNumber(args[1], 2, "render_scene_time", &t)) return false;
    jaiRenderSceneTime(scene, (float)t);
    *out = NULL_VAL;
    return true;
}

static bool nRenderTargetWindow(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_target_window")) return false;
    JaiWindow *w;
    if (!jaiGuiWindowArg(args[0], 1, "render_target_window", &w)) return false;
    void *t = jaiRenderTargetLayer(jaiWindowMetalLayer(w));
    if (t == NULL) return renderFail("render_target_window");
    *out = INT_VAL(jaiHandleAdd(HANDLE_RENDER_TARGET, t));
    return true;
}

static bool nRenderTargetOffscreen(int argc, Value *args, Value *out) {
    (void)argc;
    if (!needRender("render_target_offscreen")) return false;
    int64_t w, h, samples;
    if (!jaiArgInt(args[0], 1, "render_target_offscreen", &w) || !jaiArgInt(args[1], 2, "render_target_offscreen", &h) ||
        !jaiArgInt(args[2], 3, "render_target_offscreen", &samples))
        return false;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384)
        return jaiThrow(vm.cValueError, "render_target_offscreen(): size %lldx%lld is out of range", (long long)w,
                        (long long)h);
    void *t = jaiRenderTargetTexture((int)w, (int)h, (int)samples);
    if (t == NULL) return renderFail("render_target_offscreen");
    *out = INT_VAL(jaiHandleAdd(HANDLE_RENDER_TARGET, t));
    return true;
}

static bool nRenderTargetFree(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_free", &t)) return false;
    jaiHandleRelease(AS_INT(args[0]));
    jaiRenderTargetFree(t);
    *out = NULL_VAL;
    return true;
}

static bool nRenderTargetSize(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_size", &t)) return false;
    int w = 0, h = 0;
    jaiRenderTargetSize(t, &w, &h);
    Value pair[2] = {INT_VAL(w), INT_VAL(h)};
    *out = OBJ_VAL(jaiTupleNew(pair, 2));
    return true;
}

static bool nRenderTargetSettings(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    float f[SETTINGS_FLOATS];
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_settings", &t)) return false;
    if (!floatsArg(args[1], 2, "render_target_settings", SETTINGS_FLOATS, f)) return false;
    JaiRenderSettings st;
    int *ints = &st.mode;
    for (int i = 0; i < 13; i++) ints[i] = (int)f[i];
    float *fl = &st.bloomStrength;
    for (int i = 0; i < 14; i++) fl[i] = f[13 + i];
    if (st.mode < 0 || st.mode > 2) return jaiThrow(vm.cValueError, "render_target_settings(): bad mode %d", st.mode);
    if (st.mode == 2 && !jaiRenderRaytracing())
        return jaiThrow(vm.cRuntimeError, "render_target_settings(): path tracing needs GPU ray tracing");
    jaiRenderTargetSettings(t, &st);
    *out = NULL_VAL;
    return true;
}

static bool nRenderTargetReset(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_reset", &t)) return false;
    jaiRenderTargetReset(t);
    *out = NULL_VAL;
    return true;
}

static bool nRenderTargetSamples(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_samples", &t)) return false;
    *out = INT_VAL(jaiRenderTargetSamples(t));
    return true;
}

static bool nRenderFrameBegin(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_frame_begin", &t)) return false;
    *out = BOOL_VAL(jaiRenderFrameBegin(t));
    return true;
}

static bool targetScene(Value *args, const char *fnName, void **t, void **scene, JaiRenderView *view) {
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, fnName, t)) return false;
    if (!handleArg(args[1], 2, HANDLE_RENDER_SCENE, fnName, scene)) return false;
    return viewArg(args[2], 3, fnName, view);
}

static bool nRenderPassShadow(int argc, Value *args, Value *out) {
    (void)argc;
    void *t, *scene;
    JaiRenderView view;
    if (!targetScene(args, "render_pass_shadow", &t, &scene, &view)) return false;
    if (!jaiRenderPassShadow(t, scene, &view)) return renderFail("render_pass_shadow");
    *out = NULL_VAL;
    return true;
}

static bool nRenderPassMain(int argc, Value *args, Value *out) {
    (void)argc;
    void *t, *scene;
    JaiRenderView view;
    if (!targetScene(args, "render_pass_main", &t, &scene, &view)) return false;
    if (!jaiRenderPassMain(t, scene, &view)) return renderFail("render_pass_main");
    *out = NULL_VAL;
    return true;
}

static bool nRenderPassPost(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    double exposure;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_pass_post", &t)) return false;
    if (!jaiArgNumber(args[1], 2, "render_pass_post", &exposure)) return false;
    if (!jaiRenderPassPost(t, (float)exposure)) return renderFail("render_pass_post");
    *out = NULL_VAL;
    return true;
}

static bool nRenderPassOverlay(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    ObjList *pixels;
    int64_t w, h, x, y;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_pass_overlay", &t)) return false;
    if (!jaiArgList(args[1], 2, "render_pass_overlay", &pixels) || !jaiArgInt(args[2], 3, "render_pass_overlay", &w) ||
        !jaiArgInt(args[3], 4, "render_pass_overlay", &h) || !jaiArgInt(args[4], 5, "render_pass_overlay", &x) ||
        !jaiArgInt(args[5], 6, "render_pass_overlay", &y))
        return false;
    if (w <= 0 || h <= 0 || w > 4096 || h > 4096 || (int64_t)pixels->count != w * h)
        return jaiThrow(vm.cValueError, "render_pass_overlay(): %d pixels do not make a %lldx%lld image",
                        pixels->count, (long long)w, (long long)h);
    uint32_t *argb = malloc(sizeof(uint32_t) * (size_t)pixels->count);
    if (argb == NULL) return jaiThrow(vm.cRuntimeError, "render_pass_overlay(): out of memory");
    for (int i = 0; i < pixels->count; i++) {
        Value v = jaiListGet(pixels, i);
        argb[i] = IS_INT(v) ? (uint32_t)(uint64_t)AS_INT(v) : 0u;
    }
    bool ok = jaiRenderPassOverlay(t, argb, (int)w, (int)h, (int)x, (int)y);
    free(argb);
    if (!ok) return renderFail("render_pass_overlay");
    *out = NULL_VAL;
    return true;
}

static bool nRenderFrameEnd(int argc, Value *args, Value *out) {
    (void)argc;
    void *t;
    bool wait;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_frame_end", &t)) return false;
    if (!jaiArgBool(args[1], 2, "render_frame_end", &wait)) return false;
    double ms = 0.0;
    if (!jaiRenderFrameEnd(t, wait, &ms)) return renderFail("render_frame_end");
    *out = FLOAT_VAL(ms);
    return true;
}

static bool nRenderCapture(int argc, Value *args, Value *out) {
    (void)argc;
    void *t, *buf;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_capture", &t)) return false;
    int w = 0, h = 0;
    jaiRenderTargetSize(t, &w, &h);
    if (!arrayArg(args[1], 2, "render_capture", (size_t)w * (size_t)h * 4, false, &buf)) return false;
    return slotResult(jaiRenderCapture(t, buf, (size_t)w * (size_t)h * 4), "render_capture", out);
}

static bool nRenderSourceIntrinsics(int argc, Value *args, Value *out) {
    (void)argc;
    JaiRenderView view;
    if (!viewArg(args[0], 1, "render_source_intrinsics", &view)) return false;
    float in[6];
    jaiRenderSourceIntrinsics(&view, in);
    ObjList *list = jaiListNew(6);
    jaiGCPushRoot(OBJ_VAL(list));
    for (int i = 0; i < 6; i++) jaiListPush(list, FLOAT_VAL(in[i]));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nRenderBatch(int argc, Value *args, Value *out) {
    (void)argc;
    const char *fn = "render_batch";
    void *scene, *cams, *body, *seeds, *params;
    JaiRenderView view;
    int64_t fmt, bodies, worlds;
    float opts[JAI_RENDER_BATCH_OPTIONS];
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, fn, &scene) || !viewArg(args[1], 2, fn, &view)) return false;
    if (!jaiArgInt(args[3], 4, fn, &fmt) || !jaiArgInt(args[5], 6, fn, &bodies) || !jaiArgInt(args[6], 7, fn, &worlds))
        return false;
    if (worlds <= 0 || worlds > 1000000 || bodies < 0 || bodies > 65536 || (fmt != 1 && fmt != 2))
        return jaiThrow(vm.cValueError, "%s(): bad world count, body count or pose format", fn);
    size_t px = (size_t)view.width * (size_t)view.height * (size_t)worlds;
    if (!arrayArg(args[2], 3, fn, (size_t)worlds * (fmt == 1 ? 64 : 32), false, &cams) ||
        !arrayArg(args[4], 5, fn, (size_t)worlds * (size_t)bodies * 32, true, &body))
        return false;
    if (bodies > 0 && body == NULL) return jaiThrow(vm.cValueError, "%s(): bodies need a pose array", fn);
    ObjList *ol;
    if (!jaiArgList(args[7], 8, fn, &ol)) return false;
    if (ol->count != 6) return jaiThrow(vm.cValueError, "%s(): expected 6 output slots", fn);
    void *outs[6];
    for (int k = 0; k < 6; k++)
        if (!arrayArg(jaiListGet(ol, k), 8, fn, px * (k == 5 ? 8 : 4), true, &outs[k])) return false;
    if (!floatsArg(args[8], 9, fn, JAI_RENDER_BATCH_OPTIONS, opts)) return false;
    if (!arrayArg(args[9], 10, fn, (size_t)worlds * 4, true, &seeds) ||
        !arrayArg(args[10], 11, fn, (size_t)worlds * 64, true, &params))
        return false;
    ObjList *pl;
    if (!jaiArgList(args[11], 12, fn, &pl)) return false;
    void *pool[8] = {0};
    int poolCount = pl->count < 8 ? pl->count : 8;
    for (int k = 0; k < poolCount; k++)
        if (!handleArg(jaiListGet(pl, k), 12, HANDLE_RENDER_TEXTURE, fn, &pool[k])) return false;
    return slotResult(jaiRenderBatch(scene, &view, cams, (int)fmt, body, (uint32_t)bodies, (uint32_t)worlds, outs, opts,
                                     seeds, params, pool, poolCount),
                      fn, out);
}

static bool nRenderMeshBounds(int argc, Value *args, Value *out) {
    (void)argc;
    void *mesh;
    float b[6];
    if (!handleArg(args[0], 1, HANDLE_RENDER_MESH, "render_mesh_bounds", &mesh)) return false;
    if (!jaiRenderMeshBounds(mesh, b)) return renderFail("render_mesh_bounds");
    ObjList *list = jaiListNew(6);
    *out = OBJ_VAL(list);
    for (int i = 0; i < 6; i++) jaiListPush(list, FLOAT_VAL(b[i]));
    return true;
}

static bool idImageArg(Value v, int index, const char *fn, int64_t w, int64_t h, int64_t world, const uint32_t **out) {
    ObjList *list;
    *out = NULL;
    if (IS_NULL(v)) return true;
    if (!jaiArgList(v, index, fn, &list)) return false;
    if (list->stg != LIST_STORE_I32) return jaiThrow(vm.cTypeError, "%s(): ids must be a raw U32 array", fn);
    if ((int64_t)list->count < (world + 1) * w * h) return jaiThrow(vm.cValueError, "%s(): ids hold no world %lld", fn, (long long)world);
    *out = (const uint32_t *)list->items + world * w * h;
    return true;
}

static bool nRenderLabels(int argc, Value *args, Value *out) {
    (void)argc;
    const char *fn = "render_labels";
    int64_t w, h, world;
    const uint32_t *ids, *cls;
    if (!jaiArgInt(args[2], 3, fn, &w) || !jaiArgInt(args[3], 4, fn, &h) || !jaiArgInt(args[4], 5, fn, &world)) return false;
    if (w <= 0 || h <= 0 || world < 0) return jaiThrow(vm.cValueError, "%s(): bad size or world", fn);
    if (!idImageArg(args[0], 1, fn, w, h, world, &ids) || !idImageArg(args[1], 2, fn, w, h, world, &cls)) return false;
    if (ids == NULL) return jaiThrow(vm.cValueError, "%s(): ids are required", fn);
    int cap = 64, n = 0;
    int64_t *rec = malloc(sizeof(int64_t) * 7 * (size_t)cap);
    if (rec == NULL) return jaiThrow(vm.cRuntimeError, "%s(): out of memory", fn);
    for (int64_t y = 0; y < h; y++)
        for (int64_t x = 0; x < w; x++) {
            uint32_t id = ids[y * w + x];
            if (id == 0) continue;
            int k = 0;
            while (k < n && rec[k * 7] != (int64_t)id) k++;
            if (k == n) {
                if (n == cap) {
                    cap *= 2;
                    int64_t *r2 = realloc(rec, sizeof(int64_t) * 7 * (size_t)cap);
                    if (r2 == NULL) {
                        free(rec);
                        return jaiThrow(vm.cRuntimeError, "%s(): out of memory", fn);
                    }
                    rec = r2;
                }
                int64_t *r = rec + 7 * n++;
                r[0] = id;
                r[1] = cls != NULL ? cls[y * w + x] : 0;
                r[2] = x;
                r[3] = y;
                r[4] = x;
                r[5] = y;
                r[6] = 0;
            }
            int64_t *r = rec + 7 * k;
            if (x < r[2]) r[2] = x;
            if (x > r[4]) r[4] = x;
            if (y < r[3]) r[3] = y;
            if (y > r[5]) r[5] = y;
            r[6]++;
        }
    ObjList *list = jaiListNew(n * 7);
    *out = OBJ_VAL(list);
    for (int i = 0; i < n * 7; i++) jaiListPush(list, INT_VAL(rec[i]));
    free(rec);
    return true;
}

static bool nRenderRle(int argc, Value *args, Value *out) {
    (void)argc;
    const char *fn = "render_rle";
    int64_t w, h, world, inst;
    const uint32_t *ids;
    if (!jaiArgInt(args[1], 2, fn, &w) || !jaiArgInt(args[2], 3, fn, &h) || !jaiArgInt(args[3], 4, fn, &world) ||
        !jaiArgInt(args[4], 5, fn, &inst))
        return false;
    if (w <= 0 || h <= 0 || world < 0) return jaiThrow(vm.cValueError, "%s(): bad size or world", fn);
    if (!idImageArg(args[0], 1, fn, w, h, world, &ids)) return false;
    if (ids == NULL) return jaiThrow(vm.cValueError, "%s(): ids are required", fn);
    ObjList *list = jaiListNew(16);
    *out = OBJ_VAL(list);
    bool on = false;
    int64_t run = 0;
    for (int64_t x = 0; x < w; x++)
        for (int64_t y = 0; y < h; y++) {
            bool hit = ids[y * w + x] == (uint32_t)inst;
            if (hit != on) {
                jaiListPush(list, INT_VAL(run));
                run = 0;
                on = hit;
            }
            run++;
        }
    jaiListPush(list, INT_VAL(run));
    return true;
}

static bool nRenderNodeBody(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene;
    int64_t node, body;
    bool rnd;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_node_body", &scene)) return false;
    if (!jaiArgInt(args[1], 2, "render_node_body", &node) || !jaiArgInt(args[2], 3, "render_node_body", &body) ||
        !jaiArgBool(args[3], 4, "render_node_body", &rnd))
        return false;
    if (!jaiRenderNodeBody(scene, (int)node, (int)body, rnd)) return renderFail("render_node_body");
    *out = NULL_VAL;
    return true;
}

static bool nRenderCopyBytes(int argc, Value *args, Value *out) {
    (void)argc;
    void *src, *dst;
    int64_t offset, bytes;
    if (!jaiArgInt(args[2], 3, "render_copy_bytes", &offset) || !jaiArgInt(args[3], 4, "render_copy_bytes", &bytes))
        return false;
    if (offset < 0 || bytes < 0) return jaiThrow(vm.cValueError, "render_copy_bytes(): negative range");
    if (!arrayArg(args[0], 1, "render_copy_bytes", (size_t)(offset + bytes), false, &src) ||
        !arrayArg(args[1], 2, "render_copy_bytes", (size_t)(offset + bytes), false, &dst))
        return false;
    return slotResult(jaiRenderCopyBytes(src, dst, (size_t)offset, (size_t)bytes), "render_copy_bytes", out);
}

static bool nRenderTargetRemap(int argc, Value *args, Value *out) {
    (void)argc;
    void *t, *rgb;
    JaiRenderView view;
    if (!handleArg(args[0], 1, HANDLE_RENDER_TARGET, "render_target_remap", &t)) return false;
    if (!viewArg(args[1], 2, "render_target_remap", &view)) return false;
    if (!arrayArg(args[2], 3, "render_target_remap", (size_t)view.width * (size_t)view.height * 4, false, &rgb))
        return false;
    return slotResult(jaiRenderTargetRemap(t, &view, rgb), "render_target_remap", out);
}

static bool nRenderCamera(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *rgb, *depth, *inst, *cls;
    JaiRenderView view;
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_camera", &scene)) return false;
    if (!viewArg(args[1], 2, "render_camera", &view)) return false;
    size_t bytes = (size_t)view.width * (size_t)view.height * 4;
    if (!arrayArg(args[2], 3, "render_camera", bytes, true, &rgb) ||
        !arrayArg(args[3], 4, "render_camera", bytes, true, &depth) ||
        !arrayArg(args[4], 5, "render_camera", bytes, true, &inst) ||
        !arrayArg(args[5], 6, "render_camera", bytes, true, &cls))
        return false;
    return slotResult(jaiRenderCamera(scene, &view, rgb, depth, inst, cls), "render_camera", out);
}

static bool nRenderLidar(int argc, Value *args, Value *out) {
    (void)argc;
    void *scene, *ranges, *intens, *points;
    float f[LIDAR_FLOATS];
    if (!handleArg(args[0], 1, HANDLE_RENDER_SCENE, "render_lidar", &scene)) return false;
    if (!floatsArg(args[1], 2, "render_lidar", LIDAR_FLOATS, f)) return false;
    JaiRenderLidar lidar;
    memcpy(lidar.pose, f, sizeof lidar.pose);
    lidar.hmin = f[16];
    lidar.hmax = f[17];
    lidar.vmin = f[18];
    lidar.vmax = f[19];
    lidar.rangeMin = f[20];
    lidar.rangeMax = f[21];
    lidar.noise = f[22];
    lidar.channels = (int)f[23];
    lidar.samples = (int)f[24];
    lidar.seed = (uint32_t)f[25];
    lidar.frame = (uint32_t)f[26];
    lidar.elevations = NULL;
    if (lidar.channels <= 0 || lidar.samples <= 0 || lidar.channels > 1024 || lidar.samples > 65536)
        return jaiThrow(vm.cValueError, "render_lidar(): %d channels by %d samples is out of range", lidar.channels,
                        lidar.samples);
    if (!(lidar.rangeMax > lidar.rangeMin) || lidar.rangeMin < 0.0f)
        return jaiThrow(vm.cValueError, "render_lidar(): need 0 <= range_min < range_max");
    float elev[1024];
    if (!IS_NULL(args[2])) {
        if (!floatsArg(args[2], 3, "render_lidar", lidar.channels, elev)) return false;
        lidar.elevations = elev;
    }
    size_t n = (size_t)lidar.channels * (size_t)lidar.samples;
    if (!arrayArg(args[3], 4, "render_lidar", n * 4, false, &ranges) ||
        !arrayArg(args[4], 5, "render_lidar", n * 4, false, &intens) ||
        !arrayArg(args[5], 6, "render_lidar", n * 16, true, &points))
        return false;
    return slotResult(jaiRenderLidarScan(scene, &lidar, ranges, intens, points), "render_lidar", out);
}

static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static size_t pngChunk(uint8_t *out, const char *type, const uint8_t *data, size_t len) {
    put32(out, (uint32_t)len);
    memcpy(out + 4, type, 4);
    if (len > 0) memcpy(out + 8, data, len);
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, out + 4, (uInt)(len + 4));
    put32(out + 8 + len, (uint32_t)crc);
    return len + 12;
}

static uint32_t idColor(uint32_t id) {
    if (id == 0) return 0;
    uint32_t h = id * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return (h & 0xFFFFFFu) | 0x404040u;
}

static bool nRenderPng(int argc, Value *args, Value *out) {
    ObjList *list;
    int64_t w, h, mode;
    double lo, hi;
    if (!jaiArgList(args[0], 1, "render_png", &list) || !jaiArgInt(args[1], 2, "render_png", &w) ||
        !jaiArgInt(args[2], 3, "render_png", &h) || !jaiArgInt(args[3], 4, "render_png", &mode) ||
        !jaiArgNumber(args[4], 5, "render_png", &lo) || !jaiArgNumber(args[5], 6, "render_png", &hi))
        return false;
    int64_t off = 0;
    if (argc > 6 && !jaiArgInt(args[6], 7, "render_png", &off)) return false;
    if (off < 0) return jaiThrow(vm.cValueError, "render_png(): negative offset");
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || mode < 0 || mode > 5)
        return jaiThrow(vm.cValueError, "render_png(): bad size or mode");
    if ((int64_t)list->count < (off + w * h) * (mode == 5 ? 2 : 1))
        return jaiThrow(vm.cValueError, "render_png(): %d values do not fill %lldx%lld", list->count, (long long)w,
                        (long long)h);
    int channels = mode == 1 || mode == 4 ? 2 : mode == 5 ? 6 : mode == 3 ? 4 : 3;
    size_t rowBytes = 1 + (size_t)w * (size_t)channels;
    size_t rawBytes = rowBytes * (size_t)h;
    uint8_t *raw = malloc(rawBytes);
    if (raw == NULL) return jaiThrow(vm.cRuntimeError, "render_png(): out of memory");
    bool f32 = list->stg == LIST_STORE_F32, i32 = list->stg == LIST_STORE_I32;
    for (int64_t y = 0; y < h; y++) {
        uint8_t *row = raw + (size_t)y * rowBytes;
        row[0] = 0;
        for (int64_t x = 0; x < w; x++) {
            int64_t i = off + y * w + x;
            uint8_t *px = row + 1 + (size_t)x * (size_t)channels;
            if (mode == 4 || mode == 5) {
                int n = mode == 5 ? 2 : 1;
                double d[2] = {0, 0};
                bool ok = true;
                for (int c = 0; c < n; c++) {
                    if (f32) d[c] = ((const float *)list->items)[i * n + c];
                    else {
                        Value v = jaiListGet(list, (int)(i * n + c));
                        d[c] = IS_FLOAT(v) ? AS_FLOAT(v) : IS_INT(v) ? (double)AS_INT(v) : NAN;
                    }
                    if (!isfinite(d[c])) ok = false;
                }
                if (mode == 4) {
                    double q = d[0] * hi;
                    uint32_t g = ok && q > 0.5 && q < 65535.5 ? (uint32_t)(q + 0.5) : 0u;
                    px[0] = (uint8_t)(g >> 8);
                    px[1] = (uint8_t)g;
                } else {
                    for (int c = 0; c < 2; c++) {
                        double q = d[c] * 64.0 + 32768.0;
                        uint32_t g = ok && q >= 0.0 && q <= 65535.0 ? (uint32_t)(q + 0.5) : 0u;
                        if (!(q >= 0.0 && q <= 65535.0)) ok = false;
                        px[c * 2] = (uint8_t)(g >> 8);
                        px[c * 2 + 1] = (uint8_t)g;
                    }
                    px[4] = 0;
                    px[5] = ok ? 1 : 0;
                }
                continue;
            }
            if (mode == 1) {
                double d;
                if (f32) d = ((const float *)list->items)[i];
                else {
                    Value v = jaiListGet(list, (int)i);
                    d = IS_FLOAT(v) ? AS_FLOAT(v) : IS_INT(v) ? (double)AS_INT(v) : 0.0;
                }
                double t = (d - lo) / (hi - lo);
                uint32_t g = d != d || t > 1.0 ? 65535u : t < 0.0 ? 0u : (uint32_t)(t * 65535.0 + 0.5);
                px[0] = (uint8_t)(g >> 8);
                px[1] = (uint8_t)g;
                continue;
            }
            uint32_t word;
            if (i32) word = ((const uint32_t *)list->items)[i];
            else {
                Value v = jaiListGet(list, (int)i);
                word = IS_INT(v) ? (uint32_t)(uint64_t)AS_INT(v) : 0u;
            }
            if (mode == 2) {
                uint32_t c = idColor(word);
                px[0] = (uint8_t)(c >> 16);
                px[1] = (uint8_t)(c >> 8);
                px[2] = (uint8_t)c;
            } else {
                px[0] = (uint8_t)word;
                px[1] = (uint8_t)(word >> 8);
                px[2] = (uint8_t)(word >> 16);
                if (mode == 3) px[3] = (uint8_t)(word >> 24);
            }
        }
    }
    uLongf zBytes = compressBound((uLong)rawBytes);
    uint8_t *z = malloc(zBytes);
    if (z == NULL || compress2(z, &zBytes, raw, (uLong)rawBytes, 6) != Z_OK) {
        free(raw);
        free(z);
        return jaiThrow(vm.cRuntimeError, "render_png(): compression failed");
    }
    free(raw);
    size_t total = 8 + 25 + (12 + zBytes) + 12;
    uint8_t *png = malloc(total);
    if (png == NULL) {
        free(z);
        return jaiThrow(vm.cRuntimeError, "render_png(): out of memory");
    }
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    memcpy(png, sig, 8);
    uint8_t ihdr[13];
    put32(ihdr, (uint32_t)w);
    put32(ihdr + 4, (uint32_t)h);
    ihdr[8] = mode == 1 || mode == 4 || mode == 5 ? 16 : 8;
    ihdr[9] = mode == 1 || mode == 4 ? 0 : mode == 3 ? 6 : 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    size_t at = 8;
    at += pngChunk(png + at, "IHDR", ihdr, 13);
    at += pngChunk(png + at, "IDAT", z, zBytes);
    at += pngChunk(png + at, "IEND", NULL, 0);
    free(z);
    ObjBytes *b = jaiBytesNew(png, at);
    free(png);
    *out = OBJ_VAL(b);
    return true;
}

static bool nRenderImageEncode(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t w, h, ch, bgr, format;
    double quality;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "render_image_encode(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    if (!jaiArgInt(args[1], 2, "render_image_encode", &w) || !jaiArgInt(args[2], 3, "render_image_encode", &h) ||
        !jaiArgInt(args[3], 4, "render_image_encode", &ch) || !jaiArgInt(args[4], 5, "render_image_encode", &bgr) ||
        !jaiArgInt(args[5], 6, "render_image_encode", &format) ||
        !jaiArgNumber(args[6], 7, "render_image_encode", &quality))
        return false;
    ObjBytes *src = AS_BYTES(args[0]);
    if (w <= 0 || h <= 0 || w > 32768 || h > 32768 || (ch != 1 && ch != 3 && ch != 4) ||
        (size_t)src->length < (size_t)(w * h * ch))
        return jaiThrow(vm.cValueError, "render_image_encode(): %zu bytes do not hold a %lldx%lldx%lld image",
                        (size_t)src->length, (long long)w, (long long)h, (long long)ch);
    size_t capacity = (size_t)(w * h * ch) * 2 + 65536, written = 0;
    uint8_t *buf = malloc(capacity);
    if (buf == NULL) return jaiThrow(vm.cRuntimeError, "render_image_encode(): out of memory");
    bool ok = jaiImageEncode(src->data, (int)w, (int)h, (int)ch, (int)bgr, (int)format, quality, buf, capacity,
                             &written);
    if (!ok) {
        free(buf);
        return jaiThrow(vm.cRuntimeError, "render_image_encode(): the platform image codec could not encode the image");
    }
    ObjBytes *b = jaiBytesNew(buf, written);
    free(buf);
    *out = OBJ_VAL(b);
    return true;
}

static bool nRenderImageSize(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "render_image_size(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    ObjBytes *b = AS_BYTES(args[0]);
    int w = 0, h = 0, ch = 0;
    if (!jaiImageDecodeSize(b->data, b->length, &w, &h, &ch))
        return jaiThrow(vm.cValueError, "render_image_size(): the data is not an image the platform codec can read");
    ObjList *list = jaiListNew(3);
    jaiListPush(list, INT_VAL(w));
    jaiListPush(list, INT_VAL(h));
    jaiListPush(list, INT_VAL(ch));
    *out = OBJ_VAL(list);
    return true;
}

static bool nRenderImageDecode(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t ch, bgr;
    if (!IS_BYTES(args[0]))
        return jaiThrow(vm.cTypeError, "render_image_decode(): expected bytes, got %s", jaiTypeNameStatic(args[0]));
    if (!jaiArgInt(args[1], 2, "render_image_decode", &ch) || !jaiArgInt(args[2], 3, "render_image_decode", &bgr))
        return false;
    ObjBytes *b = AS_BYTES(args[0]);
    int w = 0, h = 0, have = 0;
    if ((ch != 1 && ch != 3 && ch != 4) || !jaiImageDecodeSize(b->data, b->length, &w, &h, &have) || w <= 0 ||
        h <= 0 || w > (1 << 24) || h > (1 << 24) || (uint64_t)w * (uint64_t)h > ((uint64_t)1 << 28))
        return jaiThrow(vm.cValueError, "render_image_decode(): the data is not an image the platform codec can read");
    size_t capacity = (size_t)w * (size_t)h * (size_t)ch;
    uint8_t *buf = malloc(capacity ? capacity : 1);
    if (buf == NULL) return jaiThrow(vm.cRuntimeError, "render_image_decode(): out of memory");
    if (!jaiImageDecode(b->data, b->length, (int)ch, (int)bgr, buf, capacity)) {
        free(buf);
        return jaiThrow(vm.cRuntimeError, "render_image_decode(): the platform image codec could not decode the image");
    }
    ObjBytes *res = jaiBytesNew(buf, capacity);
    free(buf);
    *out = OBJ_VAL(res);
    return true;
}

void jaiRegisterRenderPrimitives(void) {
    jaiRegisterRenderGroundPrimitives();
    jaiDefineNative("__prim__.render_available", nRenderAvailable, 0, 0);
    jaiDefineNative("__prim__.render_raytracing", nRenderRaytracing, 0, 0);
    jaiDefineNative("__prim__.render_cache_dir", nRenderCacheDir, 1, 1);
    jaiDefineNative("__prim__.render_cache_stats", nRenderCacheStats, 0, 0);
    jaiDefineNative("__prim__.render_mesh_new", nRenderMeshNew, 5, 5);
    jaiDefineNative("__prim__.render_mesh_free", nRenderMeshFree, 1, 1);
    jaiDefineNative("__prim__.render_texture_new", nRenderTextureNew, 2, 2);
    jaiDefineNative("__prim__.render_texture_hdr", nRenderTextureHdr, 2, 2);
    jaiDefineNative("__prim__.render_texture_procedural", nRenderTextureProcedural, 4, 4);
    jaiDefineNative("__prim__.render_texture_free", nRenderTextureFree, 1, 1);
    jaiDefineNative("__prim__.render_scene_new", nRenderSceneNew, 0, 0);
    jaiDefineNative("__prim__.render_scene_free", nRenderSceneFree, 1, 1);
    jaiDefineNative("__prim__.render_node_add", nRenderNodeAdd, 2, 2);
    jaiDefineNative("__prim__.render_node_matrix", nRenderNodeMatrix, 3, 3);
    jaiDefineNative("__prim__.render_node_material", nRenderNodeMaterial, 4, 4);
    jaiDefineNative("__prim__.render_node_ids", nRenderNodeIds, 5, 5);
    jaiDefineNative("__prim__.render_node_visible", nRenderNodeVisible, 3, 3);
    jaiDefineNative("__prim__.render_node_instances", nRenderNodeInstances, 6, 6);
    jaiDefineNative("__prim__.render_node_points", nRenderNodePoints, 7, 7);
    jaiDefineNative("__prim__.render_node_remove", nRenderNodeRemove, 2, 2);
    jaiDefineNative("__prim__.render_scene_lights", nRenderSceneLights, 2, 2);
    jaiDefineNative("__prim__.render_scene_env", nRenderSceneEnv, 3, 3);
    jaiDefineNative("__prim__.render_scene_time", nRenderSceneTime, 2, 2);
    jaiDefineNative("__prim__.render_target_window", nRenderTargetWindow, 1, 1);
    jaiDefineNative("__prim__.render_target_offscreen", nRenderTargetOffscreen, 3, 3);
    jaiDefineNative("__prim__.render_target_free", nRenderTargetFree, 1, 1);
    jaiDefineNative("__prim__.render_target_size", nRenderTargetSize, 1, 1);
    jaiDefineNative("__prim__.render_target_settings", nRenderTargetSettings, 2, 2);
    jaiDefineNative("__prim__.render_target_reset", nRenderTargetReset, 1, 1);
    jaiDefineNative("__prim__.render_target_samples", nRenderTargetSamples, 1, 1);
    jaiDefineNative("__prim__.render_frame_begin", nRenderFrameBegin, 1, 1);
    jaiDefineNative("__prim__.render_pass_shadow", nRenderPassShadow, 3, 3);
    jaiDefineNative("__prim__.render_pass_main", nRenderPassMain, 3, 3);
    jaiDefineNative("__prim__.render_pass_post", nRenderPassPost, 2, 2);
    jaiDefineNative("__prim__.render_pass_overlay", nRenderPassOverlay, 6, 6);
    jaiDefineNative("__prim__.render_frame_end", nRenderFrameEnd, 2, 2);
    jaiDefineNative("__prim__.render_capture", nRenderCapture, 2, 2);
    jaiDefineNative("__prim__.render_camera", nRenderCamera, 6, 6);
    jaiDefineNative("__prim__.render_source_intrinsics", nRenderSourceIntrinsics, 1, 1);
    jaiDefineNative("__prim__.render_target_remap", nRenderTargetRemap, 3, 3);
    jaiDefineNative("__prim__.render_copy_bytes", nRenderCopyBytes, 4, 4);
    jaiDefineNative("__prim__.render_batch", nRenderBatch, 12, 12);
    jaiDefineNative("__prim__.render_node_body", nRenderNodeBody, 4, 4);
    jaiDefineNative("__prim__.render_mesh_bounds", nRenderMeshBounds, 1, 1);
    jaiDefineNative("__prim__.render_labels", nRenderLabels, 5, 5);
    jaiDefineNative("__prim__.render_rle", nRenderRle, 5, 5);
    jaiDefineNative("__prim__.render_lidar", nRenderLidar, 6, 6);
    jaiDefineNative("__prim__.render_png", nRenderPng, 6, 7);
    jaiDefineNative("__prim__.render_image_encode", nRenderImageEncode, 7, 7);
    jaiDefineNative("__prim__.render_image_size", nRenderImageSize, 1, 1);
    jaiDefineNative("__prim__.render_image_decode", nRenderImageDecode, 3, 3);
}
