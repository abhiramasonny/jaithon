#: std.render's photoreal modes: raster and path tracer agree on a lit plane, accumulation counts frames,
#: HDR maps decode with their sun split out, linear and procedural textures, and loader texture maps.
from std.algo.codecs import base64_encode
from std.gpu.launch import CPU, GPU, U32, array
from std.io import Path, read_file, write_bytes, write_file
import std.json as json
from std.linalg import quat, transform, vec3
from std.os import temp_dir
from std.render import BASIC, Camera, CameraSensor, EnvironmentMap, Intrinsics, Material, PATHTRACE, RASTER, RenderSettings, Renderer
from std.render import SURFACE_CONCRETE, Scene, Sky, Target, Texture, encode_rgba, has_raytracing, is_available
from std.render import BatchCamera, DatasetWriter, Object3D, Randomization, MeshData, Mesh, GrassField, GrassPreset, Terrain, box, look_at, plane, procedural_textures, sphere
from std.render.dae import parse_dae
from std.render.gltf import parse_gltf
from std.render.obj import load_obj
import std.math as math
from std.time import monotonic_ns
from std.test import assert_eq, assert_near, assert_true

fn _rt() -> bool { return is_available() and has_raytracing() }

fn _png(value: int) -> bytes {
    let px = array(U32, 4, device: CPU)
    for i in 0..4 { px[i] = value }
    return encode_rgba(px, 2, 2)
}

fn _uniform_scene() -> Scene {
    let scene = Scene()
    scene.sky.zenith = [0.2, 0.2, 0.2]
    scene.sky.horizon = [0.2, 0.2, 0.2]
    scene.sky.ground = [0.2, 0.2, 0.2]
    scene.sky.ambient = 1.0
    scene.sky.sun_intensity = 0.0
    scene.update_sky()
    scene.add_mesh(plane(50.0, 50.0), Material([0.5, 0.5, 0.5, 1.0], roughness: 1.0))
    return scene
}

fn _center(mode: int, scene: Scene) -> int {
    let target = Target.offscreen_target(32, 32, 1)
    let r = Renderer(target, mode)
    r.settings.ao = false
    r.settings.bloom = false
    r.settings.vignette = 0.0
    r.settings.sharpen = 0.0
    r.settings.tonemap = 0
    r.render_still(scene, Camera(look_at(vec3(0.0, 0.0, 3.0), vec3(0.0, 0.0, 0.0)), fov_y: 0.5), 64)
    let p = target.capture()[16 * 32 + 16]
    assert_eq(r.samples(), 64)
    target.free()
    return p & 255
}

fn test_settings_and_records_have_the_native_lengths() -> void {
    assert_eq(RenderSettings().record(RASTER).len(), 27)
    assert_eq(Material().record().len(), 35)
    assert_eq(Sky().record().len(), 34)
}

fn test_raster_and_path_tracer_agree_under_a_uniform_sky() -> void {
    if not _rt() { return }
    let scene = _uniform_scene()
    let raster = _center(RASTER, scene)
    let traced = _center(PATHTRACE, scene)
    assert_near(
        float(traced),
        99.0,
        6.0,
        "albedo 0.5 under radiance 0.2 is 0.1, ACES maps it to 99"
    )
    assert_near(float(raster), float(traced), 6.0)
    scene.free()
}

fn _rgbe() -> bytes {
    var data: list[int] = []
    for ch in "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n" { data.push(ord(ch)) }
    for y in 0..4 {
        for x in 0..8 {
            if y == 0 and x == 4 {
                data.extend([128, 128, 128, 128 + 12])
            } else {
                data.extend([128, 128, 128, 129])
            }
        }
    }
    return bytes(data)
}

fn test_hdr_maps_decode_and_split_out_the_sun() -> void {
    if not is_available() { return }
    let env = EnvironmentMap(_rgbe(), 10.0)
    assert_eq((env.width, env.height), (8, 4))
    assert_true(env.has_sun())
    let d = env.sun_direction
    assert_true(d.z < -0.9, "row 0 is near the zenith, so the light points down")
    let plain = EnvironmentMap(_rgbe(), 0.0)
    assert_true(not plain.has_sun())
}

fn test_linear_textures_skip_the_srgb_decode() -> void {
    if not _rt() { return }
    for (srgb, want) in [(true, 154), (false, 206)] {
        let scene = Scene()
        let tex = Texture(_png(0xFF808080), srgb)
        scene.add_mesh(plane(10.0, 10.0), Material([1.0, 1.0, 1.0, 1.0], texture: tex, unlit: true))
        let target = Target.offscreen_target(16, 16, 1)
        let r = Renderer(target, BASIC)
        r.render(
            scene,
            Camera(look_at(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, 0.0)), fov_y: 0.5),
            wait: true
        )
        let p = target.capture()[8 * 16 + 8]
        assert_near(float(p & 255), float(want), 3.0)
        target.free()
        scene.free()
    }
}

fn test_procedural_textures_render() -> void {
    if not _rt() { return }
    let t = procedural_textures(SURFACE_CONCRETE, 64)
    assert_eq(t.len(), 3)
    let scene = Scene()
    scene.add_mesh(
        plane(10.0, 10.0),
        Material(
            [1.0, 1.0, 1.0, 1.0],
            texture: t[0],
            normal_texture: t[1],
            metallic_roughness_texture: t[2]
        )
    )
    let target = Target.offscreen_target(16, 16, 1)
    let r = Renderer(target, RASTER)
    r.render(
        scene,
        Camera(look_at(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, 0.0)), fov_y: 0.5),
        wait: true
    )
    let p = target.capture()[8 * 16 + 8]
    assert_true(p & 255 > 10, "the concrete is lit")
    target.free()
    scene.free()
}

fn test_gltf_reads_every_texture_map_and_extension() -> void {
    let uri = "data:image/png;base64," + base64_encode(_png(0xFF00FF00).to_list())
    let one = [0, 0, 128, 63]
    var pos: list[int] = []
    for v in [[0, 0, 0], [1, 0, 0], [0, 1, 0]] {
        for c in v { pos.extend(if c == 1 { one } else { [0, 0, 0, 0] }) }
    }
    let buf = "data:application/octet-stream;base64," + base64_encode(pos)
    let text = """{"asset": {"version": "2.0"},
      "buffers": [{"uri": "BUF", "byteLength": 36}],
      "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
      "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
      "images": [{"uri": "URI"}], "textures": [{"source": 0}],
      "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
        "metallicRoughnessTexture": {"index": 0}}, "normalTexture": {"index": 0, "scale": 0.5},
        "occlusionTexture": {"index": 0, "strength": 0.7}, "emissiveTexture": {"index": 0},
        "alphaMode": "MASK", "alphaCutoff": 0.3, "doubleSided": true,
        "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.1}}}],
      "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
      "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}""".replace("URI", uri).replace("BUF", buf)
    let doc = parse_gltf(text)
    assert_eq(doc.parts.len(), 1)
    let m = doc.parts[0].material
    for t in [
        m.base_color_texture,
        m.metallic_roughness_texture,
        m.normal_texture,
        m.occlusion_texture,
        m.emissive_texture,
    ] {
        assert_true(t is not null)
    }
    assert_eq(
        (m.normal_scale, m.occlusion_strength, m.alpha_mode, m.alpha_cutoff, m.double_sided),
        (0.5, 0.7, "mask", 0.3, true)
    )
    assert_eq((m.clearcoat, m.clearcoat_roughness), (1.0, 0.1))
}

fn test_collada_and_mtl_textures_load_from_disk() -> void {
    let dir = Path(temp_dir()).join("jai_render_textures")
    dir.mkdir(parents: true, exist_ok: true)
    write_bytes(dir.join("cf.png").to_str(), _png(0xFF202020))
    let dae = """<COLLADA><asset><up_axis>Z_UP</up_axis></asset>
      <library_images><image id="cf_png"><init_from>cf.png</init_from></image></library_images>
      <library_effects><effect id="cf-effect"><profile_COMMON>
        <newparam sid="cf-surface"><surface type="2D"><init_from>cf_png</init_from></surface></newparam>
        <newparam sid="cf-sampler"><sampler2D><source>cf-surface</source></sampler2D></newparam>
        <technique sid="common"><phong><diffuse><texture texture="cf-sampler" texcoord="UV"/></diffuse>
        <shininess><float>50</float></shininess></phong></technique>
      </profile_COMMON></effect></library_effects>
      <library_materials><material id="cf-material" name="cf"><instance_effect url="#cf-effect"/></material></library_materials>
      <library_geometries><geometry id="g"><mesh>
        <source id="p"><float_array count="9">0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor source="#pa" count="3" stride="3"/></technique_common></source>
        <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
        <triangles material="cf" count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="s"><node id="n"><instance_geometry url="#g">
        <bind_material><technique_common><instance_material symbol="cf" target="#cf-material"/></technique_common></bind_material>
      </instance_geometry></node></visual_scene></library_visual_scenes>
      <scene><instance_visual_scene url="#s"/></scene></COLLADA>"""
    let model = parse_dae(dae, dir.to_str())
    assert_eq(model.parts.len(), 1)
    let m = model.parts[0].material
    assert_true(m.base_color_texture is not null, "the diffuse texture was followed to cf.png")
    assert_near(m.roughness, (2.0 / 52.0) ** 0.5, 1e-9)
    write_file(
        dir.join("t.mtl").to_str(),
        "newmtl a\nKd 1 1 1\nmap_Kd -s 1 1 1 cf.png\nmap_Bump cf.png\nPc 0.5\n"
    )
    write_file(
        dir.join("t.obj").to_str(),
        "mtllib t.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl a\nf 1 2 3\n"
    )
    let obj = load_obj(dir.join("t.obj").to_str())
    let om = obj.parts[0].material
    assert_true(om.base_color_texture is not null and om.normal_texture is not null)
    assert_near(om.clearcoat, 0.5, 1e-12)
}

fn test_terrain_is_flat_in_the_work_area_and_hilly_beyond() -> void {
    let t = Terrain(height: 6.0, flat_radius: 20.0, flat_blend: 30.0)
    assert_eq(t.height_at(3.0, -4.0), 0.0)
    var spread = 0.0
    for k in 0..20 { spread = max(spread, abs(t.height_at(200.0 + 9.0 * k, -150.0))) }
    assert_true(spread > 0.5, "the hills rise away from the work area")
    assert_near(
        t.height_at(220.0, 40.0),
        Terrain(height: 6.0, flat_radius: 20.0, flat_blend: 30.0).height_at(220.0, 40.0),
        0.0
    )
}

fn test_grass_tiles_follow_the_camera_and_keep_pads_bare() -> void {
    if not _rt() { return }
    let scene = Scene()
    let t = Terrain(size: 200.0, resolution: 64)
    let m = t.mesh()
    assert_eq(m.triangle_count, 63 * 63 * 2)
    let preset = GrassPreset(0.08, 0.004, 400.0, near: 4.0, radius: 9.0)
    let field = GrassField(scene, t, preset, exclude: [0.0, 0.0, 1.5, 1.5], tile: 3.0)
    let built = field.update(vec3(0.0, 0.0, 1.0), wait: true)
    assert_true(built > 20 and field.triangle_count() > 1000)
    assert_eq(field.update(vec3(0.2, 0.1, 1.0), wait: true), 0, "a small move keeps every tile")
    let t0 = monotonic_ns()
    let _quick = field.update(vec3(60.0, 0.0, 1.0))
    assert_true((monotonic_ns() - t0) / 1e6 < 50.0, "an update never waits for tile builds")
    assert_true(field.pending() > 0, "the far tiles build in the background")
    let moved = field.update(vec3(60.0, 0.0, 1.0), wait: true)
    assert_true(moved > 0 and field.pending() == 0, "waiting swaps every finished tile in")
    let _back = field.update(vec3(0.0, 0.0, 1.0), wait: true)
    scene.add(m, Material([0.9, 0.1, 0.9, 1.0], unlit: true))
    let k = Intrinsics(64, 64, 40.0, 40.0, 31.5, 31.5)
    let cam = CameraSensor(k, rgb: false, segmentation: true)
    cam.render(scene, look_at(vec3(0.0, 0.0, 2.5), vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0)))
    let ids = cam.instances()
    let terrain_id = scene.nodes[scene.nodes.len() - 1].index + 1
    assert_eq(ids[32 * 64 + 32], terrain_id, "the pad area shows bare ground")
    field.clear()
    assert_eq(field.triangle_count(), 0)
    scene.free()
}

fn _holes() -> bytes {
    let px = array(U32, 4, device: CPU)
    for i in 0..4 { px[i] = if i == 0 or i == 3 { 0x00FFFFFF } else { 0xFF3070F0 } }
    return encode_rgba(px, 2, 2, alpha: true)
}

fn test_alpha_masked_parts_are_holes_for_ids_and_both_photoreal_modes() -> void {
    if not _rt() { return }
    let scene = Scene()
    scene.sky.sun_direction = vec3(0.0, 0.0, -1.0)
    scene.update_sky()
    let tex = Texture(_holes())
    let n = scene.add_mesh(
        plane(2.0, 2.0, 2.0),
        Material([1.0, 1.0, 1.0, 1.0], texture: tex, alpha_mode: "mask")
    )
    let k = Intrinsics(64, 64, 64.0, 64.0, 31.5, 31.5)
    let cam = CameraSensor(k, rgb: false, segmentation: true)
    let pose = look_at(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0))
    cam.render(scene, pose)
    let ids = cam.instances()
    var holes = 0
    var solid = 0
    for v in [16, 48] {
        for u in [16, 48] {
            if ids[v * 64 + u] == 0 {
                holes += 1
            } elif ids[v * 64 + u] == n.index + 1 {
                solid += 1
            }
        }
    }
    assert_eq((holes, solid), (2, 2), "two quadrants are cut out")
    scene.add_mesh(
        plane(8.0, 8.0),
        Material([0.1, 0.9, 0.1, 1.0], unlit: true),
        transform(quat(), vec3(0.0, 0.0, -1.0))
    )
    let target = Target.offscreen_target(64, 64, 1)
    let view = Camera(
        look_at(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0)),
        fov_y: 0.9
    )
    for mode in [RASTER, PATHTRACE] {
        let r = Renderer(target, mode)
        r.settings.ao = false
        r.render_still(scene, view, 8)
        let shot = target.capture()
        var orange = 0
        var green = 0
        for v in [16, 48] {
            for u in [16, 48] {
                let p = shot[v * 64 + u]
                let r = p & 255
                let g = p >> 8 & 255
                if r > g + 20 { orange += 1 } elif g > r + 40 { green += 1 }
            }
        }
        assert_eq(
            (orange, green),
            (2, 2),
            f"mode {mode} shows the floor through the cut-out quadrants"
        )
    }
    target.free()
    scene.free()
}

fn _marker_scene() -> Scene {
    let scene = Scene()
    scene.sky.zenith = [0.02, 0.02, 0.02]
    scene.sky.horizon = [0.02, 0.02, 0.02]
    scene.sky.ground = [0.02, 0.02, 0.02]
    scene.sky.sun_intensity = 0.0
    scene.update_sky()
    for (i, p) in [vec3(4.0, 0.8, 0.5), vec3(5.0, -1.2, -0.6), vec3(3.5, 0.0, 0.0)].enumerate() {
        let n = scene.add_mesh(
            sphere(0.12, 32, 16),
            Material([1.0, 1.0, 1.0, 1.0], unlit: true),
            transform(quat(), p)
        )
        n.set_ids(i + 1)
    }
    return scene
}

fn _centroids(cam: CameraSensor, w: int, h: int) -> list[list[float]] {
    let rgb = cam.rgb()
    let ids = cam.instances()
    var out: list[list[float]] = []
    for id in 1..4 {
        var sx = 0.0
        var sy = 0.0
        var n = 0.0
        var bx = 0.0
        var by = 0.0
        var bn = 0.0
        for v in 0..h {
            for u in 0..w {
                let i = v * w + u
                let lum = float(rgb[i] & 255)
                if ids[i] == id {
                    sx += u
                    sy += v
                    n += 1.0
                }
                if lum > 60.0 and ids[i] == id {
                    bx += u * lum
                    by += v * lum
                    bn += lum
                }
            }
        }
        out.push([sx / n, sy / n, bx / bn, by / bn])
    }
    return out
}

fn test_photoreal_sensors_line_up_with_segmentation_with_and_without_distortion() -> void {
    if not _rt() { return }
    let scene = _marker_scene()
    let pose = look_at(vec3(0.0, 0.0, 0.0), vec3(4.0, 0.0, 0.0))
    for k in [
        Intrinsics(160, 120, 120.0, 118.0, 81.5, 58.0),
        Intrinsics(160, 120, 120.0, 118.0, 81.5, 58.0, -0.25, 0.08),
    ] {
        for mode in [RASTER, PATHTRACE] {
            let cam = CameraSensor(k, rgb: true, segmentation: true, mode: mode, spp: 16)
            cam.settings.bloom = false
            cam.render(scene, pose)
            for c in _centroids(cam, 160, 120) {
                assert_near(c[2], c[0], 0.35, f"mode {mode} color matches ids in x")
                assert_near(c[3], c[1], 0.35, f"mode {mode} color matches ids in y")
            }
            cam.free()
        }
    }
    scene.free()
}

fn test_sensor_noise_is_repeatable_per_seed() -> void {
    if not _rt() { return }
    let scene = _uniform_scene()
    let k = Intrinsics(64, 48, 50.0, 50.0, 31.5, 23.5)
    let pose = look_at(vec3(0.0, 0.0, 3.0), vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0))
    var images: list[list[int]] = []
    for seed in [3, 3, 4] {
        let cam = CameraSensor(k, mode: RASTER, spp: 2)
        cam.settings.noise_shot = 0.02
        cam.settings.noise_read = 0.01
        cam.settings.noise_seed = seed
        cam.render(scene, pose)
        images.push([cam.rgb()[i] for i in 0..64 * 48])
        cam.free()
    }
    assert_eq(images[0], images[1], "the same seed repeats")
    assert_true(images[0] != images[2], "another seed differs")
    var mean = 0.0
    var sq = 0.0
    for p in images[0] {
        let g = float(p >> 8 & 255)
        mean += g
        sq += g * g
    }
    mean /= 64.0 * 48.0
    let sd = (sq / (64.0 * 48.0) - mean * mean) ** 0.5
    assert_true(sd > 2.0 and sd < 30.0, f"noise is visible but bounded, sd {sd}")
    scene.free()
}

fn _pan(t: float) -> transform {
    let yaw = 2.0 * t
    return transform(quat(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)), vec3(0.0, 0.0, 1.0))
}

fn _row_x(ids: array[any], v: int) -> float {
    var s = 0.0
    var n = 0.0
    for u in 0..128 {
        if ids[v * 128 + u] == 7 {
            s += u
            n += 1.0
        }
    }
    return s / max(n, 1.0)
}

fn test_rolling_shutter_slants_a_pole_by_the_pan_during_readout() -> void {
    if not is_available() { return }
    let scene = Scene()
    let pole = scene.add_mesh(
        box(0.1, 0.1, 6.0),
        Material([1.0, 1.0, 1.0, 1.0], unlit: true),
        transform(quat(), vec3(5.0, 0.0, 1.0))
    )
    pole.set_ids(7)
    let k = Intrinsics(128, 96, 100.0, 100.0, 63.5, 47.5)
    let cam = CameraSensor(k, rgb: false, segmentation: true)
    cam.render_rolling(scene, _pan, 0.0, 0.02, bands: 24)
    let ids = cam.instances()
    let top = _row_x(ids, 2)
    let bottom = _row_x(ids, 93)
    let expect = 100.0 * 2.0 * 0.02 * (93.0 - 2.0) / 96.0
    assert_near(
        abs(top - bottom),
        expect,
        1.2,
        "the pole leans by focal length times pan rate times readout"
    )
    scene.free()
}

fn _blade_scene() -> Scene {
    let scene = Scene()
    scene.sky.zenith = [0.02, 0.02, 0.02]
    scene.sky.horizon = [0.02, 0.02, 0.02]
    scene.sky.ground = [0.02, 0.02, 0.02]
    scene.sky.sun_intensity = 0.0
    scene.sky.wind = [8.0, 0.0]
    scene.sky.gust = 0.0
    scene.update_sky()
    let pos = [-0.05, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05, 0.0, 1.0, -0.05, 0.0, 1.0]
    let uv = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    let nrm = [0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0]
    scene.add_mesh(
        MeshData(pos, [0, 1, 2, 0, 2, 3], nrm, uv),
        Material([1.0, 1.0, 1.0, 1.0], unlit: true, wind: 3.0)
    )
    return scene
}

fn _tip_x(px: array[any], w: int, h: int) -> float {
    var s = 0.0
    var n = 0.0
    for v in 0..h // 6 {
        for u in 0..w {
            if px[v * w + u] & 255 > 100 {
                s += u
                n += 1.0
            }
        }
    }
    return s / max(n, 1.0)
}

fn test_wind_moves_the_same_geometry_in_raster_and_the_path_tracer() -> void {
    if not _rt() { return }
    let scene = _blade_scene()
    let target = Target.offscreen_target(96, 96, 1)
    let view = Camera(look_at(vec3(0.0, -2.0, 0.5), vec3(0.0, 0.0, 0.5)), fov_y: 0.7)
    var tips: list[float] = []
    for t in [0.0, 0.9] {
        scene.set_time(t)
        for mode in [RASTER, PATHTRACE] {
            let r = Renderer(target, mode)
            r.settings.ao = false
            r.settings.bloom = false
            r.render_still(scene, view, 8)
            tips.push(_tip_x(target.capture(), 96, 96))
        }
    }
    assert_near(tips[0], tips[1], 1.0, "raster and path tracer agree at t 0")
    assert_near(tips[2], tips[3], 1.0, "raster and path tracer agree at t 0.9")
    assert_true(abs(tips[2] - tips[0]) > 1.5, "the blade tip moved with the wind")
    target.free()
    scene.free()
}

fn _batch_world(n: int, box_at: fn(int) -> vec3, cam_y: fn(int) -> float) -> list[any] {
    let scene = Scene()
    scene.add_mesh(plane(40.0, 40.0)).set_ids(1, 1)
    let b = scene.add_mesh(box(0.8, 0.8, 0.8))
    b.set_ids(7, 3)
    b.bind_body(0)
    let bodies = array(transform, n, device: GPU)
    let cams = array(transform, n, device: GPU)
    for w in 0..n {
        bodies[w] = transform(quat(), box_at(w))
        cams[w] = transform(quat(), vec3(0.0, cam_y(w), 0.5))
    }
    return [scene, bodies, cams]
}

fn test_batch_cameras_render_each_world_from_its_own_pose() -> void {
    if not is_available() { return }
    let n = 3
    let wd = _batch_world(n, |w| vec3(3.0 + w, 0.0, 0.5), |w| if w == 2 { 5.0 } else { 0.0 })
    let k = Intrinsics(32, 32, 30.0, 30.0, 15.5, 15.5)
    let cams = BatchCamera(k, n, depth: true, segmentation: true, semantic: true)
    cams.render(wd[0], wd[2], bodies: wd[1], bodies_per_world: 1)
    let center = 16 * 32 + 16
    for w in 0..2 {
        assert_near(cams.depth()[w * 1024 + center], 2.6 + w, 0.02, f"world {w} sees its own box")
        assert_eq(cams.instances()[w * 1024 + center], 7)
        assert_eq(cams.classes()[w * 1024 + center], 3)
    }
    assert_eq(cams.instances()[2 * 1024 + center], 0)
    assert_eq(cams.classes()[2 * 1024 + 31 * 32 + 16], 1)
    assert_true(cams.depth()[2 * 1024 + center] > 1000.0, "world 2 looks past its box")
    wd[0].free()
}

fn test_batch_shadows_stay_inside_their_world() -> void {
    if not _rt() { return }
    let scene = Scene()
    scene.sky.sun_direction = vec3(0.0, 0.0, -1.0)
    scene.update_sky()
    scene.add_mesh(plane(40.0, 40.0), Material([0.8, 0.8, 0.8, 1.0]))
    scene.add_mesh(box(1.5, 1.5, 0.1)).bind_body(0)
    let bodies = array(transform, 2, device: GPU)
    let cams = array(transform, 2, device: GPU)
    bodies[0] = transform(quat(), vec3(4.0, 0.0, 1.5))
    bodies[1] = transform(quat(), vec3(4.0, 30.0, 1.5))
    let down = quat.from_axis_angle(vec3(0.0, 1.0, 0.0), 0.45)
    for w in 0..2 { cams[w] = transform(down, vec3(0.0, 0.0, 1.2)) }
    let k = Intrinsics(64, 64, 40.0, 40.0, 31.5, 31.5)
    let lit = BatchCamera(k, 2, shadows: true, world_extent: 80.0)
    lit.render(scene, cams, bodies: bodies, bodies_per_world: 1)
    let px = k.project_world(cams[0], vec3(4.0, 0.0, 0.0)) ?? [0.0, 0.0]
    let at = int(px[1]) * 64 + int(px[0])
    let a = lit.rgb()[at] & 255
    let b = lit.rgb()[4096 + at] & 255
    assert_true(a + 40 < b, f"the occluder shades its own world only ({a} vs {b})")
    scene.free()
}

fn test_batch_randomization_is_seeded_and_reports_intrinsics() -> void {
    if not is_available() { return }
    let n = 4
    let wd = _batch_world(n, |_w| vec3(3.0, 0.3, 0.5), |_w| 0.0)
    let k = Intrinsics(48, 48, 40.0, 40.0, 23.5, 23.5)
    let r = Randomization(focal: [0.7, 1.3], principal: 4.0, value: 0.5, hue: 0.3)
    let seeds = array(U32, n, device: GPU)
    for w in 0..n { seeds[w] = if w < 2 { 11 } else { 20 + w } }
    let cams = BatchCamera(k, n, segmentation: true)
    cams.render(wd[0], wd[2], bodies: wd[1], bodies_per_world: 1, randomize: r, seeds: seeds)
    let rgb = cams.rgb()
    var same = true
    var differs = false
    for i in 0..48 * 48 {
        if rgb[i] != rgb[2304 + i] { same = false }
        if rgb[i] != rgb[2 * 2304 + i] { differs = true }
    }
    assert_true(same, "equal seeds give equal images")
    assert_true(differs, "different seeds give different images")
    assert_true(
        abs(cams.intrinsics_of(2).fx - cams.intrinsics_of(3).fx) > 0.01,
        "focal lengths vary"
    )
    for w in 0..n {
        let kw = cams.intrinsics_of(w)
        let edge = kw.project_world(wd[2][w], vec3(2.6, 0.3 - 0.38, 0.5)) ?? [0.0, 0.0]
        let inside = int(edge[1]) * 48 + int(edge[0]) - 1
        let outside = int(edge[1]) * 48 + int(edge[0]) + 2
        assert_eq(cams.instances()[w * 2304 + inside], 7)
        assert_true(
            cams.instances()[w * 2304 + outside] != 7,
            f"world {w} box edge sits where its intrinsics say"
        )
    }
    wd[0].free()
}

fn test_batch_flow_and_normals() -> void {
    if not is_available() { return }
    let wd = _batch_world(1, |_w| vec3(4.0, 0.0, 0.5), |_w| 0.0)
    let k = Intrinsics(64, 64, 50.0, 50.0, 31.5, 31.5)
    let cams = BatchCamera(k, 1, normals: true, flow: true)
    cams.render(wd[0], wd[2], bodies: wd[1], bodies_per_world: 1)
    wd[1][0] = transform(quat(), vec3(4.0, -0.2, 0.5))
    cams.render(wd[0], wd[2], bodies: wd[1], bodies_per_world: 1)
    let at = 32 * 64 + 34
    let expect = 50.0 * 0.2 / 3.6
    assert_near(cams.flow()[at * 2], expect, 0.3, "box moved right in the image")
    assert_near(cams.flow()[at * 2 + 1], 0.0, 0.2)
    assert_near(cams.flow()[(63 * 64 + 5) * 2], 0.0, 0.05, "the static floor has no flow")
    let nz = cams.normals()[at]
    assert_true(nz >> 16 & 255 < 10, "the box face looks back at the camera (-z)")
    let nf = cams.normals()[63 * 64 + 5]
    assert_true(nf >> 8 & 255 < 10, "the floor faces up (-y in the optical frame)")
    wd[0].free()
}

fn test_dataset_writer_coco_and_kitti_match_the_geometry() -> void {
    if not is_available() { return }
    let scene = Scene()
    scene.add_mesh(plane(40.0, 40.0)).set_ids(1, 1)
    let mesh = Mesh(box(0.8, 0.8, 0.8))
    let b = scene.add(mesh)
    b.set_ids(7, 2)
    b.bind_body(0)
    let bodies = array(transform, 1, device: GPU)
    let cams = array(transform, 1, device: GPU)
    bodies[0] = transform(quat(), vec3(4.0, 0.0, 0.5))
    cams[0] = transform(quat(), vec3(0.0, 0.0, 0.5))
    let k = Intrinsics(64, 64, 50.0, 50.0, 31.5, 31.5)
    let cam = BatchCamera(k, 1, depth: true, segmentation: true, semantic: true, flow: true)
    cam.render(scene, cams, bodies: bodies, bodies_per_world: 1)
    let root = f"{temp_dir()}/jai_dataset_{monotonic_ns()}"
    let wr = DatasetWriter(root, {1: "ground", 2: "crate"})
    wr.write(cam, 0, [Object3D.of_mesh(mesh, bodies[0], 7, 2, "Crate")])
    wr.close()
    let doc = json.parse(read_file(f"{root}/annotations.json"))
    var crate: any = null
    for a in doc["annotations"] {
        if a["category_id"] == 2 { crate = a }
    }
    assert_true(crate is not null, "the crate is annotated")
    let e = 50.0 * 0.4 / 3.6
    assert_near(float(crate["bbox"][0]), 31.5 - e, 1.0)
    assert_near(float(crate["bbox"][2]), 2.0 * e, 1.5)
    var runs = 0
    for c in crate["segmentation"]["counts"] { runs += c }
    assert_eq(runs, 64 * 64)
    let line = read_file(f"{root}/kitti/label_2/000000.txt").split("\n")[0].split(" ")
    assert_eq(line[0], "Crate")
    assert_near(float(line[8]), 0.8, 0.01, "height")
    assert_near(float(line[11]), 0.0, 0.01, "x")
    assert_near(float(line[12]), 0.4, 0.01, "y is the bottom, down from the camera")
    assert_near(float(line[13]), 4.0, 0.01, "z")
    assert_near(float(line[14]), -1.57, 0.01, "heading along the optical axis")
    assert_true(Path(f"{root}/kitti/depth_2/000000.png").exists(), "depth written")
    assert_true(Path(f"{root}/kitti/flow/000000.png").exists(), "flow written")
    assert_true(
        read_file(f"{root}/kitti/calib/000000.txt").starts_with("P0: 50.00 0.00 31.50"),
        "calib"
    )
    scene.free()
}

fn test_batch_textures_and_texture_randomization() -> void {
    if not is_available() { return }
    let scene = Scene()
    scene.add_mesh(
        plane(40.0, 40.0),
        Material([1.0, 1.0, 1.0, 1.0], unlit: true, texture: Texture(_png(0xFF00FF00)))
    )
    let b = scene.add_mesh(box(0.8, 0.8, 0.8), Material([1.0, 1.0, 1.0, 1.0], unlit: true))
    b.bind_body(0, random_texture: true)
    let n = 16
    let bodies = array(transform, n, device: GPU)
    let cams = array(transform, n, device: GPU)
    let seeds = array(U32, n, device: GPU)
    for w in 0..n {
        bodies[w] = transform(quat(), vec3(3.0, 0.0, 0.5))
        cams[w] = transform(quat(), vec3(0.0, 0.0, 0.5))
        seeds[w] = if w < 2 { 5 } else { 100 + w }
    }
    let r = Randomization(
        value: 0.0,
        hue: 0.0,
        textures: [Texture(_png(0xFF0000FF)), Texture(_png(0xFFFF0000))]
    )
    let k = Intrinsics(32, 32, 30.0, 30.0, 15.5, 15.5)
    let cam = BatchCamera(k, n)
    cam.render(scene, cams, bodies: bodies, bodies_per_world: 1, randomize: r, seeds: seeds)
    let rgb = cam.rgb()
    let floor = rgb[31 * 32 + 16]
    assert_true(floor >> 8 & 255 > 200 and floor & 255 < 40, "the floor shows its green texture")
    var reds = 0
    var blues = 0
    for w in 0..n {
        let c = rgb[w * 1024 + 16 * 32 + 16]
        if c & 255 > 200 and c >> 16 & 255 < 40 { reds += 1 }
        if c >> 16 & 255 > 200 and c & 255 < 40 { blues += 1 }
    }
    assert_eq(reds + blues, n, "every box wears one pool texture")
    assert_true(reds > 0 and blues > 0, f"seeds pick both textures ({reds} red, {blues} blue)")
    assert_eq(rgb[16 * 32 + 16], rgb[1024 + 16 * 32 + 16], "equal seeds pick the same texture")
    scene.free()
}
