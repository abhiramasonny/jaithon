#: std.render: pose and intrinsics math, frame graph, shapes and PNG everywhere; on Metal, depth, marker
#: projection, segmentation, instancing, textures, glTF models, capture and lidar against analytic ranges.
from std.gpu.launch import CPU, F32, GPU, U32, array
from std.linalg import mat44, quat, transform, vec3, vec4
from std.render import Camera, CameraSensor, FrameGraph, Intrinsics, Lidar, Material, Mesh, Renderer
from std.render import Scene, Target, Texture, box, cache_stats, capsule, cylinder, encode_depth, encode_ids, encode_rgba
from std.render import grid, has_raytracing, is_available, load_model, look_at, plane, pose16, sphere
from std.io import Path
from std.os import cwd, exe_path
import std.math
from std.test import assert_eq, assert_near, assert_throws, assert_true

let _INF: float = float("inf")

fn _k() -> Intrinsics { return Intrinsics(320, 240, 260.0, 250.0, 150.25, 130.5) }

fn test_project_on_axis_lands_on_principal_point() -> void {
    let p = _k().project(vec3(3.0, 0.0, 0.0)) ?? [0.0, 0.0]
    assert_near(p[0], 150.25, 1e-9)
    assert_near(p[1], 130.5, 1e-9)
}

fn test_project_follows_the_pinhole_model() -> void {
    let p = _k().project(vec3(2.0, -0.5, 0.25)) ?? [0.0, 0.0]
    assert_near(p[0], 260.0 * 0.25 + 150.25, 1e-9)
    assert_near(p[1], 250.0 * -0.125 + 130.5, 1e-9)
    assert_true(_k().project(vec3(-1.0, 0.0, 0.0)) is null)
}

fn test_ray_inverts_project() -> void {
    let k = _k()
    let r = k.ray(40.0, 200.0)
    let p = k.project(r * 7.0) ?? [0.0, 0.0]
    assert_near(p[0], 40.0, 1e-3)
    assert_near(p[1], 200.0, 1e-3)
}

fn test_project_world_uses_the_pose() -> void {
    let pose = transform(quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 1.5707964), vec3(1.0, 2.0, 0.0))
    let p = _k().project_world(pose, vec3(1.0, 5.0, 0.0)) ?? [0.0, 0.0]
    assert_near(p[0], 150.25, 1e-3)
    assert_near(p[1], 130.5, 1e-3)
}

fn test_plumb_bob_distortion() -> void {
    let k = Intrinsics(100, 100, 50.0, 50.0, 49.5, 49.5, 0.1, 0.01, 0.001, 0.002, 0.0)
    let d = k.distort(0.5, -0.2)
    let r2 = 0.29
    let radial = 1.0 + 0.1 * r2 + 0.01 * r2 * r2
    assert_near(d[0], 0.5 * radial + 2.0 * 0.001 * 0.5 * -0.2 + 0.002 * (r2 + 0.5), 1e-12)
    assert_near(d[1], -0.2 * radial + 0.001 * (r2 + 0.08) + 2.0 * 0.002 * 0.5 * -0.2, 1e-12)
    assert_true(k.distorted())
    assert_true(not _k().distorted())
}

fn test_from_fov_and_look_at() -> void {
    let k = Intrinsics.from_fov(640, 480, 1.2)
    assert_near(k.hfov(), 1.2, 1e-9)
    let pose = look_at(vec3(0.0, 0.0, 0.0), vec3(0.0, 3.0, 0.0))
    let fwd = pose.q.rotate(vec3(1.0, 0.0, 0.0))
    assert_near(fwd.y, 1.0, 1e-5)
    let up = pose.q.rotate(vec3(0.0, 0.0, 1.0))
    assert_near(up.z, 1.0, 1e-5)
    let m = pose16(transform(quat(), vec3(1.0, 2.0, 3.0)))
    assert_eq([m[3], m[7], m[11]], [1.0, 2.0, 3.0])
}

fn test_frame_graph_orders_by_dependency_and_rejects_cycles() -> void {
    let g = FrameGraph()
    g.add("post", |f| f.post_pass(), after: ["main"])
    g.add("main", |f| f.main_pass(), after: ["shadow"])
    g.add("shadow", |f| f.shadow_pass())
    assert_eq(g.order(), ["shadow", "main", "post"])
    assert_eq(FrameGraph.standard().order(), ["shadow", "main", "post"])
    g.add("shadow", |f| f.shadow_pass(), after: ["post"])
    assert_throws(ValueError, || g.order())
}

fn test_shapes() -> void {
    assert_eq(box().triangle_count(), 12)
    let (lo, hi) = box(2.0, 4.0, 6.0).bounds()
    assert_eq(lo, [-1.0, -2.0, -3.0])
    assert_eq(hi, [1.0, 2.0, 3.0])
    let (slo, shi) = sphere(2.0, 16, 8).bounds()
    assert_near(shi[2], 2.0, 1e-9)
    assert_near(slo[2], -2.0, 1e-9)
    let (clo, chi) = capsule(0.5, 2.0).bounds()
    assert_near(chi[2], 1.5, 1e-9)
    assert_near(clo[2], -1.5, 1e-9)
    assert_eq(cylinder(1.0, 1.0, 8).vertex_count(), 2 * 9 + 2 * 10)
    assert_eq(grid(4.0, 1.0).indices.len(), 5 * 4)
}

fn test_png_encoding_headers() -> void {
    let px = array(U32, 6, device: CPU)
    px[0] = 0xFF0000FF
    let rgba = encode_rgba(px, 3, 2)
    assert_eq(rgba.slice(0, 8).to_list(), [137, 80, 78, 71, 13, 10, 26, 10])
    assert_eq(rgba.slice(16, 24).to_list(), [0, 0, 0, 3, 0, 0, 0, 2])
    assert_eq(rgba[24], 8)
    let depth = array(F32, 4, device: CPU)
    let d = encode_depth(depth, 2, 2, 0.0, 1.0)
    assert_eq(d[24], 16)
    assert_eq(d[25], 0)
    assert_eq(encode_ids(px, 3, 2)[25], 2)
}

fn _gpu() -> bool { return is_available() }

fn _floor_scene() -> Scene {
    let scene = Scene()
    scene.add_mesh(plane(40.0, 40.0))
    return scene
}

fn test_depth_of_a_plane_at_a_known_distance() -> void {
    if not _gpu() { return }
    let scene = _floor_scene()
    defer { scene.free() }
    let k = Intrinsics(160, 120, 120.0, 120.0, 79.5, 59.5)
    let cam = CameraSensor(k, rgb: false, depth: true)
    for h in [0.75, 2.5, 9.0] {
        cam.render(scene, look_at(vec3(0.3, -0.2, h), vec3(0.3, -0.2, 0.0)))
        let depth = cam.depth()
        for (u, v) in [(0, 0), (79, 59), (159, 119), (20, 100)] {
            assert_near(depth[v * 160 + u], h, h * 2e-6, f"pixel {u},{v} at height {h}")
        }
    }
}

fn test_depth_of_a_tilted_plane_matches_the_ray_distance() -> void {
    if not _gpu() { return }
    let scene = _floor_scene()
    defer { scene.free() }
    let k = Intrinsics(128, 96, 100.0, 100.0, 63.5, 47.5)
    let cam = CameraSensor(k, rgb: false, depth: true)
    let pose = look_at(vec3(0.0, 0.0, 2.0), vec3(4.0, 0.0, 0.0))
    cam.render(scene, pose)
    let depth = cam.depth()
    for (u, v) in [(63, 80), (10, 90), (120, 70)] {
        let ray = pose.q.rotate(k.ray(float(u), float(v)))
        let t = 2.0 / -ray.z
        let body = pose.inverse().apply(pose.p + ray * t)
        assert_near(depth[v * 128 + u], body.x, body.x * 1e-5, f"pixel {u},{v}")
    }
    assert_eq(depth[0], _INF)
}

fn _centroid(ids: array[any], width: int, height: int, want: int) -> list[float] {
    let raw = ids.raw()
    var sx = 0.0
    var sy = 0.0
    var n = 0
    for v in 0..height {
        for u in 0..width {
            if raw[v * width + u] == want {
                sx += u
                sy += v
                n += 1
            }
        }
    }
    assert_true(n > 0, f"id {want} never rendered")
    return [sx / n, sy / n]
}

fn test_rendered_markers_land_where_intrinsics_project_them() -> void {
    if not _gpu() { return }
    let scene = Scene()
    defer { scene.free() }
    let points = [vec3(6.0, 0.0, 0.0), vec3(7.0, 1.5, 0.8), vec3(5.0, -1.2, -0.9)]
    for (i, p) in points.enumerate() {
        let n = scene.add_mesh(sphere(0.08, 32, 16), pose: transform(quat(), p))
        n.set_ids(10 + i, 3)
    }
    let pose = transform(quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 0.05), vec3(0.0, 0.1, 0.0))
    for k in [
        Intrinsics(320, 240, 300.0, 280.0, 170.0, 110.0),
        Intrinsics(320, 240, 260.0, 260.0, 159.5, 119.5, -0.2, 0.05, 0.001, -0.001, 0.0),
    ] {
        let cam = CameraSensor(k, rgb: false, segmentation: true)
        cam.render(scene, pose)
        for (i, p) in points.enumerate() {
            let want = k.project_world(pose, p) ?? [0.0, 0.0]
            let got = _centroid(cam.instances(), 320, 240, 10 + i)
            let tol = if k.distorted() { 0.6 } else { 0.25 }
            assert_near(got[0], want[0], tol, f"marker {i} u")
            assert_near(got[1], want[1], tol, f"marker {i} v")
        }
        assert_eq(cam.classes()[0], 0)
    }
}

fn test_segmentation_ids_and_instancing() -> void {
    if not _gpu() { return }
    let scene = Scene()
    defer { scene.free() }
    let floor = scene.add_mesh(plane(40.0, 40.0))
    floor.set_ids(1, 1)
    let tf = array(transform, 4, device: GPU)
    for i in 0..4 { tf[i] = transform(quat(), vec3(5.0, -3.0 + 2.0 * i, 0.5)) }
    let boxes = scene.add_instances(Mesh(box(0.8, 0.8, 0.8)), tf)
    boxes.set_ids(100, 2, per_instance: true)
    let k = Intrinsics(256, 128, 120.0, 120.0, 127.5, 63.5)
    let cam = CameraSensor(k, rgb: false, segmentation: true)
    let pose = transform(quat(), vec3(0.0, 0.0, 0.5))
    cam.render(scene, pose)
    for i in 0..4 {
        let px = k.project_world(pose, vec3(4.6, -3.0 + 2.0 * i, 0.5)) ?? [0.0, 0.0]
        let at = int(px[1]) * 256 + int(px[0])
        assert_eq(cam.instances()[at], 100 + i)
        assert_eq(cam.classes()[at], 2)
    }
    assert_eq(cam.instances()[255 * 0 + 127 + 127 * 256 - 256 * 10], 1)
    assert_eq(cam.instances()[0], 0)
    tf[0] = transform(quat(), vec3(5.0, 30.0, 0.5))
    cam.render(scene, pose)
    let px = k.project_world(pose, vec3(4.6, -3.0, 0.5)) ?? [0.0, 0.0]
    assert_eq(cam.instances()[int(px[1]) * 256 + int(px[0])], 0)
}

fn test_rgb_capture_and_offscreen_target() -> void {
    if not _gpu() { return }
    let scene = _floor_scene()
    defer { scene.free() }
    scene.add_mesh(box(), Material([0.9, 0.1, 0.1, 1.0]), transform(quat(), vec3(4.0, 0.0, 0.5)))
    let target = Target.offscreen_target(64, 48)
    defer { target.free() }
    let r = Renderer(target)
    let camera = r.target.size()
    assert_eq(camera, (64, 48))
    let cam = CameraSensor(Intrinsics.from_fov(64, 48, 1.0))
    let pose = look_at(vec3(0.0, 0.0, 1.0), vec3(4.0, 0.0, 0.5))
    cam.render(scene, pose)
    let rgb = cam.rgb()
    let center = rgb[24 * 64 + 32]
    assert_true(center & 0xFF > (center >> 8 & 0xFF) + 40, "the red box is red")
    let sky = rgb[64 + 32]
    assert_true(sky >> 16 & 0xFF > sky & 0xFF, "the sky is blue")
    let viewer = Renderer(target)
    let c = viewer.render(scene, _camera_at(pose), wait: true)
    assert_true(c)
    let shot = target.capture()
    assert_eq(shot.len(), 64 * 48)
    assert_true(shot[24 * 64 + 32] & 0xFF > 100)
    let stats = cache_stats()
    assert_true(stats[0] + stats[1] > 0)
}

fn _camera_at(pose: transform) -> Camera {
    let c = Camera(pose, fov_y: 0.8)
    return c
}

fn _ray_box(o: vec3, d: vec3, lo: vec3, hi: vec3) -> float {
    var t0 = -1e30
    var t1 = 1e30
    for (oc, dc, l, h) in [(o.x, d.x, lo.x, hi.x), (o.y, d.y, lo.y, hi.y), (o.z, d.z, lo.z, hi.z)] {
        if dc == 0.0 {
            if oc < l or oc > h { return _INF }
        } else {
            var a = (l - oc) / dc
            var b = (h - oc) / dc
            if a > b {
                let t = a
                a = b
                b = t
            }
            t0 = max(t0, a)
            t1 = min(t1, b)
        }
    }
    if t0 > t1 or t1 < 0.0 { return _INF }
    return t0
}

fn _ray_sphere(o: vec3, d: vec3, c: vec3, r: float) -> float {
    let oc = o - c
    let b = oc.dot(d)
    let disc = b * b - (oc.dot(oc) - r * r)
    if disc < 0.0 { return _INF }
    let t = -b - disc ** 0.5
    return if t > 0.0 { t } else { _INF }
}

fn test_lidar_ranges_match_analytic_boxes_and_spheres() -> void {
    if not _gpu() or not has_raytracing() { return }
    let scene = Scene()
    defer { scene.free() }
    scene.add_mesh(box(2.0, 3.0, 1.5), pose: transform(quat(), vec3(6.0, 0.5, 0.2)))
    let radius = 1.2
    let segments = 128
    let rings = 64
    scene.add_mesh(sphere(radius, segments, rings), pose: transform(quat(), vec3(-1.0, 7.0, 0.3)))
    let lidar = Lidar(32, 720, v_min: -0.3, v_max: 0.3, range_max: 50.0, with_points: true)
    let pose = transform(quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 0.1), vec3(0.2, -0.1, 0.4))
    lidar.scan(scene, pose)
    let chord = radius * (1.0 - math.cos(math.PI / segments) * math.cos(math.PI / rings))
    var boxes = 0
    var spheres = 0
    var misses = 0
    for c in 0..32 {
        for k in 0..720 {
            let d = pose.q.rotate(lidar.direction(c, k))
            let o = pose.p
            let tb = _ray_box(o, d, vec3(5.0, -1.0, -0.55), vec3(7.0, 2.0, 0.95))
            let ts = _ray_sphere(o, d, vec3(-1.0, 7.0, 0.3), radius)
            let want = min(tb, ts)
            let got = lidar.ranges[c * 720 + k]
            if want == _INF {
                assert_eq(got, _INF, f"ray {c},{k} should miss")
                misses += 1
            } elif tb <= ts {
                assert_near(got, want, 2e-5 * want + 1e-5, f"ray {c},{k} on the box")
                boxes += 1
            } else {
                let cosi = -((o + d * want - vec3(-1.0, 7.0, 0.3)) * (1.0 / radius)).dot(d)
                if cosi > 0.3 {
                    assert_near(got, want, chord / cosi + 1e-4, f"ray {c},{k} on the sphere")
                    spheres += 1
                }
            }
        }
    }
    assert_true(boxes > 100 and spheres > 50 and misses > 1000, f"{boxes} {spheres} {misses}")
    assert_eq(lidar.intensities[0], 0.0)
    let pts = lidar.points ?? lidar.ranges
    let at = 16 * 720 + 360
    let r = lidar.ranges[at]
    if r != _INF {
        let dl = lidar.direction(16, 360)
        assert_near(pts[at * 4], dl.x * r, 1e-4)
    }
}

fn test_lidar_noise_is_seeded_and_range_limits_apply() -> void {
    if not _gpu() or not has_raytracing() { return }
    let scene = Scene()
    defer { scene.free() }
    scene.add_mesh(box(1.0, 40.0, 40.0), pose: transform(quat(), vec3(10.5, 0.0, 0.0)))
    let a = Lidar(4, 256, h_min: -0.5, h_max: 0.5, noise: 0.05, seed: 7)
    let b = Lidar(4, 256, h_min: -0.5, h_max: 0.5, noise: 0.05, seed: 7)
    a.scan(scene, transform())
    b.scan(scene, transform())
    var sum = 0.0
    var sq = 0.0
    for i in 0..1024 {
        assert_eq(a.ranges[i], b.ranges[i])
        let c = i // 256
        let k = i % 256
        let d = a.direction(c, k)
        let err = a.ranges[i] - 10.0 / d.x
        sum += err
        sq += err * err
    }
    assert_near(sum / 1024.0, 0.0, 0.01)
    assert_near((sq / 1024.0) ** 0.5, 0.05, 0.01)
    a.scan(scene, transform())
    assert_true(a.ranges[0] != b.ranges[0], "the next scan draws new noise")
    let near = Lidar(1, 8, h_min: -0.1, h_max: 0.1, range_min: 12.0, range_max: 30.0)
    near.scan(scene, transform())
    assert_eq(near.ranges[0], -_INF)
    let short = Lidar(1, 8, h_min: -0.1, h_max: 0.1, range_max: 5.0)
    short.scan(scene, transform())
    assert_eq(short.ranges[3], _INF)
}

fn test_depth_at_a_width_that_needs_a_copy() -> void {
    if not _gpu() { return }
    let scene = _floor_scene()
    defer { scene.free() }
    let before = cache_stats()
    let k = Intrinsics(150, 50, 100.0, 100.0, 74.5, 24.5)
    let cam = CameraSensor(k, rgb: true, depth: true, segmentation: true)
    cam.render(scene, look_at(vec3(0.0, 0.0, 3.0), vec3(0.0, 0.0, 0.0)))
    for (u, v) in [(0, 0), (149, 49), (75, 25)] { assert_near(cam.depth()[v * 150 + u], 3.0, 1e-5) }
    let wide = CameraSensor(
        Intrinsics(160, 48, 100.0, 100.0, 79.5, 23.5),
        rgb: true,
        depth: true,
        segmentation: true
    )
    wide.render(scene, look_at(vec3(0.0, 0.0, 3.0), vec3(0.0, 0.0, 0.0)))
    let after = cache_stats()
    assert_eq(after[6] - before[6], 4, "a width of 150 copies all four outputs")
    assert_eq(after[5] - before[5], 4, "a width of 160 renders all four outputs in place")
    assert_eq(after[4], 0, "no command buffer failed")
}

fn test_textures_decode_and_sample() -> void {
    if not _gpu() { return }
    let px = array(U32, 4, device: CPU)
    for i in 0..4 { px[i] = 0xFF00FF00 }
    let tex = Texture(encode_rgba(px, 2, 2))
    let scene = Scene()
    defer { scene.free() }
    scene.sky.sun_intensity = 0.0
    scene.update_sky()
    scene.add_mesh(plane(10.0, 10.0), Material([1.0, 1.0, 1.0, 1.0], texture: tex, unlit: true))
    let cam = CameraSensor(Intrinsics(32, 32, 30.0, 30.0, 15.5, 15.5), samples: 1)
    cam.render(scene, look_at(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, 0.0)))
    let c = cam.rgb()[16 * 32 + 16]
    assert_eq(c & 0xFF, 0)
    assert_true(c >> 8 & 0xFF > 200, "the texture is green")
    assert_throws(RuntimeError, || Texture(bytes([1, 2, 3])))
}

fn _fixture(name: str) -> str {
    let rel = "tests/stdlib/fixtures/render"
    for root in [Path(cwd()), Path(exe_path()).parent()] {
        let dir = root.join(rel)
        if dir.is_dir() { return dir.join(name).to_str() }
    }
    return Path(rel).join(name).to_str()
}

fn test_a_y_up_gltf_model_lands_where_its_nodes_say() -> void {
    if not _gpu() { return }
    let model = load_model(_fixture("two_nodes.glb"))
    assert_true(model.y_up)
    let scene = Scene()
    defer { scene.free() }
    let base = transform()
    let nodes = scene.add_model(model, base)
    assert_eq(nodes.len(), model.parts.len())
    for (i, n) in nodes.enumerate() { n.set_ids(50 + i, 9) }
    let k = Intrinsics(320, 240, 300.0, 300.0, 159.5, 119.5)
    let cam = CameraSensor(k, rgb: false, segmentation: true)
    let eye = look_at(vec3(0.0, -12.0, 2.0), vec3(0.0, 0.0, 2.0))
    cam.render(scene, eye)
    for (i, part) in model.parts.enumerate() {
        let (lo, hi) = part.mesh.bounds()
        let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0, 1.0]
        let m = part.matrix
        var y = [0.0, 0.0, 0.0]
        for r in 0..3 {
            y[r] = m[r * 4] * c[0] + m[r * 4 + 1] * c[1] + m[r * 4 + 2] * c[2] + m[r * 4 + 3]
        }
        let world = vec3(y[0], -y[2], y[1])
        let want = k.project_world(eye, world) ?? [0.0, 0.0]
        let got = _centroid(cam.instances(), 320, 240, 50 + i)
        assert_near(got[0], want[0], 3.0, f"part {i} u")
        assert_near(got[1], want[1], 3.0, f"part {i} v")
    }
}

fn test_lidar_over_an_empty_scene_sees_nothing() -> void {
    if not _gpu() or not has_raytracing() { return }
    let scene = Scene()
    defer { scene.free() }
    let lidar = Lidar(2, 16, with_points: true)
    lidar.scan(scene, transform())
    for i in 0..32 { assert_eq(lidar.ranges[i], _INF) }
}
