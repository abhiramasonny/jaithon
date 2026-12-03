#: Headless std.render sensors: an RGB camera with lens distortion, a depth camera, segmentation and
#: a 32-channel lidar, written as PNGs (camera images, the lidar range image, a top view of its points).
import std.render as render
from std.linalg import quat, transform, vec3
from std.os import argv, temp_dir
from std.render import CameraSensor, Camera, Intrinsics, Lidar, Material, Renderer, Scene, Target, box
from std.render import capsule, cylinder, encode_depth, encode_ids, encode_rgba, look_at, plane, save_png
from std.render import sphere
import std.math

fn build_scene() -> Scene {
    let scene = Scene()
    let floor = scene.add_mesh(
        plane(80.0, 80.0),
        Material([0.35, 0.35, 0.33, 1.0], roughness: 0.9, retro: 0.2)
    )
    floor.set_ids(1, 1)
    var next = 2
    for i in 0..12 {
        let a = 2.0 * math.PI * i / 12
        let r = 6.0 + 2.0 * (i % 3)
        let at = vec3(r * math.cos(a), r * math.sin(a), 0.0)
        let color = [
            0.3 + 0.6 * (i * 37 % 10) / 10.0,
            0.3 + 0.6 * (i * 53 % 10) / 10.0,
            0.3 + 0.6 * (i * 71 % 10) / 10.0,
            1.0,
        ]
        let kind = i % 3
        let node = if kind == 0 {
            scene.add_mesh(box(1.2, 1.2, 1.6), Material(color, roughness: 0.5), transform(quat.from_axis_angle(vec3(0.0, 0.0, 1.0), a), at + vec3(0.0, 0.0, 0.8)))
        } elif kind == 1 {
            scene.add_mesh(cylinder(0.5, 2.0), Material(color, roughness: 0.3), transform(quat(), at + vec3(0.0, 0.0, 1.0)))
        } else {
            scene.add_mesh(sphere(0.7), Material(color, metallic: 0.5, roughness: 0.3), transform(quat(), at + vec3(0.0, 0.0, 0.7)))
        }
        node.set_ids(next, 2 + kind)
        next += 1
    }
    scene.add_mesh(capsule(0.3, 1.4), Material([0.9, 0.5, 0.2, 1.0]), transform(quat(), vec3(3.0, 1.0, 1.0))).set_ids(
        next,
        5
    )
    return scene
}

fn main() -> void {
    if not render.is_available() {
        print("sensor_demo needs a Metal GPU")
        return
    }
    let args = argv()
    var out = temp_dir()
    for (i, a) in args.enumerate() {
        if a == "--out" and i + 1 < args.len() { out = args[i + 1] }
    }
    let scene = build_scene()
    defer { scene.free() }
    let pose = look_at(vec3(-1.0, -2.0, 1.6), vec3(6.0, 2.0, 0.6))
    let k = Intrinsics(640, 480, 420.0, 420.0, 319.5, 239.5, -0.28, 0.07, 0.0005, -0.0003, 0.0)
    let cam = CameraSensor(k, rgb: true, depth: true, segmentation: true, far: 60.0)
    cam.render(scene, pose)
    save_png(f"{out}/sensor_rgb.png", encode_rgba(cam.rgb(), 640, 480))
    save_png(f"{out}/sensor_depth.png", encode_depth(cam.depth(), 640, 480, 0.0, 20.0))
    save_png(f"{out}/sensor_segmentation.png", encode_ids(cam.instances(), 640, 480))
    save_png(f"{out}/sensor_classes.png", encode_ids(cam.classes(), 640, 480))
    if not render.has_raytracing() {
        print(f"wrote camera images to {out}; this GPU cannot ray trace, so no lidar")
        return
    }
    let lidar = Lidar(
        32,
        1024,
        v_min: -0.4,
        v_max: 0.2,
        range_max: 40.0,
        noise: 0.01,
        with_points: true
    )
    let lidar_pose = transform(quat(), vec3(0.0, 0.0, 1.2))
    lidar.scan(scene, lidar_pose)
    save_png(f"{out}/lidar_ranges.png", encode_depth(lidar.ranges, 1024, 32, 0.0, 20.0))
    var hits = 0
    for i in 0..32 * 1024 {
        let r = lidar.ranges[i]
        if r > 0.0 and r < 1e30 { hits += 1 }
    }
    let view = Scene()
    defer { view.free() }
    view.sky.sun_intensity = 0.0
    view.sky.zenith = [0.02, 0.02, 0.03]
    view.sky.horizon = [0.02, 0.02, 0.03]
    view.sky.ground = [0.02, 0.02, 0.03]
    view.update_sky()
    let pts = lidar.points ?? lidar.ranges
    let cloud = view.add_points(
        pts,
        Material([0.3, 1.0, 0.6, 1.0], unlit: true, point_size: 2.0),
        stride: 4
    )
    cloud.set_pose(lidar_pose)
    let target = Target.offscreen_target(800, 800)
    defer { target.free() }
    let top = Camera(
        look_at(vec3(0.0, 0.0, 30.0), vec3(0.0, 0.01, 0.0)),
        ortho_height: 34.0,
        near: 1.0,
        far: 60.0
    )
    Renderer(target).render(view, top, wait: true)
    save_png(f"{out}/lidar_top.png", encode_rgba(target.capture(), 800, 800))
    print(
        f"wrote sensor_rgb, sensor_depth, sensor_segmentation, sensor_classes, lidar_ranges and lidar_top PNGs to {out}"
    )
    print(f"lidar: {hits} of {32 * 1024} rays returned")
}
