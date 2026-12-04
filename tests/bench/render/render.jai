#: std.render throughput: instanced boxes with sun shadows into an offscreen target, camera sensor
#: renders and ray-traced lidar scans, each pipelined (no wait per frame) and then synchronous.
import std.render as render
from std.gpu import GPU, array
from std.linalg import quat, transform, vec3
from std.os import env_or, temp_dir
from std.render import CameraSensor, Camera, Intrinsics, Lidar, Material, Mesh, Renderer, Scene, Target
from std.render import VideoWriter, box, look_at, plane
from std.time.precise import monotonic_ns

fn _median(xs: list[float]) -> float {
    let s = sorted(xs)
    return if s.len() > 0 { s[s.len() // 2] } else { 0.0 }
}

fn _scene(boxes: int) -> Scene {
    let scene = Scene()
    scene.sky.shadow_distance = 250.0
    scene.update_sky()
    scene.add_mesh(plane(400.0, 400.0), Material([0.4, 0.4, 0.4, 1.0], roughness: 0.9))
    let side = int(boxes ** 0.5 + 0.999)
    let tf = array(transform, boxes, device: GPU)
    for i in 0..boxes {
        let x = (i % side - side / 2) * 1.5
        let y = (i // side - side / 2) * 1.5
        tf[i] = transform(
            quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 0.1 * (i % 13)),
            vec3(x, y, 0.4 + 0.3 * (i % 3))
        )
    }
    scene.add_instances(
        Mesh(box(0.8, 0.8, 0.8)),
        tf,
        Material([0.75, 0.5, 0.3, 1.0], roughness: 0.5)
    )
    return scene
}

fn bench_frames(boxes: int, width: int, height: int, frames: int) -> void {
    let scene = _scene(boxes)
    defer { scene.free() }
    let target = Target.offscreen_target(width, height)
    defer { target.free() }
    let r = Renderer(target)
    let cam = Camera(
        look_at(vec3(-60.0, -45.0, 35.0), vec3(0.0, 0.0, 0.0)),
        fov_y: 0.8,
        far: 1000.0
    )
    cam.pose = look_at(vec3(-60.0, -45.0, 35.0), vec3(0.0, 0.0, 0.0))
    r.render(scene, cam, wait: true)
    var gpu: list[float] = []
    let t0 = monotonic_ns()
    for _ in 0..frames {
        r.render(scene, cam)
        gpu.push(r.gpu_ms)
    }
    r.render(scene, cam, wait: true)
    let wall = (monotonic_ns() - t0) / 1e6 / (frames + 1)
    var sync: list[float] = []
    for _ in 0..10 {
        let s0 = monotonic_ns()
        r.render(scene, cam, wait: true)
        sync.push((monotonic_ns() - s0) / 1e6)
    }
    if render.cache_stats()[4] != 0 { print("invalid: a frame failed on the GPU") }
    print(
        f"| {boxes} instanced boxes + shadows, {width}x{height}, 4x MSAA | {wall:.2f} ms/frame pipelined ({1000.0 / wall:.0f} fps) | gpu {_median(gpu):.2f} ms | {_median(sync):.2f} ms with wait |"
    )
}

fn bench_video(codec: str, width: int, height: int, frames: int) -> void {
    let scene = _scene(10000)
    defer { scene.free() }
    let target = Target.offscreen_target(width, height)
    defer { target.free() }
    let r = Renderer(target)
    let cam = Camera(
        look_at(vec3(-60.0, -45.0, 35.0), vec3(0.0, 0.0, 0.0)),
        fov_y: 0.8,
        far: 1000.0
    )
    let path = f"{temp_dir()}/jaithon_bench_{codec}.mp4"
    let video = VideoWriter(path, width, height, 60.0, codec, 0.7)
    r.render(scene, cam)
    video.write(target)
    let t0 = monotonic_ns()
    for i in 0..frames {
        cam.pose = look_at(vec3(-60.0 + 0.1 * i, -45.0, 35.0), vec3(0.0, 0.0, 0.0))
        r.render(scene, cam)
        video.write(target)
    }
    video.close()
    let per = (monotonic_ns() - t0) / 1e9 / frames
    print(
        f"| {codec} encode from a GPU target, {width}x{height}, render + encode | {1.0 / per:.0f} fps | {per * 1000.0:.2f} ms/frame | |"
    )
}

fn bench_camera(width: int, height: int, renders: int, depth: bool) -> void {
    let scene = _scene(400)
    defer { scene.free() }
    let cam = CameraSensor(
        Intrinsics.from_fov(width, height, 1.2),
        rgb: true,
        depth: depth,
        segmentation: depth
    )
    let pose = look_at(vec3(-20.0, -15.0, 8.0), vec3(0.0, 0.0, 0.0))
    cam.render(scene, pose)
    let t0 = monotonic_ns()
    for _ in 0..renders { cam.render(scene, pose, wait: false) }
    cam.rgb().sync()
    let per = (monotonic_ns() - t0) / 1e9 / renders
    var sync: list[float] = []
    for _ in 0..10 {
        let s0 = monotonic_ns()
        cam.render(scene, pose)
        sync.push((monotonic_ns() - s0) / 1e6)
    }
    let what = if depth { "rgb + depth + segmentation" } else { "rgb" }
    print(
        f"| camera {width}x{height} {what} | {1.0 / per:.0f} renders/s pipelined | {_median(sync):.2f} ms with wait |"
    )
}

fn bench_lidar(channels: int, samples: int, scans: int) -> void {
    let scene = _scene(400)
    defer { scene.free() }
    let lidar = Lidar(channels, samples, v_min: -0.39, v_max: 0.39, range_max: 120.0, noise: 0.01)
    let pose = transform(quat(), vec3(0.0, 0.0, 1.5))
    lidar.scan(scene, pose)
    let t0 = monotonic_ns()
    for _ in 0..scans { lidar.scan(scene, pose, wait: false) }
    lidar.ranges.sync()
    let per = (monotonic_ns() - t0) / 1e9 / scans
    var sync: list[float] = []
    for _ in 0..10 {
        let s0 = monotonic_ns()
        lidar.scan(scene, pose)
        sync.push((monotonic_ns() - s0) / 1e6)
    }
    let rays = channels * samples / per / 1e6
    print(
        f"| lidar {channels} x {samples} over 401 instances | {1.0 / per:.0f} scans/s pipelined, {rays:.0f} M rays/s | {_median(sync):.2f} ms with wait |"
    )
}

fn main() {
    if not render.is_available() {
        print("no GPU")
        return
    }
    let easy = env_or("BENCH_LEVEL", "full") == "easy"
    print("| case | throughput | gpu / latency | |")
    print("|---|---|---|---|")
    if easy {
        bench_frames(1000, 640, 360, 5)
        bench_camera(160, 120, 10, true)
        bench_video("hevc", 640, 360, 30)
        if render.has_raytracing() { bench_lidar(16, 256, 10) }
        return
    }
    bench_frames(10000, 1920, 1080, 240)
    bench_frames(40000, 1920, 1080, 120)
    bench_video("hevc", 1920, 1080, 600)
    bench_video("h264", 1920, 1080, 600)
    bench_camera(640, 480, 500, false)
    bench_camera(640, 480, 500, true)
    if render.has_raytracing() { bench_lidar(128, 2048, 300) }
}
