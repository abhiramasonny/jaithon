#: std.render viewer: a grid, PBR primitives, an STL model written and loaded back, 2,000 instanced
#: boxes, sun shadows, point and spot lights, orbit camera and FPS readout. `--frames N` exits after N.
import std.render as render
from std.gpu import GPU, array
from std.gui import is_available as has_display
from std.io import write_bytes
from std.linalg import quat, transform, vec3
from std.os import argv, temp_dir
from std.render import Material, Mesh, MeshData, PointLight, Scene, SpotLight, Viewer, axes, box, capsule
from std.render import OrbitCamera, Renderer, Target, cylinder, encode_rgba, grid, load_model, plane
from std.render import save_png, sphere
from std.render.stl import encode_stl
import std.math

fn torus_knot(
    p: int = 2,
    q: int = 3,
    radius: float = 0.6,
    tube: float = 0.12,
    steps: int = 400,
    sides: int = 16
) -> MeshData {
    var pos: list[float] = []
    var idx: list[int] = []
    for i in 0..=steps {
        let t = 2.0 * math.PI * i / steps
        let r = radius * (2.0 + math.cos(q * t)) / 3.0
        let c = vec3(r * math.cos(p * t), r * math.sin(p * t), radius * math.sin(q * t) / 3.0)
        let t2 = t + 0.001
        let r2 = radius * (2.0 + math.cos(q * t2)) / 3.0
        let n = vec3(r2 * math.cos(p * t2), r2 * math.sin(p * t2), radius * math.sin(q * t2) / 3.0)
        let along = (n - c).normalized()
        let side = along.cross(vec3(0.0, 0.0, 1.0)).normalized()
        let up = side.cross(along)
        for s in 0..=sides {
            let a = 2.0 * math.PI * s / sides
            let v = c + side * (tube * math.cos(a)) + up * (tube * math.sin(a))
            pos.extend([v.x, v.y, v.z])
        }
    }
    let row = sides + 1
    for i in 0..steps {
        for s in 0..sides {
            let a = i * row + s
            idx.extend([a, a + row, a + 1, a + 1, a + row, a + row + 1])
        }
    }
    return MeshData(pos, idx)
}

fn build_scene() -> Scene {
    let scene = Scene()
    scene.sky.sun_direction = vec3(-0.5, -0.3, -0.8)
    scene.sky.sun_intensity = 3.2
    scene.update_sky()
    scene.add_mesh(plane(60.0, 60.0), Material([0.3, 0.31, 0.33, 1.0], roughness: 0.85))
    let lines = scene.add_mesh(grid(40.0, 1.0), Material([0.25, 0.27, 0.3, 1.0], unlit: true))
    lines.set_pose(transform(quat(), vec3(0.0, 0.0, 0.002)))
    scene.add_model(axes(1.2, 0.03))
    for i in 0..5 {
        let m = Material([0.9, 0.75, 0.3, 1.0], metallic: 1.0, roughness: 0.1 + 0.2 * i)
        scene.add_mesh(sphere(0.45), m, transform(quat(), vec3(3.0, -4.0 + 2.0 * i, 0.45)))
        let d = Material([0.15, 0.35, 0.8, 1.0], metallic: 0.0, roughness: 0.1 + 0.2 * i)
        scene.add_mesh(sphere(0.45), d, transform(quat(), vec3(4.5, -4.0 + 2.0 * i, 0.45)))
    }
    let tilt = quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 0.6)
    scene.add_mesh(
        box(1.2, 1.2, 1.2),
        Material([0.8, 0.15, 0.12, 1.0], roughness: 0.4),
        transform(tilt, vec3(-2.0, 2.5, 0.6))
    )
    scene.add_mesh(
        cylinder(0.4, 1.6),
        Material([0.2, 0.7, 0.3, 1.0], roughness: 0.3),
        transform(quat(), vec3(-2.0, -2.5, 0.8))
    )
    let lying = quat.from_axis_angle(vec3(1.0, 0.0, 0.0), 1.5707964)
    scene.add_mesh(
        capsule(0.3, 1.2),
        Material([0.85, 0.85, 0.9, 1.0], metallic: 1.0, roughness: 0.25),
        transform(lying, vec3(-4.0, 0.0, 0.3))
    )
    let path = f"{temp_dir()}/jaithon_render_demo_knot.stl"
    write_bytes(path, encode_stl(torus_knot()))
    let model = load_model(path)
    for n in scene.add_model(model, transform(quat(), vec3(0.0, 0.0, 1.4)), scale: 1.6) {
        n.set_material(Material([0.95, 0.95, 0.97, 1.0], metallic: 1.0, roughness: 0.18))
    }
    let count = 2000
    let ring = array(transform, count, device: GPU)
    for i in 0..count {
        let a = 2.0 * math.PI * i / count
        let r = 12.0 + 3.0 * math.sin(7.0 * a)
        let h = 0.25 + 0.25 * (i % 4)
        ring[i] = transform(
            quat.from_axis_angle(vec3(0.0, 0.0, 1.0), a),
            vec3(r * math.cos(a), r * math.sin(a), h)
        )
    }
    scene.add_instances(
        Mesh(box(0.35, 0.35, 0.35)),
        ring,
        Material([0.7, 0.7, 0.72, 1.0], roughness: 0.5)
    )
    scene.add_light(PointLight(vec3(0.0, 0.0, 3.0), [1.0, 0.6, 0.3], intensity: 12.0, range: 12.0))
    scene.add_light(
        SpotLight(
            vec3(-6.0, 0.0, 5.0),
            vec3(1.0, 0.0, -1.0),
            [0.4, 0.6, 1.0],
            intensity: 60.0,
            range: 20.0
        )
    )
    return scene
}

fn screenshot(scene: Scene, path: str) -> void {
    let target = Target.offscreen_target(1600, 900)
    defer { target.free() }
    let renderer = Renderer(target)
    let orbit = OrbitCamera(distance: 16.0)
    renderer.render(scene, orbit.camera, wait: true)
    save_png(path, encode_rgba(target.capture(), 1600, 900))
    print(f"wrote {path} (gpu {renderer.gpu_ms:.2f} ms)")
}

fn main() -> void {
    if not render.is_available() {
        print("render_demo needs a Metal GPU")
        return
    }
    let args = argv()
    var frames = -1
    var shot = ""
    for (i, a) in args.enumerate() {
        if a == "--frames" and i + 1 < args.len() { frames = int(args[i + 1]) }
        if a == "--shot" and i + 1 < args.len() { shot = args[i + 1] }
    }
    let scene = build_scene()
    defer { scene.free() }
    if shot != "" {
        screenshot(scene, shot)
        return
    }
    if not has_display() {
        print("render_demo needs a display; use --shot out.png to render offscreen")
        return
    }
    let viewer = Viewer(1600, 900, "jaithon std.render")
    defer { viewer.close() }
    viewer.orbit.distance = 16.0
    var n = 0
    while viewer.frame(scene) {
        n += 1
        if frames >= 0 and n >= frames { break }
    }
    print(f"{n} frames, last gpu frame {viewer.renderer.gpu_ms:.2f} ms")
}
