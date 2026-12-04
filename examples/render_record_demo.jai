#: Records a rotating photoreal PBR scene (shadows, metal and dielectric spheres, a torus knot, instanced boxes) to
#: render_demo.mp4 in a temp dir with a contact sheet PNG beside it, and prints both paths.
import std.render as render
from std.gpu import GPU, array
from std.linalg import quat, transform, vec3
from std.os import temp_dir
from std.render import Camera, Material, Mesh, MeshData, PointLight, Scene, SpotLight, box, capsule
from std.render import RASTER, SKY_PHYSICAL, contact_sheet, cylinder, look_at, plane, record_scene, sphere
import std.math

fn torus_knot(
    radius: float = 0.6,
    tube: float = 0.12,
    steps: int = 400,
    sides: int = 16
) -> MeshData {
    var pos: list[float] = []
    var idx: list[int] = []
    for i in 0..=steps {
        let t = 2.0 * math.PI * i / steps
        let r = radius * (2.0 + math.cos(3.0 * t)) / 3.0
        let c = vec3(r * math.cos(2.0 * t), r * math.sin(2.0 * t), radius * math.sin(3.0 * t) / 3.0)
        let t2 = t + 0.001
        let r2 = radius * (2.0 + math.cos(3.0 * t2)) / 3.0
        let n = vec3(
            r2 * math.cos(2.0 * t2),
            r2 * math.sin(2.0 * t2),
            radius * math.sin(3.0 * t2) / 3.0
        )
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
    scene.sky.model = SKY_PHYSICAL
    scene.update_sky()
    scene.add_mesh(plane(60.0, 60.0), Material([0.3, 0.31, 0.33, 1.0], roughness: 0.85))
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
    scene.add_mesh(
        torus_knot(),
        Material([0.95, 0.95, 0.97, 1.0], metallic: 1.0, roughness: 0.18),
        transform(quat(), vec3(0.0, 0.0, 1.4)),
        vec3(1.6, 1.6, 1.6)
    )
    let count = 600
    let ring = array(transform, count, device: GPU)
    for i in 0..count {
        let a = 2.0 * math.PI * i / count
        let r = 11.0 + 1.5 * math.sin(7.0 * a)
        ring[i] = transform(
            quat.from_axis_angle(vec3(0.0, 0.0, 1.0), a),
            vec3(r * math.cos(a), r * math.sin(a), 0.25 + 0.25 * (i % 4))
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

fn orbit(t: float) -> Camera {
    let a = 0.5 + t * 0.9
    let cam = Camera()
    cam.pose = look_at(vec3(8.5 * math.cos(a), 8.5 * math.sin(a), 4.0), vec3(0.0, 0.0, 0.8))
    return cam
}

fn main() -> void {
    if not render.is_available() {
        print("render_record_demo needs a Metal GPU")
        return
    }
    let scene = build_scene()
    defer { scene.free() }
    let path = f"{temp_dir()}/render_demo.mp4"
    let frames = record_scene(
        scene,
        orbit,
        path,
        frames: 150,
        width: 1280,
        height: 720,
        fps: 30.0,
        mode: RASTER,
        motion_samples: 8
    )
    let sheet = contact_sheet(path, f"{temp_dir()}/render_demo_sheet.png", count: 12, columns: 4)
    print(f"{frames} frames: {path}")
    print(f"contact sheet: {sheet}")
}
