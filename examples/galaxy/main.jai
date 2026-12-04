#: Two spiral galaxies collide: an all-pairs gravity simulation of 24,576 stars, rendered into a
#: video, with every stage a Jaithon @kernel on the GPU: gravity, integration, splatting each star
#: into an HDR image, bloom and tone mapping. Frames go straight to the hardware video encoder.
#:
#:     jaithon run examples/galaxy/main.jai -- [--out galaxy.mp4] [--frames 480]
from std.gpu import F32, GPU, I32, U32, array, atomic_add, launch, tid, tid2
from std.linalg import float32, i32, sqrt32, u32, vec3
from std.math import TAU, cos, exp, log, sin, sqrt
from std.os import argv
from std.random import Random
from std.render import VideoWriter, contact_sheet, is_available
from std.time import Instant

let STARS_PER_GALAXY = 12288
let W = 1280
let H = 720
let STEPS_PER_FRAME = 3

@kernel
fn gravity(pos: array[vec3], mass: array[float32], acc: array[vec3], n: int, soft2: float32) {
    let i = tid()
    let p = pos[i]
    var a = vec3(0.0, 0.0, 0.0)
    for j in 0..n {
        let d = pos[j] - p
        let r2 = d.dot(d) + soft2
        let inv = 1.0 / sqrt32(r2)
        a = a + d * (mass[j] * inv * inv * inv)
    }
    acc[i] = a
}

@kernel
fn integrate(pos: array[vec3], vel: array[vec3], acc: array[vec3], dt: float32) {
    let i = tid()
    let v = vel[i] + acc[i] * dt
    vel[i] = v
    pos[i] = pos[i] + v * dt
}

@kernel
fn clear(hdr: array[i32]) {
    hdr[tid()] = 0
}

@kernel
fn splat(
    pos: array[vec3],
    vel: array[vec3],
    hdr: array[i32],
    w: int,
    h: int,
    yaw: float32,
    pitch: float32,
    zoom: float32
) {
    let i = tid()
    let p = pos[i]
    let cy = cos(yaw)
    let sy = sin(yaw)
    let x1 = cy * p.x - sy * p.y
    let y1 = sy * p.x + cy * p.y
    let cp = cos(pitch)
    let sp = sin(pitch)
    let depth = cp * y1 - sp * p.z
    let up = sp * y1 + cp * p.z
    let scale = zoom / (1.0 + 0.012 * depth)
    let sx = int(float(w) * 0.5 + x1 * scale)
    let sy2 = int(float(h) * 0.5 - up * scale)
    if sx >= 1 and sx < w - 1 and sy2 >= 1 and sy2 < h - 1 {
        let speed = vel[i].length()
        let hot = int(min(speed * 90.0, 255.0))
        let k = (sy2 * w + sx) * 3
        let _r = atomic_add(hdr, k, 60 + hot)
        let _g = atomic_add(hdr, k + 1, 70 + hot / 2)
        let _b = atomic_add(hdr, k + 2, 140 - hot / 3)
    }
}

@kernel
fn tonemap(hdr: array[i32], out: array[u32], w: int, h: int, exposure: float32) {
    let (x, y) = tid2()
    let k = y * w + x
    var r: float32 = 0.0
    var g: float32 = 0.0
    var b: float32 = 0.0
    for dy in -2..3 {
        for dx in -2..3 {
            let xx = min(max(x + dx, 0), w - 1)
            let yy = min(max(y + dy, 0), h - 1)
            let q = (yy * w + xx) * 3
            let wgt: float32 = if dx == 0 and dy == 0 {
                1.0
            } else {
                0.06 / float(dx * dx + dy * dy)
            }
            r = r + wgt * float(hdr[q])
            g = g + wgt * float(hdr[q + 1])
            b = b + wgt * float(hdr[q + 2])
        }
    }
    let rr = 1.0 - 1.0 / (1.0 + r * exposure)
    let gg = 1.0 - 1.0 / (1.0 + g * exposure)
    let bb = 1.0 - 1.0 / (1.0 + b * exposure)
    out[k] = int(rr * 255.0) | int(gg * 255.0) << 8 | int(bb * 255.0) << 16
}

fn disk(
    pos: array[vec3],
    vel: array[vec3],
    mass: array[float32],
    first: int,
    count: int,
    center: vec3,
    drift: vec3,
    tilt: float,
    spin: float,
    rng: Random
) -> void {
    let core_mass = 0.35
    let disk_mass = 0.65
    let scale = 2.2
    pos[first] = center
    vel[first] = drift
    mass[first] = core_mass
    for k in 1..count {
        let i = first + k
        let r = 0.4 - scale * log(max(rng.next_float() * rng.next_float(), 1e-9))
        let a = rng.next_float() * TAU
        let z = (rng.next_float() - 0.5) * 0.18 * exp(-r / 6.0)
        let inside = core_mass + disk_mass * (1.0 - (1.0 + r / scale) * exp(-r / scale))
        let v = spin * sqrt(inside * r * r / (r * r + 0.2) ** 1.5)
        let cx = r * cos(a)
        let cyz = r * sin(a)
        pos[i] = center + vec3(cx, cyz * cos(tilt) - z * sin(tilt), cyz * sin(tilt) + z * cos(tilt))
        let tx = -sin(a) * v
        let ty = cos(a) * v
        vel[i] = drift + vec3(tx, ty * cos(tilt), ty * sin(tilt))
        mass[i] = disk_mass / float(count - 1)
    }
}

fn arg(args: list[str], name: str, fallback: str) -> str {
    for k in 0..args.len() - 1 { if args[k] == name { return args[k + 1] } }
    return fallback
}

fn main() -> int {
    if not is_available() {
        print("galaxy needs a Metal GPU")
        return 1
    }
    let args = argv()
    let out_path = arg(args, "--out", "galaxy.mp4")
    let frames = arg(args, "--frames", "480").to_int() ?? 480
    let n = 2 * STARS_PER_GALAXY
    let pos = array(vec3, n, device: GPU)
    let vel = array(vec3, n, device: GPU)
    let acc = array(vec3, n, device: GPU)
    let mass = array(F32, n, device: GPU)
    let hdr = array(I32, W * H * 3, device: GPU)
    let rgba = array(U32, W * H, device: GPU)
    let rng = Random()
    rng.reseed(7)
    disk(
        pos,
        vel,
        mass,
        0,
        STARS_PER_GALAXY,
        vec3(-13.0, -4.0, 0.0),
        vec3(0.22, 0.06, 0.0),
        0.25,
        1.0,
        rng
    )
    disk(
        pos,
        vel,
        mass,
        STARS_PER_GALAXY,
        STARS_PER_GALAXY,
        vec3(13.0, 4.0, 0.0),
        vec3(-0.22, -0.06, 0.0),
        -0.5,
        -1.0,
        rng
    )

    let video = VideoWriter(out_path, W, H, fps: 60.0)
    let soft2: float32 = 0.04
    let dt: float32 = 0.035
    let started = Instant.now()
    var interactions = 0.0
    for f in 0..frames {
        for _s in 0..STEPS_PER_FRAME {
            launch(gravity, dim: n, inputs: [pos, mass, acc, n, soft2], device: GPU)
            launch(integrate, dim: n, inputs: [pos, vel, acc, dt], device: GPU)
            interactions += float(n) * float(n)
        }
        let t = float(f) / float(frames)
        launch(clear, dim: W * H * 3, inputs: [hdr], device: GPU)
        launch(
            splat,
            dim: n,
            inputs: [pos, vel, hdr, W, H, 0.3 + 0.8 * t, 0.75 - 0.25 * t, 24.0 + 8.0 * t],
            device: GPU
        )
        launch(tonemap, dim: (W, H), inputs: [hdr, rgba, W, H, 0.02], device: GPU).wait()
        let _written = video.write(rgba)
    }
    let _total = video.close()
    let seconds = started.elapsed().to_seconds()
    print(
        f"{n} stars, {frames * STEPS_PER_FRAME} gravity steps, {frames} frames in {seconds:.1f} s"
    )
    print(f"{interactions / seconds / 1e9:.1f} billion star-star interactions per second")
    let sheet = contact_sheet(
        out_path,
        out_path.replace(".mp4", "_sheet.png"),
        count: 8,
        columns: 4
    )
    print(f"wrote {out_path} and {sheet}")
    return 0
}
