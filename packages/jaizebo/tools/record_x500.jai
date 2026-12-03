#: Render a PX4 x500 flight from a `jaizebo fly` run's `track.csv` (local NED pose at 1 Hz-ish GCS rate) as an MP4,
#: using PX4's own x500 SDF model. Run: `jaithon run packages/jaizebo/tools/record_x500.jai <run-dir> <out.mp4> [speedup]`.
import std.math as math
import std.os as os
from std.io import read_file
from jaizebo.phys.multibody import GEOM_PLANE
from jaizebo.phys.sdf import load_sdf
from jaizebo.phys.world import World
from jaizebo.viewer import record

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("record_x500.jai") { k = i }
}
let run_dir = args[k + 1]
let out = args[k + 2]
let speedup = if args.len() > k + 3 { float(args[k + 3]) } else { 2.0 }
let rows: list[list[float]] = []
for line in read_file(f"{run_dir}/track.csv").split("\n")[1:] {
    if line.strip() == "" { continue }
    rows.push(line.split(",").map(|x| float(x)))
}
let t0 = 20.0
let t1 = rows[rows.len() - 1][0]
let model = f"{os.home_dir()}/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models/x500/model.sdf"
let b = load_sdf(model)
b.gravity = [0.0, 0.0, 0.0]
for g in b.geoms {
    g.contype = 0
    g.conaffinity = 0
}
let floor = b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
floor.contype = 0
floor.conaffinity = 0
floor.rgba = [0.55, 0.6, 0.55, 1.0]
let w = World(b.build())
let base = 1

fn pose_at(t: float) -> list[float] {
    var i = 0
    while i + 2 < rows.len() and rows[i + 1][0] < t { i += 1 }
    let a = rows[i]
    let c = rows[i + 1]
    let s = max(0.0, min(1.0, (t - a[0]) / max(1e-9, c[0] - a[0])))
    let out: list[float] = [0.0] * 10
    for j in 0..10 { out[j] = a[j] + s * (c[j] - a[j]) }
    return out
}

fn place(wd: World) -> void {
    let p = pose_at(t0 + speedup * wd.time)
    let roll = p[7]
    let pitch = -p[8]
    let yaw = math.PI / 2.0 - p[9]
    let (cr, sr) = (math.cos(roll / 2.0), math.sin(roll / 2.0))
    let (cp, sp) = (math.cos(pitch / 2.0), math.sin(pitch / 2.0))
    let (cy, sy) = (math.cos(yaw / 2.0), math.sin(yaw / 2.0))
    wd.qpos[0] = p[2]
    wd.qpos[1] = p[1]
    wd.qpos[2] = 0.24 - p[3]
    wd.qpos[3] = cr * cp * cy + sr * sp * sy
    wd.qpos[4] = sr * cp * cy - cr * sp * sy
    wd.qpos[5] = cr * sp * cy + sr * cp * sy
    wd.qpos[6] = cr * cp * sy - sr * sp * cy
    for d in 0..wd.model.nv { wd.qvel[d] = 0.0 }
}

let seconds = (t1 - t0) / speedup
let n = record(w, out, seconds, fps: 30, width: 960, height: 540, track: base, on_step: place)
print(f"x500: {n} frames from {run_dir} -> {out}")
