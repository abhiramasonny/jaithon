#: jaiviz frame cost at 1920x1080 with panels: a 1M-point PointCloud2 at 10 Hz, a robot model moving at
#: 60 Hz and 1000 markers re-sent at 10 Hz, timed per frame (update, render submit, GPU) over 300 frames.
#:
#:     ./jaithon run packages/jaiviz/bench/bench_jaiviz.jai
from jairos import QoS
from jairos.msg.geometry_msgs import Point, Pose, Quaternion, Vector3
from jairos.msg.sensor_msgs import PointCloud2, PointField
from jairos.msg.std_msgs import ColorRGBA, Header
from jairos.msg.visualization_msgs import Marker, MarkerArray
from jairos.tf2 import make_stamp
from jairos.urdf.state_publisher import RobotStatePublisher
from std.gpu import F32, GPU, array, kernel, launch, tid
from std.io import Path, read_file
from std.linalg import cos32, float32, sin32
from std.render import is_available
import std.math as math
import std.time.precise as precise
from jaiviz.testing import Rig

@kernel
fn make_cloud(out: array[float32], n: int, phase: float32) {
    let i = tid()
    let ring = i // 2048
    let k = i - ring * 2048
    let a = float(k) * 0.0030679615 + phase
    let r = 4.0 + float(ring) * 0.02
    let x = r * cos32(a)
    let y = r * sin32(a)
    out[i * 4] = x
    out[i * 4 + 1] = y
    out[i * 4 + 2] = 0.3 * sin32(float(ring) * 0.15 + a * 3.0)
    out[i * 4 + 3] = float(ring)
}

fn cloud_bytes(n: int, phase: float) -> bytes {
    let a = array(F32, n * 4, device: GPU)
    launch(make_cloud, n, [a, n, phase]).wait()
    return __prim__.bytes_from_typed(a.raw(), 0, n * 16)
}

fn markers(t: float) -> MarkerArray {
    var out: list[Marker] = []
    for i in 0..1000 {
        let kind = if i % 3 == 0 {
            Marker.CUBE
        } elif i % 3 == 1 {
            Marker.SPHERE
        } else {
            Marker.ARROW
        }
        var m = Marker(Header(make_stamp(0), "map"), "bench", i, kind, Marker.ADD)
        let a = i * 0.0628 + t
        m.pose = Pose(
            Point(
                6.0 * math.cos(a) * (0.5 + i % 10 * 0.05),
                6.0 * math.sin(a) * (0.5 + i % 10 * 0.05),
                0.2 + i % 7 * 0.2
            ),
            Quaternion(0.0, 0.0, math.sin(a / 2.0), math.cos(a / 2.0))
        )
        m.scale = if kind == Marker.ARROW {
            Vector3(0.4, 0.05, 0.08)
        } else {
            Vector3(0.15, 0.15, 0.15)
        }
        m.color = ColorRGBA(i % 5 / 5.0, i % 7 / 7.0, 0.8, 1.0)
        out.push(m)
    }
    return MarkerArray(out)
}

fn pct(xs: list[float], p: float) -> float {
    let s = sorted(xs)
    return s[min(int(p * s.len()), s.len() - 1)]
}

fn run(
    rig: Rig,
    wait: bool,
    frames: int,
    data: list[bytes],
    arrays: list[MarkerArray],
    rsp: RobotStatePublisher
) -> list[list[float]] {
    let n = 1_000_000
    let fields = [
        PointField("x", 0, 7, 1),
        PointField("y", 4, 7, 1),
        PointField("z", 8, 7, 1),
        PointField("intensity", 12, 7, 1),
    ]
    let cloud = rig.publisher(PointCloud2, "/points", QoS.sensor_data())
    let mk = rig.publisher(MarkerArray, "/visualization_marker_array")
    var frame_ms: list[float] = []
    var update_ms: list[float] = []
    var gpu_ms: list[float] = []
    var publish_ms: list[float] = []
    let t0 = precise.monotonic_ns()
    for i in 0..frames {
        let p0 = precise.monotonic_ns()
        rig.ctx.domain.time.advance(1.0 / 60.0)
        rsp.publish_positions(
            {"shoulder": math.sin(i * 0.05), "elbow": 0.5 + 0.5 * math.cos(i * 0.07)},
            0
        )
        if i % 6 == 0 {
            cloud.publish(
                PointCloud2(
                    Header(make_stamp(0), "map"),
                    1,
                    n,
                    fields,
                    false,
                    16,
                    16 * n,
                    data[i // 6 % data.len()],
                    true
                )
            )
            mk.publish(arrays[i // 6 % arrays.len()])
        }
        publish_ms.push((precise.monotonic_ns() - p0) / 1e6)
        rig.app.frame([], wait: wait)
        frame_ms.push(rig.app.stats.frame_ms)
        update_ms.push(rig.app.stats.update_ms)
        gpu_ms.push(rig.app.stats.gpu_ms)
    }
    let wall = (precise.monotonic_ns() - t0) / 1e6 / frames
    return [frame_ms, update_ms, gpu_ms, publish_ms, [wall]]
}

fn main() -> void {
    if not is_available() {
        print("bench_jaiviz: no Metal GPU")
        return
    }
    let rig = Rig(1920, 1080)
    rig.app.show_panels = true
    rig.app.add_display("Grid")
    rig.app.add_display("TF", props: {"show_names": false})
    rig.app.add_display("RobotModel")
    rig.app.add_display("PointCloud2", props: {"topic": "/points", "point_size": 2.0})
    rig.app.add_display("MarkerArray")
    rig.app.view.distance = 18.0
    let here = Path(__prim__.function_source(main)[0]).parent().parent().text
    let rsp = RobotStatePublisher(
        read_file(f"{here}/tests/fixtures/arm.urdf"),
        "robot_state_publisher",
        rig.ctx,
        "",
        false
    )
    rig.app.executor.add_node(rsp)
    rig.static_tf("map", "base_link", 0.0, 0.0, 0.0)
    var data: list[bytes] = []
    for k in 0..4 { data.push(cloud_bytes(1_000_000, k * 0.2)) }
    var arrays: list[MarkerArray] = []
    for k in 0..4 { arrays.push(markers(k * 0.1)) }
    run(rig, true, 30, data, arrays, rsp)
    for wait in [true, false] {
        let r = run(rig, wait, 300, data, arrays, rsp)
        let label = if wait { "wait per frame (latency)" } else { "pipelined (throughput)" }
        print(f"{label}: 1920x1080, 1M points @10 Hz, robot @60 Hz, 1000 markers @10 Hz")
        print(
            f"  jaiviz frame (spin + update + render submit): mean {sum(r[0]) / r[0].len():.2f} ms, p50 {pct(r[0], 0.5):.2f}, p95 {pct(r[0], 0.95):.2f}, p99 {pct(r[0], 0.99):.2f}, max {pct(r[0], 1.0):.2f}"
        )
        print(
            f"  of which update (spin + displays): mean {sum(r[1]) / r[1].len():.2f} ms, p95 {pct(r[1], 0.95):.2f}"
        )
        print(
            f"  GPU time per frame: mean {sum(r[2]) / r[2].len():.2f} ms, p95 {pct(r[2], 0.95):.2f}"
        )
        print(f"  fake publishers in the same process: mean {sum(r[3]) / r[3].len():.2f} ms")
        print(f"  wall clock per loop iteration: {r[4][0]:.2f} ms ({1000.0 / r[4][0]:.0f} fps)")
    }
    for d in rig.app.displays {
        for line in d.status_lines() { print(f"  {d.name}: {line}") }
    }
    rig.close()
}
