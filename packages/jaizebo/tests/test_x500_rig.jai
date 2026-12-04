#: The x500's rendered sensors and airspeed tube: rendering leaves the flight PX4 sees bit for bit unchanged, the
#: depth camera and lidar see the obstacles where they are, and the pitot reads dynamic pressure of the body-X wind.
import std.math as math
import std.os as os
import jaizebo.physics as physics
import jaizebo.sensors as sensors
import jaizebo.x500 as x500
from jaizebo.sim import Sim
from jaizebo.x500_rig import FrameFeed, X500Rig, render_frames, DEPTH_WIDTH, DEPTH_HEIGHT, LIDAR_SAMPLES
from std.isolate import Channel, spawn
from std.render import has_raytracing, is_available
from std.test import assert_eq, assert_near, assert_true

fn _have_px4() -> bool {
    return __prim__.io_stat(f"{os.home_dir()}/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models/x500/model.sdf") is not
        null
}

fn _hovering() -> Sim {
    let sim = Sim(3)
    sim.state = physics.initial_state(0.0, 0.0, 2.0)
    let w = x500.motor_speed(0.7284, true)
    for i in 0..4 { sim.state[physics.S_ROTOR + i] = w }
    sim.set_controls([0.73, 0.7284, 0.7284, 0.727], true)
    return sim
}

fn test_rendering_does_not_change_the_flight() -> void {
    if not _have_px4() or not is_available() or not has_raytracing() { return }
    let plain = _hovering()
    let seen = _hovering()
    let rig = X500Rig()
    var rendered = 0
    for _k in 0..200 {
        let a = plain.messages()
        let b = seen.messages()
        assert_eq(a.len(), b.len())
        for (i, f) in a.enumerate() { assert_eq(f, b[i]) }
        rendered += rig.update(seen)
        plain.step()
        seen.step()
    }
    assert_eq(plain.state, seen.state)
    assert_eq(rendered, 3 * 24)
    assert_eq(rig.airspeed_samples, 40)
}

fn test_depth_camera_and_lidar_see_the_obstacles() -> void {
    if not _have_px4() or not is_available() or not has_raytracing() { return }
    let sim = _hovering()
    let rig = X500Rig()
    assert_eq(rig.update(sim), 3)
    let d = rig.depth.depth()
    let mid = d[240 * 640 + 320]
    assert_near(mid, 5.38, 0.02)
    let ranges = rig.lidar.lidar.ranges
    let ahead = ranges[540]
    assert_near(ahead, 5.38, 0.02)
    let rgb = rig.rgb.rgb()
    var lit = 0
    for k in 0..1000 {
        if rgb[k * 2000] != 0 { lit += 1 }
    }
    assert_true(lit > 900, f"rgb pixels lit {lit}")
}

fn test_airspeed_reads_dynamic_pressure_of_body_x_air() -> void {
    let s = physics.initial_state(0.0, 0.0, 0.0)
    s[physics.S_VEL] = 10.0
    let r = sensors.rng(1)
    let q = sensors.airspeed_pressure(s, [0.0, 0.0, 0.0], r, 0.0)
    let t = 288.15 - 0.0065 * (488.0 + sensors.sensor_position(s)[2])
    let rho = 1.225 / (288.15 / t) ** 4.256
    assert_near(q, 0.5 * rho * 100.0, 1e-9)
    let headwind = sensors.airspeed_pressure(s, [10.0, 0.0, 0.0], r, 0.0)
    assert_near(headwind, 0.0, 1e-12)
    let tail = sensors.airspeed_pressure(s, [20.0, 0.0, 0.0], r, 0.0)
    assert_near(tail, -q, 1e-9)
}

#: The simulation side of the split test, run in a worker isolate.
pub fn hover_feed(steps: int, feed: Channel[list[float]]) -> list[float] {
    let sim = _hovering()
    let ff = FrameFeed(feed)
    for _k in 0..steps {
        let _q = ff.update(sim)
        sim.step()
    }
    ff.finish()
    var out: list[float] = [float(ff.frames), float(ff.airspeed_samples)]
    out.extend(sim.state)
    return out
}

fn test_rendering_split_across_isolates_gives_the_same_frames() -> void {
    if not _have_px4() or not is_available() or not has_raytracing() { return }
    let a = _hovering()
    let rig = X500Rig()
    let want: list[float] = []
    for _k in 0..100 {
        if rig.update(a) > 0 {
            rig.finish()
            want.push(rig.depth.depth()[DEPTH_HEIGHT // 2 * DEPTH_WIDTH + DEPTH_WIDTH // 2])
            want.push(
                (rig.lidar.lidar ?? (throw RuntimeError("no lidar"))).ranges[LIDAR_SAMPLES // 2]
            )
        }
        a.step()
    }
    let ch = Channel[list[float]](8)
    let worker = spawn(hover_feed, 100, ch)
    let stats = render_frames(X500Rig(), true, ch)
    let side: list[float] = worker.join()
    assert_eq(int(stats[0]), rig.frames)
    assert_eq(int(side[0]), rig.frames)
    assert_eq(int(side[1]), rig.airspeed_samples)
    assert_eq(stats[4:], want)
    assert_eq(side[2:], a.state)
}
