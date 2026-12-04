#: The `jaizebo` command: `serve` waits for PX4 on TCP 4560, `prime` readies a PX4 directory, `fly` runs the scenario against PX4 on
#: jaiZebo or stock Gazebo, `bench` measures standalone speed with full sensors, `run` simulates an MJCF, SDF or URDF file.
import std.json as json
import std.os as os
from std.isolate import Channel, spawn
from std.io import read_file, write_file
from std.time import monotonic_ns, sleep_until_ns
import jairos as ros
import .px4 as px4
from .bridge import Bridge
from .phys.mjcf import load_mjcf
from .phys.multibody import Builder
from .phys.sdf import load_sdf
from .phys.urdf import load_urdf
from .phys.world import World
from .robot_sensors import RobotSensors
from .ros_bridge import RosBridge
from .scenario import Gcs, Scenario
from .sim import Sim
import .physics as physics
import .x500 as x500
from .x500_rig import FrameFeed, X500Rig, render_frames, RGB_WIDTH, RGB_HEIGHT, DEPTH_WIDTH, DEPTH_HEIGHT, LIDAR_SAMPLES
from .viewer import SimViewer, record

const SETTLE_STEPS: int = 500

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("cli.jai") { return all[k + 1:].filter(|x| x != "--") }
    }
    return all
}

#: Wait for PX4 and run it in lockstep until it disconnects.
pub fn serve(seed: int = 1) -> void {
    let sim = Sim(seed)
    for _k in 0..SETTLE_STEPS { sim.step() }
    let bridge = Bridge(sim)
    print("jaiZebo: x500 on the default world, listening on TCP 127.0.0.1:4560 (lockstep).")
    let dir = f"{os.temp_dir()}/jaizebo-px4"
    print(
        f"Once per PX4 working directory, before this server runs, set the parameters the env cannot:"
    )
    print(f"  jaizebo prime {dir}\n")
    print("Then start PX4 against this server in that same directory:\n")
    print(px4.command_text(dir))
    print("\nthen arm and fly from QGroundControl or MAVLink on UDP 14550/14540.")
    while not bridge.accept(5.0) { }
    print("PX4 connected")
    let t0 = monotonic_ns()
    let s0 = sim.steps
    try {
        loop { bridge.step() }
    } catch e: OSError {
        print(f"PX4 disconnected: {e.message}")
    }
    let wall = (monotonic_ns() - t0) / 1e9
    print(
        f"{sim.steps - s0} steps in {wall:.1f} s, real-time factor {(sim.steps - s0) / 250.0 / wall:.2f}"
    )
    bridge.close()
}

fn _paced(b: Bridge, gcs: Gcs, free: list[int]) -> fn() -> void {
    let wall_start = monotonic_ns()
    let sim_start = b.sim.time_us
    return fn() -> void {
        b.step()
        if not gcs.logging {
            let ahead = (b.sim.time_us - sim_start) * 1000 - (monotonic_ns() - wall_start)
            if ahead > 1000000 {
                let _late = sleep_until_ns(monotonic_ns() + ahead)
            }
        } elif free[0] == 0 {
            free[0] = monotonic_ns()
            free[1] = b.sim.steps
        }
    }
}

#: First boot of PX4 in `out`: set `px4.PRIMED_PARAMS` over MAVLink so the next boot keeps them.
pub fn prime(out: str, seed: int = 1) -> bool {
    let sim = Sim(seed)
    for _k in 0..SETTLE_STEPS { sim.step() }
    let bridge = Bridge(sim)
    let gcs = Gcs()
    let proc = px4.launch("jaizebo", out)
    var ok = false
    if bridge.accept(60.0) {
        try {
            ok = Scenario(gcs, _paced(bridge, gcs, [0, 0])).prime(px4.PRIMED_PARAMS)
        } catch e {
            print(f"priming failed: {e}")
        }
    }
    px4.stop(proc, "jaizebo", out)
    bridge.close()
    gcs.close()
    return ok
}

#: Fly `scenario` (`mission` or `steps`) with PX4 on `simulator` (`jaizebo` or `gz`) in the PX4 gz
#: world `world` (`default` or `windy`), writing results into `out`. With `render` (jaiZebo only) the `X500Rig` cameras,
#: lidar and airspeed run alongside on sim time.
pub fn fly(
    simulator: str,
    out: str,
    seed: int = 1,
    scenario_name: str = "mission",
    world: str = "default",
    feed: Channel[list[float]]? = null
) -> bool {
    if scenario_name != "mission" and scenario_name != "steps" {
        throw ValueError(f"unknown scenario {scenario_name}: expected mission or steps")
    }
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    if simulator == "jaizebo" and not prime(out, seed) {
        throw OSError("PX4 parameter priming failed")
    }
    let gcs = Gcs()
    var bridge: Bridge? = null
    let sim = Sim(seed, world)
    if simulator == "jaizebo" {
        for _k in 0..SETTLE_STEPS { sim.step() }
        sim.tracing = true
        bridge = Bridge(sim)
    }
    let proc = px4.launch(simulator, out, world)
    let wall0 = monotonic_ns()
    var ok = false
    var pump: fn() -> void = || gcs.poll(0.002)
    let free: list[int] = [0, 0, 0, 0]
    let feeds: list[FrameFeed] = []
    if simulator == "jaizebo" {
        let b = bridge ?? (throw ValueError("unreachable"))
        if not b.accept(60.0) {
            px4.stop(proc, simulator, out)
            throw OSError("PX4 did not connect to jaiZebo")
        }
        pump = _paced(b, gcs, free)
        let ch = feed
        if ch is not null {
            let ff = FrameFeed(ch ?? (throw ValueError("unreachable")), seed)
            feeds.push(ff)
            let stepped = pump
            pump = fn() -> void {
                stepped()
                let _done = ff.update(sim)
            }
        }
    }
    let scenario = Scenario(gcs, pump)
    try {
        ok = if scenario_name == "steps" { scenario.run_steps() } else { scenario.run() }
        free[2] = monotonic_ns()
        free[3] = sim.steps
    } catch e {
        print(f"scenario failed: {e}")
    }
    let wall = (monotonic_ns() - wall0) / 1e9
    px4.stop(proc, simulator, out)
    let summary: dict[str, any] = {
        "simulator": simulator,
        "scenario": scenario_name,
        "world": world,
        "seed": seed,
        "rendered_sensors": feed is not null and simulator == "jaizebo",
        "ok": ok,
        "events_ms": scenario.events,
        "wall_s": wall,
        "sim_s": gcs.time_ms / 1000.0,
    }
    let b = bridge
    if b is not null {
        let br = b ?? (throw ValueError("unreachable"))
        summary["steps"] = sim.steps
        summary["actuator_messages"] = br.actuator_messages
        summary["timeouts"] = br.timeouts
        summary["sim_cpu_s"] = br.sim_ns / 1e9
        for ff in feeds {
            ff.finish()
            summary["frames_sent"] = ff.frames
            summary["frame_send_s"] = ff.send_ns / 1e9
        }
        if free[2] > free[0] {
            let lock_wall = (free[2] - free[0]) / 1e9
            summary["lockstep_steps"] = free[3] - free[1]
            summary["lockstep_wall_s"] = lock_wall
            summary["lockstep_rtf"] = (free[3] - free[1]) / 250.0 / lock_wall
        }
        br.close()
    }
    gcs.close()
    write_file(f"{out}/track.csv", scenario.track_csv())
    if sim.tracing { write_file(f"{out}/states.csv", sim.trace_csv()) }
    write_file(f"{out}/summary.json", json.stringify(summary))
    write_file(f"{out}/events.log", "\n".join(gcs.log) + "\n")
    print(json.stringify(summary))
    return ok
}

#: `fly` in a worker isolate feeding pose snapshots to `render_frames` (GPU calls are main-isolate only).
pub fn fly_worker(
    simulator: str,
    out: str,
    seed: int,
    scenario_name: str,
    world: str,
    feed: Channel[list[float]]
) -> bool {
    return fly(simulator, out, seed, scenario_name, world, feed)
}

#: `fly` with the rendered sensors: the flight runs in a worker isolate and this isolate renders every 30 Hz frame of
#: the cameras and lidar from its snapshots; the render counters are added to `summary.json`.
pub fn fly_rendered(simulator: str, out: str, seed: int, scenario_name: str, world: str) -> bool {
    let rig = X500Rig(seed)
    let ch = Channel[list[float]](8)
    let worker = spawn(fly_worker, simulator, out, seed, scenario_name, world, ch)
    let stats = render_frames(rig, false, ch)
    let ok: bool = worker.join()
    let summary: dict[str, any] = json.parse(read_file(f"{out}/summary.json"))
    summary["rendered_frames"] = int(stats[0])
    summary["render_s"] = stats[1]
    summary["render_wait_s"] = stats[2]
    summary["render_idle_s"] = stats[3]
    write_file(f"{out}/summary.json", json.stringify(summary))
    print(json.stringify(summary))
    return ok
}

#: The physics and sensor side of `bench --full`, in a worker isolate: `n` steps, each frame sent to `feed`.
pub fn bench_worker(n: int, feed: Channel[list[float]]) -> list[float] {
    let sim = Sim(7)
    sim.state = physics.initial_state(0.0, 0.0, 2.0)
    let hover = x500.motor_speed(0.7284, true)
    for i in 0..4 { sim.state[physics.S_ROTOR + i] = hover }
    sim.set_controls([0.7284, 0.7284, 0.7284, 0.7284], true)
    let ff = FrameFeed(feed, 7)
    var bytes_out = 0
    let t0 = monotonic_ns()
    for _k in 0..n {
        for f in sim.messages() { bytes_out += f.len() }
        let _q = ff.update(sim)
        sim.step()
    }
    let wall = (monotonic_ns() - t0) / 1e9
    ff.finish()
    return [wall, float(bytes_out), float(ff.airspeed_samples), ff.send_ns / 1e9]
}

#: Standalone speed: `seconds` of sim time with physics, IMU, baro, mag, GPS and HIL message encoding, and with
#: `full` also the rendered sensors of `X500Rig` (RGB 1920x1080 and depth 640x480 at 30 Hz, a 1080-ray lidar at
#: 30 Hz, airspeed at 50 Hz), hovering 2 m up. Returns the real-time factor.
pub fn bench(seconds: float = 60.0, full: bool = false) -> float {
    let n = int(seconds * 250.0)
    if full {
        let rig = X500Rig(7)
        if not rig.rendering() {
            throw RuntimeError("full-sensor bench needs a Metal GPU with ray tracing")
        }
        let ch = Channel[list[float]](8)
        let t0 = monotonic_ns()
        let worker = spawn(bench_worker, n, ch)
        let stats = render_frames(rig, false, ch)
        let side: list[float] = worker.join()
        let wall = (monotonic_ns() - t0) / 1e9
        let rtf = n / 250.0 / wall
        print(
            f"{n} steps ({seconds} s sim) with rendered sensors in {wall:.3f} s wall: real-time factor {rtf:.1f}; simulation side {side[0]:.3f} s ({n / 250.0 / side[0]:.1f}x, {side[3]:.3f} s blocked sending frames), {int(side[1])} bytes encoded"
        )
        print(
            f"rendered: {int(stats[0])} frames of rgb {RGB_WIDTH}x{RGB_HEIGHT}, depth {DEPTH_WIDTH}x{DEPTH_HEIGHT} and a {LIDAR_SAMPLES}-ray lidar, render thread time {stats[1]:.3f} s (waiting on the GPU {stats[2]:.3f} s, for frames {stats[3]:.3f} s); airspeed {int(side[2])} samples"
        )
        return rtf
    }
    let sim = Sim(7)
    sim.state = physics.initial_state(0.0, 0.0, 2.0)
    let hover = x500.motor_speed(0.7284, true)
    for i in 0..4 { sim.state[physics.S_ROTOR + i] = hover }
    sim.set_controls([0.7284, 0.7284, 0.7284, 0.7284], true)
    var bytes_out = 0
    let t0 = monotonic_ns()
    for _k in 0..n {
        for f in sim.messages() { bytes_out += f.len() }
        sim.step()
    }
    let wall = (monotonic_ns() - t0) / 1e9
    let rtf = n / 250.0 / wall
    print(
        f"{n} steps ({seconds} s sim) in {wall:.3f} s wall: {n / wall:.0f} steps/s, real-time factor {rtf:.1f}, {bytes_out} bytes encoded"
    )
    return rtf
}

#: The model in `path`: MJCF for .xml, SDF for .sdf and .world, URDF for .urdf.
pub fn load_file(path: str) -> Builder {
    if path.ends_with(".xml") or path.ends_with(".mjcf") { return load_mjcf(path) }
    if path.ends_with(".sdf") or path.ends_with(".world") { return load_sdf(path) }
    if path.ends_with(".urdf") { return load_urdf(path) }
    throw ValueError(f"{path}: expected an .xml (MJCF), .sdf, .world or .urdf file")
}

#: Simulate the model in `path` for `seconds` of sim time (forever when negative): in a window unless `headless`,
#: on jaiROS when `ros`, into an MP4 at `out` when given, paced to real time when `rtf` (headless runs otherwise go
#: as fast as they can). Prints the achieved real-time factor.
pub fn run_file(
    path: str,
    headless: bool,
    with_ros: bool,
    seconds: float,
    out: str?,
    rtf: bool
) -> void {
    let w = World(load_file(path).build())
    let m: any = w.model
    let sensors = RobotSensors(w)
    let made = sensors.from_plugins()
    print(
        f"jaiZebo: {path}: {m.nbody - 1} bodies, {m.njnt} joints, {m.nu} actuators, {made} sensors"
    )
    var bridge: RosBridge? = null
    if with_ros {
        ros.init()
        bridge = RosBridge(w, ros.Node("jaizebo"), sensors)
        print(
            "publishing /clock, /tf, /joint_states and sensor topics; listening on cmd_vel and joint_commands/*"
        )
    }
    let tick = fn() -> void {
        let b = bridge
        if b is not null {
            b.tick()
        } elif sensors.sensors.len() > 0 {
            let _s = sensors.update()
        }
    }
    let t0 = monotonic_ns()
    let dt = m.opt[0]
    let target = out
    if target is not null {
        let n = record(w, target, if seconds > 0.0 { seconds } else { 5.0 }, on_step: |_w| tick())
        print(f"wrote {target} ({n} frames)")
    } elif not headless {
        SimViewer(w, on_step: |_w| tick()).run(seconds: seconds)
    } else {
        let n = if seconds >= 0.0 { int(seconds / dt + 0.5) } else { -1 }
        var k = 0
        while n < 0 or k < n {
            tick()
            w.step()
            k += 1
            if rtf {
                let ahead = int(w.time * 1e9) - (monotonic_ns() - t0)
                if ahead > 1_000_000 { let _late = sleep_until_ns(monotonic_ns() + ahead) }
            }
        }
    }
    let wall = (monotonic_ns() - t0) / 1e9
    print(
        f"{w.steps} steps, {w.time:.3f} s sim in {wall:.3f} s wall, real-time factor {w.time / max(wall, 1e-9):.2f}"
    )
    if with_ros { ros.shutdown() }
}

fn _run_args(args: list[str]) -> void {
    if args.len() < 2 or args[1].starts_with("--") {
        print(
            "usage: jaizebo run <file.xml|file.sdf|file.urdf> [--headless] [--ros] [--seconds S] [--record out.mp4] [--rtf]"
        )
        os.exit(2)
    }
    var headless = false
    var with_ros = false
    var rtf = false
    var seconds = -1.0
    var out: str? = null
    var k = 2
    while k < args.len() {
        let a = args[k]
        if a == "--headless" {
            headless = true
        } elif a == "--ros" {
            with_ros = true
        } elif a == "--rtf" {
            rtf = true
        } elif a == "--seconds" and k + 1 < args.len() {
            seconds = args[k + 1].to_float() ?? -1.0
            k += 1
        } elif a == "--record" and k + 1 < args.len() {
            out = args[k + 1]
            k += 1
        } else {
            print(f"unknown option {a}")
            os.exit(2)
        }
        k += 1
    }
    if headless and seconds < 0.0 and not with_ros and out is null { seconds = 10.0 }
    run_file(args[1], headless, with_ros, seconds, out, rtf)
}

fn main() {
    let args = _args()
    let cmd = if args.len() > 0 { args[0] } else { "serve" }
    if cmd == "serve" {
        serve()
    } elif cmd == "fly" {
        let simulator = if args.len() > 1 { args[1] } else { "jaizebo" }
        let out = if args.len() > 2 { args[2] } else { f"{os.temp_dir()}/jaizebo-{simulator}" }
        let seed = if args.len() > 3 { args[3].to_int() ?? 1 } else { 1 }
        let scenario_name = if args.len() > 4 { args[4] } else { "mission" }
        let world = if args.len() > 5 { args[5] } else { "default" }
        let render = args.len() > 6 and args[6] == "--render"
        let ok = if render and simulator == "jaizebo" {
            fly_rendered(simulator, out, seed, scenario_name, world)
        } else {
            fly(simulator, out, seed, scenario_name, world)
        }
        if not ok { os.exit(1) }
    } elif cmd == "prime" {
        let out = if args.len() > 1 { args[1] } else { f"{os.temp_dir()}/jaizebo-px4" }
        if not prime(out) { os.exit(1) }
    } elif cmd == "bench" {
        let full = args.contains("--full")
        let rest = args.filter(|a| a != "--full")
        let _rtf = bench(if rest.len() > 1 { rest[1].to_float() ?? 60.0 } else { 60.0 }, full)
    } elif cmd == "run" {
        _run_args(args)
    } else {
        print(
            "usage: jaizebo [serve | prime [px4-dir] | fly jaizebo|gz [out-dir] [seed] [mission|steps] [default|windy] [--render] | bench [seconds] [--full] | run <file> [--headless] [--ros] [--seconds S] [--record out.mp4] [--rtf (pace headless runs to real time)]]"
        )
        os.exit(2)
    }
}
