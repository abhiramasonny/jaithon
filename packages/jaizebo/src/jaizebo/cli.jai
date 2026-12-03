#: The `jaizebo` command: `serve` waits for PX4 on TCP 4560, `prime` readies a PX4 directory, `fly` runs the scenario against PX4 on
#: jaiZebo or stock Gazebo, `bench` measures standalone speed with full sensors.
import std.json as json
import std.os as os
from std.io import write_file
from std.time import monotonic_ns, sleep_until_ns
import .px4 as px4
from .bridge import Bridge
from .scenario import Gcs, Scenario
from .sim import Sim

const SETTLE_STEPS: int = 500

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("cli.jai") { return all[k + 1:] }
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
    px4.stop(proc, "jaizebo")
    bridge.close()
    gcs.close()
    return ok
}

#: Fly the scenario with PX4 on `simulator` (`jaizebo` or `gz`), writing results into `out`.
pub fn fly(simulator: str, out: str, seed: int = 1) -> bool {
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    if simulator == "jaizebo" and not prime(out, seed) {
        throw OSError("PX4 parameter priming failed")
    }
    let gcs = Gcs()
    var bridge: Bridge? = null
    let sim = Sim(seed)
    if simulator == "jaizebo" {
        for _k in 0..SETTLE_STEPS { sim.step() }
        bridge = Bridge(sim)
    }
    let proc = px4.launch(simulator, out)
    let wall0 = monotonic_ns()
    var ok = false
    var pump: fn() -> void = || gcs.poll(0.002)
    let free: list[int] = [0, 0, 0, 0]
    if simulator == "jaizebo" {
        let b = bridge ?? (throw ValueError("unreachable"))
        if not b.accept(60.0) {
            px4.stop(proc, simulator)
            throw OSError("PX4 did not connect to jaiZebo")
        }
        pump = _paced(b, gcs, free)
    }
    let scenario = Scenario(gcs, pump)
    try {
        ok = scenario.run()
        free[2] = monotonic_ns()
        free[3] = sim.steps
    } catch e {
        print(f"scenario failed: {e}")
    }
    let wall = (monotonic_ns() - wall0) / 1e9
    px4.stop(proc, simulator)
    let summary: dict[str, any] = {
        "simulator": simulator,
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
    write_file(f"{out}/summary.json", json.stringify(summary))
    write_file(f"{out}/events.log", "\n".join(gcs.log) + "\n")
    print(json.stringify(summary))
    return ok
}

#: Standalone speed: `seconds` of sim time with physics, full sensors and HIL message encoding.
pub fn bench(seconds: float = 60.0) -> float {
    let sim = Sim(7)
    let n = int(seconds * 250.0)
    var hover: list[float] = [0.7284, 0.7284, 0.7284, 0.7284]
    sim.set_controls(hover, true)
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

fn main() {
    let args = _args()
    let cmd = if args.len() > 0 { args[0] } else { "serve" }
    if cmd == "serve" {
        serve()
    } elif cmd == "fly" {
        let simulator = if args.len() > 1 { args[1] } else { "jaizebo" }
        let out = if args.len() > 2 { args[2] } else { f"{os.temp_dir()}/jaizebo-{simulator}" }
        let seed = if args.len() > 3 { args[3].to_int() ?? 1 } else { 1 }
        if not fly(simulator, out, seed) { os.exit(1) }
    } elif cmd == "prime" {
        let out = if args.len() > 1 { args[1] } else { f"{os.temp_dir()}/jaizebo-px4" }
        if not prime(out) { os.exit(1) }
    } elif cmd == "bench" {
        let _rtf = bench(if args.len() > 1 { args[1].to_float() ?? 60.0 } else { 60.0 })
    } else {
        print(
            "usage: jaizebo [serve | prime [px4-dir] | fly jaizebo|gz [out-dir] [seed] | bench [seconds]]"
        )
        os.exit(2)
    }
}
