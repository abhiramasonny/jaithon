#: `fleet fly <sim> <out> <vehicle> [seed] [world] [--aero]`: fly PX4 SITL's scenario for a vehicle other than the x500
#: on stock Gazebo (`gz`) or jaiZebo, writing the run directory as `cli.fly` does.
import std.json as json
import std.os as os
from std.io import write_file
from std.time import monotonic_ns, sleep_until_ns
from .airframe_sim import AirframeSim, AirframeBridge
import .px4 as px4
from .fw_scenario import FwScenario, circuit, vtol_circuit
from .scenario import Gcs, Scenario
import .vehicles as vehicles
from .vehicles import Vehicle

const SETTLE_STEPS: int = 500

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("fleet.jai") { return all[k + 1:].filter(|x| x != "--") }
    }
    return all
}

#: A pump that steps the bridge once, paced to wall time until PX4's logger runs; `free` records the
#: wall time and step count when lockstep starts running free.
fn _paced(b: AirframeBridge, gcs: Gcs, free: list[int]) -> fn() -> void {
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

fn _settled(v: Vehicle, seed: int, world: str = "default") -> AirframeSim {
    let sim = AirframeSim(v, seed, world)
    for _k in 0..SETTLE_STEPS { sim.step() }
    return sim
}

#: First boot of PX4 against jaiZebo in `out`: set `px4.PRIMED_PARAMS` so the real boot keeps them.
pub fn prime(out: str, v: Vehicle, seed: int = 1) -> bool {
    let sim = _settled(v, seed)
    let bridge = AirframeBridge(sim)
    let gcs = Gcs()
    let proc = px4.launch("jaizebo", out, v.world, v.name)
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

#: Fly the scenario of `vehicle` on `simulator` into `out`; true when it landed and disarmed.
pub fn fly(
    simulator: str,
    out: str,
    vehicle: str,
    seed: int = 1,
    world: str = "",
    aero: bool = false
) -> bool {
    let v = vehicles.get(vehicle)
    let w = if world == "" { v.world } else { world }
    if simulator == "jaizebo" and w != "default" {
        throw ValueError(
            f"jaiZebo models only the default world for {vehicle} (no wind, elevation 488 m)"
        )
    }
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    if simulator == "jaizebo" and not prime(out, v, seed) {
        throw OSError("PX4 parameter priming failed")
    }
    let gcs = Gcs()
    var bridge: AirframeBridge? = null
    var sim: AirframeSim? = null
    if simulator == "jaizebo" {
        let s = _settled(v, seed, w)
        s.tracing = true
        sim = s
        bridge = AirframeBridge(s)
    }
    let proc = px4.launch(simulator, out, w, vehicle)
    let wall0 = monotonic_ns()
    var pump: fn() -> void = || gcs.poll(0.002)
    let free: list[int] = [0, 0, 0, 0]
    if bridge is not null {
        if not bridge.accept(60.0) {
            px4.stop(proc, simulator, out)
            throw OSError("PX4 did not connect to jaiZebo")
        }
        pump = _paced(bridge, gcs, free)
    }
    let plan = if v.kind == "vtol" { vtol_circuit() } else { circuit() }
    let scenario = FwScenario(gcs, pump, plan, aero)
    var ok = false
    try {
        ok = scenario.run()
    } catch e {
        print(f"scenario failed: {e}")
    }
    let wall = (monotonic_ns() - wall0) / 1e9
    px4.stop(proc, simulator, out)
    let summary: dict[str, any] = {
        "simulator": simulator,
        "vehicle": vehicle,
        "world": w,
        "seed": seed,
        "aero": aero,
        "ok": ok,
        "events_ms": scenario.events,
        "wall_s": wall,
        "sim_s": gcs.time_ms / 1000.0,
    }
    if bridge is not null and sim is not null {
        summary["steps"] = sim.steps
        summary["actuator_messages"] = bridge.actuator_messages
        summary["timeouts"] = bridge.timeouts
        summary["sim_cpu_s"] = bridge.sim_ns / 1e9
        if free[0] > 0 {
            let lock_wall = (monotonic_ns() - free[0]) / 1e9
            summary["lockstep_rtf"] = (sim.steps - free[1]) / 250.0 / lock_wall
        }
        bridge.close()
        write_file(f"{out}/states.csv", sim.trace_csv())
    }
    gcs.close()
    write_file(f"{out}/summary.json", json.stringify(summary))
    write_file(f"{out}/events.log", "\n".join(gcs.log) + "\n")
    print(json.stringify(summary))
    return ok
}

fn main() {
    let args = _args()
    if args.len() < 4 or args[0] != "fly" {
        print("usage: fleet fly gz|jaizebo <out-dir> <vehicle> [seed] [default|windy] [--aero]")
        os.exit(2)
    }
    let seed = if args.len() > 4 { args[4].to_int() ?? 1 } else { 1 }
    let aero = args.contains("--aero")
    let rest = args.filter(|a| a != "--aero")
    let world = if rest.len() > 5 { rest[5] } else { "" }
    if not fly(rest[1], rest[2], rest[3], seed, world, aero) { os.exit(1) }
}
