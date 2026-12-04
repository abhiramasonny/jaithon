#: `fleet fly <sim> <out> <vehicle> [seed] [world]`: fly PX4 SITL's scenario for a vehicle other than the x500
#: on stock Gazebo (`gz`) or jaiZebo, writing the run directory as `cli.fly` does.
import std.json as json
import std.os as os
from std.io import write_file
from std.time import monotonic_ns
import .px4 as px4
from .fw_scenario import FwScenario
from .scenario import Gcs
import .vehicles as vehicles

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("fleet.jai") { return all[k + 1:].filter(|x| x != "--") }
    }
    return all
}

#: Fly the scenario of `vehicle` on `simulator` into `out`; true when it landed and disarmed.
pub fn fly(simulator: str, out: str, vehicle: str, seed: int = 1, world: str = "") -> bool {
    let v = vehicles.get(vehicle)
    let w = if world == "" { v.world } else { world }
    if simulator != "gz" { throw ValueError(f"{vehicle} is not modelled in jaiZebo yet") }
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    let gcs = Gcs()
    let proc = px4.launch(simulator, out, w, vehicle)
    let wall0 = monotonic_ns()
    let pump: fn() -> void = || gcs.poll(0.002)
    let scenario = FwScenario(gcs, pump)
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
        "ok": ok,
        "events_ms": scenario.events,
        "wall_s": wall,
        "sim_s": gcs.time_ms / 1000.0,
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
        print("usage: fleet fly gz|jaizebo <out-dir> <vehicle> [seed] [world]")
        os.exit(2)
    }
    let seed = if args.len() > 4 { args[4].to_int() ?? 1 } else { 1 }
    let world = if args.len() > 5 { args[5] } else { "" }
    if not fly(args[1], args[2], args[3], seed, world) { os.exit(1) }
}
