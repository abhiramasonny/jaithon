#: Fly a scenario with JaiPX4 on jaiZebo and write the sensor path's inputs (HIL frames, estimator bias and flags,
#: arming, land state) as a sensref event file: `record.jai -- <out> [scenario] [seed] [seconds]`.
import std.os as os
from std.io import write_file
from jaipx4.gcs import Gcs
from jaipx4.paramstore import ParamStore
from jaipx4.px4sitl import make_sim
from jaipx4.scenarios import Scenario
from jaipx4.sitl import Sitl

fn main() -> int {
    let args = os.argv().filter(|a| a != "--")
    var k = 0
    for (i, a) in args.enumerate() {
        if a.ends_with("record.jai") { k = i + 1 }
    }
    let out = args[k]
    let scenario = if args.len() > k + 1 { args[k + 1] } else { "mission" }
    let seed = if args.len() > k + 2 { args[k + 2].to_int() ?? 1 } else { 1 }
    let seconds = if args.len() > k + 3 { args[k + 3].to_int() ?? 0 } else { 0 }
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 0.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let gcs = Gcs(0)
    let sitl = Sitl(make_sim(scenario, seed), params, 0, gcs.port(), -1, 0, "")
    var tape: list[str] = []
    sitl.stack.sensors.tape = tape
    let limit = seconds * 1000000
    let pump = fn() -> void {
        if limit > 0 and sitl.stack.now > limit {
            throw ValueError("time limit")
        }
        sitl.step()
    }
    let s = Scenario(gcs, pump)
    try {
        let _ok = s.mission()
    } catch e {
        print(f"stopped: {e}")
    }
    var lines: list[str] = []
    let prefixes = ["CAL_", "SENS_", "IMU_", "SYS_HAS_", "GNSS_"]
    for i in 0..params.count() {
        let name = params.names[i]
        for p in prefixes {
            if name.starts_with(p) {
                lines.push(f"P {name} {params.values[i]}")
                break
            }
        }
    }
    for l in tape { lines.push(l) }
    write_file(out, "\n".join(lines) + "\n")
    print(f"{tape.len()} events to {out}")
    return 0
}
