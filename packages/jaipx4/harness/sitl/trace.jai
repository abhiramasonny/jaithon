#: Fly a scenario with JaiPX4 without catching errors, so a failure shows its traceback: `trace.jai -- <scenario> [seed]`.
import std.os as os
from jaipx4.gcs import Gcs
from jaipx4.paramstore import ParamStore
from jaipx4.px4sitl import make_sim
from jaipx4.scenarios import Scenario
from jaipx4.sitl import Sitl

fn main() {
    let args = os.argv().filter(|a| a != "--")
    var k = 0
    for (i, a) in args.enumerate() {
        if a.ends_with("trace.jai") { k = i + 1 }
    }
    let scenario = if args.len() > k { args[k] } else { "mission" }
    let seed = if args.len() > k + 1 { args[k + 1].to_int() ?? 1 } else { 1 }
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 0.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let gcs = Gcs(0)
    let sitl = Sitl(make_sim(scenario, seed), params, 0, gcs.port(), -1, 0, "")
    let pump = fn() -> void {
        try {
            sitl.step()
        } catch e {
            print(f"error in {sitl.stack.stage} at {sitl.stack.now}: {e}")
            throw e
        }
    }
    let s = Scenario(gcs, pump)
    let ok = if scenario == "steps" {
        s.steps()
    } elif scenario == "qgc" {
        s.qgc()
    } else {
        s.mission()
    }
    print(f"ok={ok}")
}
