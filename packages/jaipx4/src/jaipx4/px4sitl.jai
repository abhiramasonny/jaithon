#: Reference flights: the unmodified PX4 SITL binary on jaiZebo (simulator_mavlink lockstep) flying the JaiPX4
#: scenarios with the same ground-station driver, so JaiPX4's flights can be compared against PX4's own.
import std.json as json
import std.os as os
from std.io import write_file
from std.time import monotonic_ns, sleep_until_ns
from jaizebo.bridge import Bridge
from jaizebo.sim import Sim
import jaizebo.px4 as px4
import jaizebo.x500 as x500
import jaizebo.cli as zcli
from .gcs import Gcs
from .scenarios import Scenario

const SETTLE_STEPS: int = 500

#: The wind of PX4's `windy.sdf` world (ENU, m/s).
pub let WINDY: list[float] = [5.0, 2.0, 0.0]

#: A jaiZebo x500 for `scenario` with `seed`: wind for `wind`, settled on its skids.
pub fn make_sim(scenario: str, seed: int) -> Sim {
    let sim = Sim(seed)
    if scenario == "wind" {
        for k in 0..3 { sim.params[x500.P_WIND + k] = WINDY[k] }
    }
    for _k in 0..SETTLE_STEPS { sim.step() }
    return sim
}

#: Run `scenario` on `gcs` with `pump`; true when it completed.
pub fn fly_scenario(scenario: str, gcs: Gcs, pump: fn() -> void) -> Scenario {
    let s = Scenario(gcs, pump)
    try {
        if scenario == "steps" {
            let _ok = s.steps()
        } else {
            let _ok = s.mission()
        }
    } catch e {
        print(f"scenario failed: {e}")
    }
    return s
}

#: Write the run's summary, trajectory and event log into `out`.
pub fn write_results(out: str, s: Scenario, summary: dict[str, any]) -> void {
    summary["ok"] = s.ok
    summary["events_ms"] = s.events
    summary["sim_s"] = s.gcs.time_ms / 1000.0
    write_file(f"{out}/track.csv", s.track_csv())
    write_file(f"{out}/summary.json", json.stringify(summary))
    write_file(f"{out}/events.log", "\n".join(s.gcs.log) + "\n")
}

#: Fly `scenario` with PX4 SITL on jaiZebo into `out` (PX4's log under `out/fs/log`).
pub fn fly_px4(scenario: str, out: str, seed: int = 1) -> bool {
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    if not zcli.prime(out, seed) { throw OSError("PX4 parameter priming failed") }
    let sim = make_sim(scenario, seed)
    let bridge = Bridge(sim)
    let gcs = Gcs(14550)
    let proc = px4.launch("jaizebo", out)
    let wall0 = monotonic_ns()
    if not bridge.accept(60.0) {
        px4.stop(proc, "jaizebo")
        bridge.close()
        gcs.close()
        throw OSError("PX4 did not connect to jaiZebo")
    }
    let wall_start = monotonic_ns()
    let sim_start = sim.time_us
    let pump = fn() -> void {
        bridge.step()
        if not gcs.logging {
            let ahead = (sim.time_us - sim_start) * 1000 - (monotonic_ns() - wall_start)
            if ahead > 1000000 { let _late = sleep_until_ns(monotonic_ns() + ahead) }
        }
    }
    let s = fly_scenario(scenario, gcs, pump)
    px4.stop(proc, "jaizebo")
    let summary: dict[str, any] = {
        "autopilot": "px4",
        "scenario": scenario,
        "seed": seed,
        "wall_s": (monotonic_ns() - wall0) / 1e9,
        "steps": sim.steps,
        "timeouts": bridge.timeouts,
    }
    bridge.close()
    gcs.close()
    write_results(out, s, summary)
    print(json.stringify(summary))
    return s.ok
}
