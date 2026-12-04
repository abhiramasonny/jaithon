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
from std.os import Process
from .gcs import Gcs
from .scenarios import Scenario, FAILSAFES

const SETTLE_STEPS: int = 500

#: The PX4 instance the reference flights use (TCP 4560+i, MAVLink onboard link 14580+i to 14540+i, system id i+1),
#: away from instance 0's ports that interactive PX4 sessions use.
pub const INSTANCE: int = 3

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
        } elif scenario == "qgc" {
            let _ok = s.qgc()
        } elif scenario == "manual" {
            let _ok = s.manual()
        } elif FAILSAFES.contains(scenario) {
            let _ok = s.failsafe(scenario)
        } elif scenario == "posloss" {
            let _ok = s.posloss()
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

#: Start PX4 SITL as `instance` against jaiZebo in `workdir`, its console in `workdir/px4.log`.
pub fn launch(workdir: str, instance: int) -> Process {
    let _made = os.run_checked(["mkdir", "-p", workdir])
    let env = os.environ()
    for (k, v) in px4.environment("jaizebo").items() { env[k] = v }
    env["JAIZEBO_PX4_LOG"] = f"{workdir}/px4.log"
    let bin = f"{px4.build_dir()}/bin/px4"
    let script = "ulimit -n 2048; exec \"$0\" \"$@\" > \"$JAIZEBO_PX4_LOG\" 2>&1 < /dev/null"
    return os.spawn(
        [
            "/bin/sh",
            "-c",
            script,
            bin,
            "-d",
            "-i",
            f"{instance}",
            "-w",
            workdir,
            f"{px4.build_dir()}/etc",
        ],
        workdir,
        env
    )
}

fn _paced(sim: Sim, bridge: Bridge, gcs: Gcs) -> fn() -> void {
    let wall_start = monotonic_ns()
    let sim_start = sim.time_us
    return fn() -> void {
        bridge.step()
        if not gcs.logging {
            let ahead = (sim.time_us - sim_start) * 1000 - (monotonic_ns() - wall_start)
            if ahead > 1000000 {
                let _late = sleep_until_ns(monotonic_ns() + ahead)
            }
        }
    }
}

#: First boot in `out`: set `px4.PRIMED_PARAMS` over MAVLink so the real boot keeps them (see jaiZebo's notes).
pub fn prime(out: str, seed: int, instance: int) -> bool {
    let sim = make_sim("mission", seed)
    let bridge = Bridge(sim, instance)
    let gcs = Gcs(14540 + instance, instance + 1)
    let proc = launch(out, instance)
    var ok = false
    if bridge.accept(60.0) {
        try {
            let s = Scenario(gcs, _paced(sim, bridge, gcs))
            ok = s.prime(px4.PRIMED_PARAMS)
        } catch e {
            print(f"priming failed: {e}")
        }
    }
    px4.stop(proc, "jaizebo", out)
    bridge.close()
    gcs.close()
    return ok
}

#: Fly `scenario` with PX4 SITL on jaiZebo into `out` (PX4's log under `out/fs/log`).
pub fn fly_px4(scenario: str, out: str, seed: int = 1, instance: int = INSTANCE) -> bool {
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", out])
    if not prime(out, seed, instance) { throw OSError("PX4 parameter priming failed") }
    let sim = make_sim(scenario, seed)
    let bridge = Bridge(sim, instance)
    let gcs = Gcs(14540 + instance, instance + 1)
    let proc = launch(out, instance)
    let wall0 = monotonic_ns()
    if not bridge.accept(60.0) {
        px4.stop(proc, "jaizebo", out)
        bridge.close()
        gcs.close()
        throw OSError("PX4 did not connect to jaiZebo")
    }
    let s = fly_scenario(scenario, gcs, _paced(sim, bridge, gcs))
    px4.stop(proc, "jaizebo", out)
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
