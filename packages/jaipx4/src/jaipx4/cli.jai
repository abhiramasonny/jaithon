#: The `jaipx4` command: `fly` flies a scenario with JaiPX4 on jaiZebo, `reference` flies it with PX4 SITL on jaiZebo,
#: `serve` runs JaiPX4 SITL paced to real time for QGroundControl (UDP 18570 to 14550, onboard 14580 to 14540).
import std.json as json
import std.os as os
from std.time import monotonic_ns, sleep_until_ns
from .gcs import Gcs
from .paramstore import ParamStore
from .px4sitl import make_sim, fly_scenario, write_results, fly_px4
from .sitl import Sitl

#: Parameters both autopilots get for the scenarios (jaiZebo's `COMMON_PARAMS`): no data-link failsafe, 5 m takeoff.
pub let SCENARIO_PARAMS: dict[str, float] = {"NAV_DLL_ACT": 0.0, "MIS_TAKEOFF_ALT": 5.0}

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("cli.jai") { return all.slice(k + 1, all.len()).filter(|x| x != "--") }
    }
    return all
}

#: Fly `scenario` with JaiPX4 into `out` (`out/log/jaipx4.ulg`, summary, track, events).
pub fn fly(scenario: str, out: str, seed: int = 1) -> bool {
    let _rm = os.run(["rm", "-rf", out])
    let _mk = os.run_checked(["mkdir", "-p", f"{out}/log"])
    let params = ParamStore()
    for name in SCENARIO_PARAMS.keys() { let _c = params.set(name, SCENARIO_PARAMS[name]) }
    let gcs = Gcs(0)
    let sim = make_sim(scenario, seed)
    let sitl = Sitl(sim, params, 0, gcs.port(), -1, 0, f"{out}/log/jaipx4.ulg")
    let wall0 = monotonic_ns()
    let cap = if scenario == "manual" { 50.0 } else { 10.0 }
    for link in sitl.links { link.cap_rates(cap) }
    let pump = fn() -> void { for _k in 0..sitl.io_every { sitl.step() } }
    let s = fly_scenario(scenario, gcs, pump)
    let wall = (monotonic_ns() - wall0) / 1e9
    let summary: dict[str, any] = {
        "autopilot": "jaipx4",
        "scenario": scenario,
        "seed": seed,
        "wall_s": wall,
        "steps": sitl.steps,
        "rtf": sitl.steps / 250.0 / wall,
    }
    sitl.close()
    gcs.close()
    write_results(out, s, summary)
    print(json.stringify(summary))
    return s.ok
}

#: Run JaiPX4 SITL for QGroundControl until interrupted (or for `seconds` of sim time when positive). With a `root`
#: the links serve it over MAVLink FTP (PX4's SITL working directory: `etc/extras`, logs in `fs/log/<date>`).
pub fn serve(
    seconds: float = -1.0,
    realtime: bool = true,
    gcs_remote: int = 14550,
    log_dir: str = "",
    gcs_local: int = 18570,
    onboard_local: int = 14580,
    root: str = ""
) -> void {
    let sim = make_sim("mission", 1)
    let params = ParamStore()
    let path = if log_dir == "" { "" } else { f"{log_dir}/jaipx4.ulg" }
    if log_dir != "" { let _mk = os.run_checked(["mkdir", "-p", log_dir]) }
    if root != "" { let _mk = os.run_checked(["mkdir", "-p", f"{root}/fs"]) }
    let sitl = Sitl(sim, params, gcs_local, gcs_remote, onboard_local, 14540, path, root)
    print(
        f"JaiPX4 SITL: x500 on jaiZebo; MAVLink GCS link UDP 127.0.0.1:{gcs_local} -> {gcs_remote}, onboard {onboard_local} -> 14540"
    )
    let t0 = monotonic_ns()
    let sim0 = sim.time_us
    let n = if seconds > 0.0 { int(seconds * 250.0) } else { -1 }
    var k = 0
    while n < 0 or k < n {
        sitl.step()
        k += 1
        if realtime {
            let ahead = (sim.time_us - sim0) * 1000 - (monotonic_ns() - t0)
            if ahead > 1000000 { let _late = sleep_until_ns(monotonic_ns() + ahead) }
        }
    }
    sitl.close()
}

fn main() {
    let args = _args()
    let cmd = if args.len() > 0 { args[0] } else { "help" }
    if cmd == "fly" and args.len() >= 3 {
        let seed = if args.len() > 3 { args[3].to_int() ?? 1 } else { 1 }
        if not fly(args[1], args[2], seed) { os.exit(1) }
    } elif cmd == "reference" and args.len() >= 3 {
        let seed = if args.len() > 3 { args[3].to_int() ?? 1 } else { 1 }
        if not fly_px4(args[1], args[2], seed) { os.exit(1) }
    } elif cmd == "serve" {
        var seconds = -1.0
        var realtime = true
        var remote = 14550
        var logs = ""
        var local = 18570
        var onboard = 14580
        var root = ""
        var i = 1
        while i < args.len() {
            if args[i] == "--seconds" and i + 1 < args.len() {
                seconds = args[i + 1].to_float() ?? -1.0
                i += 1
            } elif args[i] == "--fast" {
                realtime = false
            } elif args[i] == "--gcs-port" and i + 1 < args.len() {
                remote = args[i + 1].to_int() ?? 14550
                i += 1
            } elif args[i] == "--gcs-local" and i + 1 < args.len() {
                local = args[i + 1].to_int() ?? 18570
                i += 1
            } elif args[i] == "--onboard-local" and i + 1 < args.len() {
                onboard = args[i + 1].to_int() ?? 14580
                i += 1
            } elif args[i] == "--log" and i + 1 < args.len() {
                logs = args[i + 1]
                i += 1
            } elif args[i] == "--root" and i + 1 < args.len() {
                root = args[i + 1]
                i += 1
            }
            i += 1
        }
        if root == "" { root = f"{os.temp_dir()}/jaipx4-{local}" }
        serve(seconds, realtime, remote, logs, local, onboard, root)
    } else {
        print(
            "usage: jaipx4 fly <mission|steps|wind|manual> <out-dir> [seed] | reference <mission|steps|wind|manual> <out-dir> [seed] | serve [--seconds S] [--fast] [--gcs-port P] [--gcs-local P] [--onboard-local P (-1 disables)] [--log DIR] [--root DIR (default $TMPDIR/jaipx4-<gcs-local>)]"
        )
        os.exit(2)
    }
}
