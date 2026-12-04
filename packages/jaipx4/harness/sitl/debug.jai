#: Drives the JaiPX4 SITL directly (no ground station): arm and take off at a fixed time and print the stack's state
#: every half second. `debug.jai -- [seconds]`.
import std.os as os
from std.time import monotonic_ns
from jaipx4.paramstore import ParamStore
from jaipx4.px4sitl import make_sim
from jaipx4.sitl import Sitl
from jaipx4.topics import VehicleCommand
import std.math as math

fn main() {
    let args = os.argv().filter(|a| a != "--")
    let seconds = (args[args.len() - 1].to_float() ?? 40.0)
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 0.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let sitl = Sitl(make_sim("mission", 1), params, 0, 9, -1, 0, "")
    let s = sitl.stack
    var next = 0
    var armed_cmd = false
    var takeoff_cmd = false
    let t0 = monotonic_ns()
    let n = int(seconds * 250.0)
    for _k in 0..n {
        sitl.step()
        let t = s.now
        if not armed_cmd and t > 20000000 {
            armed_cmd = true
            let c = VehicleCommand(400, [1.0])
            c.from_external = true
            s.command(c)
        }
        if not takeoff_cmd and t > 20100000 {
            takeoff_cmd = true
            let c = VehicleCommand(22, [0.0, 0.0, 0.0, math.NAN, math.NAN, math.NAN, math.NAN])
            c.from_external = true
            s.command(c)
        }
        for (sev, text) in s.messages { print(f"  msg {sev}: {text}") }
        if t >= next {
            next = t + 500000
            let l = s.ekf2.lpos
            let tr = s.trajectory
            let cur = s.triplet.current
            let st = s.commander.status
            print(
                f"t={t / 1e6:6.2f} nav={st.nav_state} arm={st.arming_state} land={s.land.landed}/{s.land.maybe_landed} z={l.z:6.2f} vz={l.vz:5.2f} sp.v={tr.velocity} sp.p={tr.position} want={s.constraints.want_takeoff} tko={s.pos.takeoff.state()} cur={cur.valid}/{cur.type_}/{cur.alt:.1f} thr={s.thrust_sp[2]:.3f} m0={s.motors[0]:.3f} task={s.flight_task.task()} pc={s.commander.control_mode.flag_multicopter_position_control_enabled}"
            )
        }
    }
    let wall = (monotonic_ns() - t0) / 1e9
    print(f"wall {wall:.2f} s, rtf {seconds / wall:.2f}")
}
