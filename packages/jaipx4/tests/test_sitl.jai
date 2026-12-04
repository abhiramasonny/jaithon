#: End to end on jaiZebo's x500 with no PX4 binary: boot, EKF2 alignment, arming checks, AUTO_TAKEOFF to
#: MIS_TAKEOFF_ALT, the switch to Hold, PX4's hover motor command, a commanded landing and disarm by landing.
import std.math as math
from std.test import assert_eq, assert_true, assert_false, assert_near
from jaipx4.paramstore import ParamStore
from jaipx4.px4sitl import make_sim
from jaipx4.sitl import Sitl
from jaipx4.topics import VehicleCommand, NAV_AUTO_LOITER, NAV_AUTO_TAKEOFF, NAV_AUTO_LAND

fn _cmd(c: int, params: list[float]) -> VehicleCommand {
    let v = VehicleCommand(c, params)
    v.from_external = true
    v.source_system = 255
    v.source_component = 190
    return v
}

fn test_takeoff_hold_land_disarm() -> void {
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 0.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let sitl = Sitl(make_sim("mission", 3), params, 0, 9, -1, 0, "")
    sitl.links = []
    let s = sitl.stack
    let nan = math.NAN
    var motor_sum = 0.0
    var motor_n = 0
    var hold_at = -1
    var t = 0
    while t < 20000000 {
        sitl.step()
        t = s.now
    }
    s.command(_cmd(400, [1.0]))
    s.command(_cmd(22, [0.0, 0.0, 0.0, nan, nan, nan, nan]))
    var landed_cmd = false
    var disarmed_at = -1
    for _k in 0..(250 * 60) {
        sitl.step()
        t = s.now
        let nav = s.commander.status.nav_state
        if hold_at < 0 and nav == NAV_AUTO_LOITER and s.armed() { hold_at = t }
        if hold_at > 0 and t > hold_at + 5000000 and t < hold_at + 15000000 {
            motor_sum += s.motors[0] + s.motors[1] + s.motors[2] + s.motors[3]
            motor_n += 4
        }
        if hold_at > 0 and not landed_cmd and t > hold_at + 15000000 {
            assert_near(s.ekf2.lpos.z, -5.0, 0.25)
            assert_near(sitl.sim.state[2], 5.0 + 0.23, 0.35)
            landed_cmd = true
            s.command(_cmd(21, [0.0, 0.0, 0.0, nan, nan, nan, nan]))
        }
        if landed_cmd and not s.armed() {
            disarmed_at = t
            break
        }
    }
    assert_true(hold_at > 0, "never reached Hold")
    assert_true(hold_at < 20000000 + 12000000, f"takeoff took {(hold_at - 20000000) / 1e6} s")
    assert_near(motor_sum / float(motor_n), 0.7283, 0.01)
    assert_true(disarmed_at > 0, "never disarmed after landing")
    assert_false(s.armed())
    assert_eq(s.commander.status.latest_disarming_reason, 6)
}
