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
    for _k in 0..250 * 60 {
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

fn test_data_link_loss_returns_and_lands() -> void {
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 2.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let sitl = Sitl(make_sim("mission", 4), params, 0, 9, -1, 0, "")
    sitl.links = []
    let s = sitl.stack
    let nan = math.NAN
    var t = 0
    while t < 20000000 {
        sitl.step()
        t = s.now
        s.gcs_heartbeat(t)
    }
    s.command(_cmd(400, [1.0]))
    s.command(_cmd(22, [0.0, 0.0, 0.0, nan, nan, nan, nan]))
    var hold_at = -1
    var lost_at = -1
    var rtl_at = -1
    var disarmed_at = -1
    var hold_during_delay = false
    for _k in 0..250 * 120 {
        sitl.step()
        t = s.now
        let nav = s.commander.status.nav_state
        if hold_at < 0 and nav == NAV_AUTO_LOITER and s.armed() { hold_at = t }
        if hold_at < 0 or t < hold_at + 3000000 { s.gcs_heartbeat(t) }
        if lost_at < 0 and s.commander.status.gcs_connection_lost { lost_at = t }
        if lost_at > 0 and rtl_at < 0 and t < lost_at + 4000000 and nav == NAV_AUTO_LOITER {
            hold_during_delay = true
        }
        if rtl_at < 0 and nav == 5 { rtl_at = t }
        if rtl_at > 0 and not s.armed() {
            disarmed_at = t
            break
        }
    }
    assert_true(lost_at > 0, "link loss not detected")
    let detect = lost_at - hold_at
    assert_true(detect >= 12900000 and detect < 13300000, "loss detected after COM_DL_LOSS_T")
    assert_true(hold_during_delay, "no hold before the failsafe action")
    let delay = rtl_at - lost_at
    assert_true(delay > 4500000 and delay < 5500000, "return after COM_FAIL_ACT_T")
    assert_true(disarmed_at > 0, "never landed and disarmed")
    assert_near(sitl.sim.state[0], 0.0, 1.5)
    assert_near(sitl.sim.state[1], 0.0, 1.5)
}
