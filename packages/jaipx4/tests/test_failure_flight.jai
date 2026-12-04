#: GPS loss by failure injection, flown in process on jaiZebo's x500: MAV_CMD_INJECT_FAILURE GPS off in Hold, the EKF's
#: position loss after EKF2_NOAID_TOUT, the commander's failsafe to Descend on baro height, landing, disarm, GPS back.
#: Bounds are PX4 SITL's own times on the same scenario (`posloss`, seed 1): failsafe 5.11 s, landed 13.83 s and
#: disarmed 15.84 s after the injection.
import std.math as math
from std.test import assert_eq, assert_true, assert_false
from jaipx4.paramstore import ParamStore
from jaipx4.px4sitl import make_sim
from jaipx4.sitl import Sitl
from jaipx4.stack import FlightStack
from jaipx4.topics import VehicleCommand, NAV_AUTO_LOITER, NAV_DESCEND

fn _cmd(c: int, params: list[float]) -> VehicleCommand {
    let v = VehicleCommand(c, params)
    v.from_external = true
    v.source_system = 255
    v.source_component = 190
    return v
}

fn _acked(s: FlightStack, command: int, result: int) -> bool {
    for a in s.take_acks() {
        if a.command == command and a.result == result { return true }
    }
    return false
}

fn _said(s: FlightStack, text: str) -> bool {
    for (_sev, t) in s.take_messages() {
        if t == text { return true }
    }
    return false
}

fn test_gps_off_in_hold_descends_lands_and_recovers() -> void {
    let params = ParamStore()
    let _a = params.set("NAV_DLL_ACT", 0.0)
    let _b = params.set("MIS_TAKEOFF_ALT", 5.0)
    let sitl = Sitl(make_sim("mission", 1), params, 0, 9, -1, 0, "")
    sitl.links = []
    let s = sitl.stack
    assert_true(s.failure_manager is not null)
    let nan = math.NAN
    while s.now < 20000000 { sitl.step() }
    s.command(_cmd(400, [1.0]))
    s.command(_cmd(22, [0.0, 0.0, 0.0, nan, nan, nan, nan]))
    var hold_at = -1
    while hold_at < 0 and s.now < 45000000 {
        sitl.step()
        if s.commander.status.nav_state == NAV_AUTO_LOITER and s.armed() and not s.land.landed {
            hold_at = s.now
        }
    }
    assert_true(hold_at > 0, "never reached Hold")
    while s.now < hold_at + 10000000 { sitl.step() }
    let _drop = s.take_acks()
    let _quiet = s.take_messages()
    s.command(_cmd(420, [4.0, 1.0, 1.0]))
    let injected = s.now
    assert_true(_acked(s, 420, 0), "injection not accepted")
    assert_true(_said(s, "Injected: gps off, instances 1"))
    var xy_lost = -1
    var descend = -1
    var landed = -1
    var disarmed = -1
    var z_lost = false
    for _k in 0..250 * 40 {
        sitl.step()
        let t = s.now - injected
        let l = s.ekf2.lpos
        if xy_lost < 0 and not l.xy_valid { xy_lost = t }
        if not l.z_valid { z_lost = true }
        let st = s.commander.status
        if descend < 0 and st.nav_state == NAV_DESCEND and st.failsafe { descend = t }
        if landed < 0 and s.land.landed { landed = t }
        if not s.armed() {
            disarmed = t
            break
        }
    }
    assert_true(xy_lost > 4500000 and xy_lost < 5500000, f"position lost after {xy_lost / 1e6} s")
    assert_true(descend > 4600000 and descend < 5600000, f"Descend after {descend / 1e6} s")
    assert_false(z_lost, "height lost: baro must take over")
    assert_true(landed > 11800000 and landed < 15800000, f"landed after {landed / 1e6} s")
    assert_true(disarmed > landed + 1500000 and disarmed < landed + 2500000, "disarm by landing")
    assert_eq(s.commander.status.latest_disarming_reason, 6)
    for _k in 0..500 { sitl.step() }
    let _q = s.take_acks()
    let _m = s.take_messages()
    s.command(_cmd(420, [4.0, 0.0, 1.0]))
    assert_true(_acked(s, 420, 0), "clear not accepted")
    assert_true(_said(s, "Cleared: gps, instances 1"))
    let cleared = s.now
    while not s.ekf2.lpos.xy_valid and s.now < cleared + 30000000 { sitl.step() }
    assert_true(s.ekf2.lpos.xy_valid, "position not regained")
    assert_true(s.ekf2.gpos.lat_lon_valid)
}

fn test_no_manager_without_sys_failure_en() -> void {
    let params = ParamStore()
    let _a = params.set("SYS_FAILURE_EN", 0.0)
    let s = FlightStack(params)
    assert_true(s.failure_manager is null)
    s.command(_cmd(420, [4.0, 1.0, 1.0]))
    assert_eq(s.take_acks().len(), 0)
    assert_eq(s.failure_topic.generation, 0)
}

#: The driver-side failures on the ground: baro and GPS Off stop their samples, mag Stuck keeps publishing one
#: sample (vehicle_magnetometer still moves with its in-run calibration), gyro
#: Wrong adds SYS_FAIL_G_BIAS to the integrated rates.
fn test_sensor_failures_on_the_ground() -> void {
    let sitl = Sitl(make_sim("mission", 2), ParamStore(), 0, 9, -1, 0, "")
    sitl.links = []
    let s = sitl.stack
    let n = s.sensors
    while s.now < 6000000 { sitl.step() }
    var gyro0: list[float] = [0.0, 0.0, 0.0]
    var k = 0
    while s.now < 7000000 {
        sitl.step()
        for i in 0..3 { gyro0[i] += n.sensor_gyro[i] }
        k += 1
    }
    s.command(_cmd(420, [3.0, 1.0, 1.0]))
    s.command(_cmd(420, [4.0, 1.0, 0.0]))
    s.command(_cmd(420, [2.0, 2.0, 1.0]))
    s.command(_cmd(420, [0.0, 4.0, 1.0]))
    sitl.step()
    let baro_ts = n.baro_ts
    let gps_ts = n.gps_ts
    let mag = n.mag.copy()
    let mag_ts = n.mag_timestamp
    var gyro1: list[float] = [0.0, 0.0, 0.0]
    var j = 0
    while s.now < 8000000 {
        sitl.step()
        for i in 0..3 { gyro1[i] += n.sensor_gyro[i] }
        j += 1
    }
    assert_eq(n.baro_ts, baro_ts)
    assert_eq(n.gps_ts, gps_ts)
    assert_true(n.mag_timestamp > mag_ts)
    for i in 0..3 { assert_true(math.fabs(n.mag[i] - mag[i]) < 0.005, f"mag axis {i} moved") }
    for i in 0..3 {
        let shift = gyro1[i] / float(j) - gyro0[i] / float(k)
        assert_true(shift > 0.009 and shift < 0.011, f"gyro axis {i} shifted {shift}")
    }
}

#: The battery simulator's process_battery: Wrong reports SYS_FAIL_BAT_LVL (3, emergency) just below BAT_EMERGEN_THR,
#: Off stops the battery_status updates.
fn test_battery_wrong_and_off_on_the_ground() -> void {
    let sitl = Sitl(make_sim("mission", 2), ParamStore(), 0, 9, -1, 0, "")
    sitl.links = []
    let s = sitl.stack
    while s.now < 3000000 { sitl.step() }
    assert_eq(s.commander.battery.warning, 0)
    s.command(_cmd(420, [100.0, 4.0, 1.0]))
    assert_true(_acked(s, 420, 0))
    while s.now < 3500000 { sitl.step() }
    assert_eq(s.commander.battery.warning, 3)
    assert_true(s.commander.battery.remaining < s.params.get("BAT_EMERGEN_THR"))
    s.command(_cmd(420, [100.0, 1.0, 1.0]))
    while s.now < 4000000 { sitl.step() }
    let frozen = s.commander.battery.timestamp
    while s.now < 4500000 { sitl.step() }
    assert_eq(s.commander.battery.timestamp, frozen)
    s.command(_cmd(420, [100.0, 0.0, 0.0]))
    while s.now < 5000000 { sitl.step() }
    assert_true(s.commander.battery.timestamp > frozen)
    assert_eq(s.commander.battery.warning, 0)
}
