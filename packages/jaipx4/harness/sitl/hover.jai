#: Vertical slice: the JaiPX4 sensor path, EKF2 and controllers fly the jaiZebo x500 to a fixed position setpoint.
import std.math as math
from std.time import monotonic_ns
from jaizebo.sim import Sim
from jaizebo.mavlink import Parser
import jaizebo.mavlink as mav
from jaipx4.paramstore import ParamStore
from jaipx4.stack import FlightStack
from jaipx4.topics import TrajectorySetpoint

fn main() {
    let sim = Sim(1)
    for _k in 0..500 { sim.step() }
    let parser = Parser()
    let stack = FlightStack(ParamStore())
    let m = stack.mode
    m.flag_multicopter_position_control_enabled = true
    m.flag_control_position_enabled = true
    m.flag_control_velocity_enabled = true
    m.flag_control_altitude_enabled = true
    m.flag_control_climb_rate_enabled = true
    m.flag_control_attitude_enabled = true
    m.flag_control_rates_enabled = true
    m.flag_control_auto_enabled = true
    stack.constraints.want_takeoff = true
    let t0 = monotonic_ns()
    let arm_at = sim.time_us + 15000000
    var next_print = 0
    for step in 0..(250 * 40) {
        stack.sensors.clear()
        for f in sim.messages(false) {
            for msg in parser.feed(f) {
                let v = msg.values
                if msg.msgid == mav.HIL_SENSOR {
                    stack.sensors.hil_sensor(
                        v["time_usec"],
                        [v["xacc"], v["yacc"], v["zacc"]],
                        [v["xgyro"], v["ygyro"], v["zgyro"]],
                        [v["xmag"], v["ymag"], v["zmag"]],
                        v["abs_pressure"],
                        v["temperature"],
                        v["fields_updated"]
                    )
                } elif msg.msgid == mav.HIL_GPS {
                    stack.sensors.hil_gps(
                        sim.time_us,
                        v["lat"],
                        v["lon"],
                        v["alt"],
                        v["eph"],
                        v["epv"],
                        v["vn"],
                        v["ve"],
                        v["vd"],
                        v["fix_type"],
                        v["satellites_visible"]
                    )
                }
            }
        }
        let t = sim.time_us
        if t >= arm_at and not stack.armed {
            stack.armed = true
            m.flag_armed = true
            m.timestamp = t
            let sp = TrajectorySetpoint()
            sp.timestamp = t
            sp.position = [stack.ekf2.lpos.x, stack.ekf2.lpos.y, stack.ekf2.lpos.z - 5.0]
            sp.yaw = stack.ekf2.lpos.heading
            stack.publish_trajectory(sp)
            print(f"armed at {t / 1e6:.2f}")
        }
        if stack.armed {
            stack.land.landed = t < arm_at + 1500000
            stack.land.maybe_landed = stack.land.landed
            stack.land.ground_contact = stack.land.landed
            stack.land.at_rest = false
            stack.land.in_ground_effect = t < arm_at + 4000000
        }
        stack.rate_loop()
        sim.set_controls(stack.motors, stack.armed)
        stack.estimate_and_control()
        sim.step()
        if t >= next_print {
            next_print = t + 1000000
            let l = stack.ekf2.lpos
            let s = sim.state
            print(
                f"t={t / 1e6:6.2f} ekf z={l.z:7.3f} vz={l.vz:6.3f} xy=({l.x:6.3f},{l.y:6.3f}) valid={l.xy_valid}/{l.z_valid} truth z={s[2]:6.3f} motors={stack.motors[0]:.3f} to={stack.pos.takeoff.state} upd={stack.ekf2.updates}"
            )
        }
    }
    print(f"wall {(monotonic_ns() - t0) / 1e9:.2f} s")
}
