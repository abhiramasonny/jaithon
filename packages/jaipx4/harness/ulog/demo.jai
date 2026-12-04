#: A synthetic 20 s JaiPX4 log of every PX4 topic in the formats table, for harness/ulog/check.py.
#: Run: ./jaithon run packages/jaipx4/harness/ulog/demo.jai -- OUT.ulg
from std.os import argv as os_argv
from std.math import sin, cos
from jaipx4.ulog import ULogWriter, INFO
from jaipx4.ulog_formats import TOPICS

fn main() -> void {
    var path = "/tmp/jaipx4-demo.ulg"
    for a in os_argv() {
        if a.ends_with(".ulg") { path = a }
    }
    let w = ULogWriter(path, 0)
    w.info("sys_name", "JaiPX4")
    w.info("ver_hw", "PX4_SITL")
    w.info("ver_sw", "jaipx4")
    w.info("ver_sw_release", 0x01100000, "uint32_t")
    w.info("sys_os_name", "Darwin")
    w.info("sys_toolchain", "Jaithon")
    w.info("time_ref_utc", 0)
    w.param("MPC_THR_HOVER", 0.6, false)
    w.param("CA_ROTOR_COUNT", 4, true)
    w.param_default("MPC_THR_HOVER", 0.5, false)
    let ids: dict[str, int] = {}
    for t in TOPICS { ids[t] = w.subscribe(t) }
    w.log(INFO, "[commander] Takeoff detected", 1000000)
    let fast = [
        "vehicle_attitude",
        "vehicle_angular_velocity",
        "actuator_motors",
        "sensor_combined",
    ]
    for k in 0..5000 {
        let t = 1000 + k * 4000
        let s = t / 1000000.0
        let z = -5.0 * sin(s / 10.0)
        let half = 0.1 * s / 2.0
        let q: list[any] = [cos(half), 0.0, 0.0, sin(half)]
        w.write_fields(ids["vehicle_attitude"], {"timestamp": t, "timestamp_sample": t, "q": q})
        w.write_fields(
            ids["vehicle_angular_velocity"],
            {"timestamp": t, "timestamp_sample": t, "xyz": [0.0, 0.0, 0.05]}
        )
        let m = 0.6 + 0.01 * sin(s)
        w.write_fields(
            ids["actuator_motors"],
            {
                "timestamp": t,
                "timestamp_sample": t,
                "control": [m, m, m, m, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        w.write_fields(
            ids["sensor_combined"],
            {"timestamp": t, "gyro_rad": [0.0, 0.0, 0.05], "accelerometer_m_s2": [0.0, 0.0, -9.81]}
        )
        if k % 5 == 0 {
            for name in ["vehicle_local_position", "vehicle_local_position_groundtruth"] {
                w.write_fields(
                    ids[name],
                    {
                        "timestamp": t,
                        "x": 0.1 * s,
                        "y": 0.0,
                        "z": z,
                        "xy_valid": true,
                        "z_valid": true,
                    }
                )
            }
            w.write_fields(
                ids["vehicle_land_detected"],
                {"timestamp": t, "landed": s < 1.0 or s > 19.0}
            )
            w.write_fields(
                ids["hover_thrust_estimate"],
                {"timestamp": t, "timestamp_sample": t, "hover_thrust": 0.6, "valid": true}
            )
            let nav = if s < 1.0 { 4 } elif s < 4.0 { 17 } else { 4 }
            let arming = if s < 19.5 { 2 } else { 1 }
            w.write_fields(
                ids["vehicle_status"],
                {"timestamp": t, "nav_state": nav, "arming_state": arming}
            )
            for name in TOPICS {
                if not fast.contains(name) and
                    not ["vehicle_local_position", "vehicle_local_position_groundtruth", "vehicle_land_detected", "hover_thrust_estimate", "vehicle_status", "vehicle_command"].contains(name) {
                    w.write_fields(ids[name], {"timestamp": t})
                }
            }
        }
        if k == 250 or k == 1250 {
            let cmd = if k == 250 { 22 } else { 176 }
            w.write_fields(
                ids["vehicle_command"],
                {"timestamp": t, "command": cmd, "param7": 5.0, "target_system": 1}
            )
        }
    }
    w.close()
    print(f"{path}: {w.written} bytes")
}
