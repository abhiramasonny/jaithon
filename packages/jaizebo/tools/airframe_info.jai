#: Print the parameter block jaiZebo builds for a PX4 gz aircraft: `jaithon run tools/airframe_info.jai -- rc_cessna 4003`.
import std.os as os
import jaizebo.airframe as af

fn main() {
    let args = os.argv()
    let n = args.len()
    let a = af.Airframe(args[n - 2], args[n - 1].to_int() ?? 0)
    let p = a.params
    print(f"mass {p[af.P_MASS]} com {a.com} inertia {p[af.P_INERTIA:af.P_INERTIA + 6]}")
    print(f"spawn z {a.spawn_z} imu gyro {a.imu_gyro} accel {a.imu_accel} baro {a.baro_sigma}")
    for k in 0..int(p[af.P_NROT]) {
        let o = af.P_ROTORS + af.ROTOR_STRIDE * k
        print(f"rotor {k}: {p[o:o + 17]}")
    }
    for k in 0..int(p[af.P_NSRV]) {
        let o = af.P_SERVOS + af.SERVO_STRIDE * k
        print(f"servo {k} {a.servo_names[k]}: {p[o:o + 15]}")
    }
    for k in 0..int(p[af.P_NSURF]) {
        let o = af.P_SURFACES + af.SURFACE_STRIDE * k
        print(f"surface {k}: {p[o:o + 23]}")
    }
    for k in 0..int(p[af.P_NWHEEL]) {
        let o = af.P_WHEELS + af.WHEEL_STRIDE * k
        print(f"wheel {k}: {p[o:o + 12]}")
    }
    print(f"points {p[af.P_NPTS]}, motors {a.rotor_of_motor}, servo topics {a.servo_of_topic}")
    print(f"ec {a.ec_min[0:2]} {a.ec_max[0:2]} sv {a.sv_min[0:2]} {a.sv_max[0:2]}")
}
