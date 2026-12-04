#: Replays the event files of `harness/landhte/ldref` through the land detector, the hover thrust estimator and its
#: EKF, coupled as PX4's uORB couples them, and scores every output line against PX4's.
from std.io import read_lines
from std.linalg import round32
from std.math import copysign, fabs, is_nan
from .land_detector import MulticopterLandDetector
from .hover_thrust import MulticopterHoverThrustEstimator, HT_SIZE, HT_HOVER, HT_STATE_VAR, HT_INNOV, HT_INNOV_VAR, HT_RATIO, HT_ACC_VAR
import .hover_thrust as hte

#: Agreement with PX4 for one output: values compared, exact matches, worst error and where.
pub class Score {
    pub var count: int
    pub var exact: int
    pub var max_err: float
    pub var first: str

    pub fn init(self) {
        self.count = 0
        self.exact = 0
        self.max_err = 0.0
        self.first = ""
    }

    #: Score a value; exact means the same float32 bits (NaN matches NaN, zeros agree in sign). The error is
    #: relative above magnitude 1 and absolute below.
    pub fn value(self, got: float, want: float, where: str) -> void {
        self.count += 1
        let g = round32(got)
        let w = round32(want)
        if g == w and copysign(1.0, g) == copysign(1.0, w) or is_nan(g) and is_nan(w) {
            self.exact += 1
            return
        }
        var err = 1.0e30
        if not is_nan(g) and not is_nan(w) {
            err = fabs(g - w) / max(1.0, fabs(w))
        }
        if err > self.max_err { self.max_err = err }
        if self.first == "" { self.first = f"{where}: got {g}, PX4 {w}" }
    }

    #: Score an exact field (flag, timestamp).
    pub fn same(self, got: str, want: str, where: str) -> void {
        self.count += 1
        if got == want {
            self.exact += 1
        } else {
            self.max_err = 1.0e30
            if self.first == "" { self.first = f"{where}: got {got}, PX4 {want}" }
        }
    }
}

#: Scores of one replay: land detector, hover thrust estimator module, EKF.
pub class Replay {
    pub var land: Score
    pub var hover: Score
    pub var ekf: Score
    pub var lines: int

    pub fn init(self) {
        self.land = Score()
        self.hover = Score()
        self.ekf = Score()
        self.lines = 0
    }
}

fn _b(w: str) -> bool { return w == "1" }

fn _bit(v: bool) -> str { return if v { "1" } else { "0" } }

fn _land_fields(ld: MulticopterLandDetector) -> str {
    let flags = [
        ld.freefall,
        ld.ground_contact,
        ld.maybe_landed,
        ld.landed,
        ld.in_ground_effect,
        ld.in_descend,
        ld.has_low_throttle,
        ld.vertical_movement,
        ld.horizontal_movement,
        ld.rotational_movement,
        ld.close_to_ground_or_skipped_check,
        ld.at_rest,
    ]
    var s = f"L 1 {ld.timestamp}"
    for v in flags { s = s + " " + _bit(v) }
    return s
}

fn _vec(w: list[str], at: int, n: int) -> list[float] {
    var v: list[float] = []
    for i in 0..n { v.push(float(w[at + i])) }
    return v
}

#: Replay one event file written by `ldref gen` or `ldref run`.
pub fn replay_file(path: str) -> Replay {
    let r = Replay()
    let lines = read_lines(path)
    var params: dict[str, float] = {}
    for line in lines {
        if line.starts_with("P ") {
            let w = line.split(" ")
            params[w[1]] = float(w[2])
        }
    }
    let d = MulticopterLandDetector(params)
    let e = MulticopterHoverThrustEstimator(params)
    var h = [0.0] * HT_SIZE
    hte.hte_init(h)
    var now = 0
    for line in lines {
        if line == "" { continue }
        r.lines += 1
        let w = line.split(" ")
        let tag = w[0]
        if tag == "P" { continue }
        if tag == "E" {
            let op = w[1]
            if op == "p" {
                hte.hte_predict(h, float(w[2]))
            } elif op == "f" {
                hte.hte_fuse_acc_z(h, float(w[2]), float(w[3]))
            } elif op == "h" {
                hte.hte_set_hover_thrust(h, float(w[2]))
            } elif op == "n" {
                hte.hte_set_process_noise(h, float(w[2]))
            } elif op == "s" {
                hte.hte_set_measurement_noise_scale(h, float(w[2]))
            } elif op == "e" {
                hte.hte_set_hover_thrust_std_dev(h, float(w[2]))
            } elif op == "g" {
                hte.hte_set_gate(h, float(w[2]))
            } elif op == "mn" {
                hte.hte_set_min(h, float(w[2]))
            } elif op == "mx" {
                hte.hte_set_max(h, float(w[2]))
            } elif op == "r" {
                hte.hte_reset_accel_noise(h)
            }
            continue
        }
        if tag == "S" {
            let slots = [HT_HOVER, HT_STATE_VAR, HT_INNOV, HT_INNOV_VAR, HT_RATIO, HT_ACC_VAR]
            for i in 0..6 { r.ekf.value(h[slots[i]], float(w[1 + i]), line) }
            continue
        }
        if tag == "t" {
            now = int(w[1])
        } elif tag == "lp" {
            d.vehicle_local_position(
                int(w[1]),
                timestamp_sample: int(w[2]),
                vx: float(w[3]),
                vy: float(w[4]),
                vz: float(w[5]),
                z_deriv: float(w[6]),
                evh: float(w[8]),
                dist_bottom: float(w[9]),
                dist_bottom_sensor_bitfield: int(w[10]),
                z_valid: _b(w[12]),
                v_xy_valid: _b(w[13]),
                v_z_valid: _b(w[14]),
                dist_bottom_valid: _b(w[15]),
                dead_reckoning: _b(w[16])
            )
            e.vehicle_local_position(
                int(w[1]),
                vx: float(w[3]),
                vy: float(w[4]),
                vz: float(w[5]),
                az: float(w[7]),
                dist_bottom: float(w[9])
            )
        } elif tag == "av" {
            d.vehicle_angular_velocity(int(w[1]), _vec(w, 2, 3))
        } elif tag == "ac" {
            d.vehicle_acceleration(int(w[1]), _vec(w, 2, 3))
        } elif tag == "ts" {
            let xyz = _vec(w, 2, 3)
            d.vehicle_thrust_setpoint(xyz)
            e.vehicle_thrust_setpoint(int(w[1]), xyz)
        } elif tag == "aa" {
            d.actuator_armed(_b(w[1]))
        } elif tag == "vs" {
            e.vehicle_status(int(w[1]))
        } elif tag == "cm" {
            d.vehicle_control_mode(_b(w[1]))
        } elif tag == "tr" {
            d.trajectory_setpoint([float("nan"), float("nan"), float(w[1])])
        } elif tag == "to" {
            d.takeoff_status(int(w[1]))
        } elif tag == "is" {
            d.vehicle_imu_status(int(w[1]), float(w[2]), float(w[3]))
        } elif tag == "at" {
            e.vehicle_attitude(int(w[1]), _vec(w, 2, 4))
        } elif tag == "ca" {
            e.control_allocator_status(_vec(w, 1, 3))
        } elif tag == "hx" {
            d.hover_thrust_estimate(int(w[1]), float(w[2]), _b(w[3]))
        } elif tag == "lx" {
            e.vehicle_land_detected(_b(w[1]))
        } elif tag == "rl" {
            if d.update(now) { e.vehicle_land_detected(d.landed) }
        } elif tag == "rh" {
            if e.update(now) { d.hover_thrust_estimate(e.timestamp, e.hover_thrust, e.valid) }
        } elif tag == "L" {
            let got = if d.published { _land_fields(d) } else { "L 0" }
            r.land.same(got, line, f"t={now}")
        } elif tag == "H" {
            if not e.published or w[1] != "1" {
                r.hover.same(_bit(e.published), w[1], f"t={now} published")
                continue
            }
            r.hover.same(
                f"{e.timestamp} {e.timestamp_sample} {_bit(e.valid)}",
                f"{w[2]} {w[3]} {w[10]}",
                f"t={now}"
            )
            let got = [
                e.hover_thrust,
                e.hover_thrust_var,
                e.accel_innov,
                e.accel_innov_var,
                e.accel_innov_test_ratio,
                e.accel_noise_var,
            ]
            for i in 0..6 { r.hover.value(got[i], float(w[4 + i]), f"t={now} field {i}") }
        }
    }
    return r
}
