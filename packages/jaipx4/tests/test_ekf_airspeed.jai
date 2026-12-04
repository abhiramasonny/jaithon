#: JaiPX4's EKF2 airspeed and synthetic sideslip fusion: a fixed-wing tape against PX4's own C++ bit for bit, PX4's
#: `testResetWindUsingAirspeed` on a small sensor simulator, and the EKF2 module's airspeed input path.
import std.math as math
from std.test import assert_eq, assert_gt, assert_true, assert_false
from std.io import read_lines
from std.linalg import round32
from jaipx4.ekf_equiv import compare_tape, load_tape
from jaipx4.estimator import Estimator
from jaipx4.ekf2 import Ekf2
from jaipx4.paramstore import ParamStore
import jaipx4.ekf as ekf

let _DIR = "packages/jaipx4/tests/fixtures"
let _WIND = 8
let _FUSE_BETA = 15
let _FUSE_ASPD = 19

#: Checked against ekfref (PX4's EKF2 compiled with correctly rounded float libm): wind start from airspeed, airspeed
#: and sideslip fusion, a gate rejection and dead reckoning on air data after GNSS loss, every compared output exact.
fn test_fixed_wing_tape_matches_px4_bit_for_bit() -> void {
    let r = compare_tape(f"{_DIR}/ekf_fw_short.tape", f"{_DIR}/ekf_fw_short.out", 0)
    assert_gt(r.updates, 1600)
    for g in r.groups {
        assert_gt(g.count, 0, g.name)
        assert_eq(g.exact, g.count, f"{g.name}: {g.first}")
    }
    assert_eq(__prim__.tier_stats()[1], 0)
}

#: The compiled tape runner (`ekf_run_tape`) on the same tape ends in PX4's final state, integer parameters included.
fn test_fixed_wing_tape_through_the_compiled_runner() -> void {
    let e = Estimator()
    let (count, imu) = load_tape(e, f"{_DIR}/ekf_fw_short.tape")
    assert_eq(imu, 1701)
    ekf.ekf_run_tape(e.f, e.d, e.n, e.b, count)
    let lines = read_lines(f"{_DIR}/ekf_fw_short.out")
    var last = ""
    for line in lines {
        if line.starts_with("o ") { last = line }
    }
    let w = last.split(" ")
    for i in 0..25 {
        assert_eq(round32(e.f[ekf.F_ST + i]), round32(float(w[4 + i])), f"state[{i}]")
    }
}

class Sim {
    pub var e: Estimator
    var t: int
    var last: list[int]
    var mag: list[float]
    pub var gps_on: bool
    pub var gps_vel: list[float]
    pub var aspd_on: bool
    pub var tas: float

    pub fn init(self, yaw: float) {
        self.e = Estimator()
        self.t = 0
        self.last = [0, 0, 0, 0, 0]
        self.mag = [0.218 * math.cos(yaw), -0.218 * math.sin(yaw), 0.43]
        self.gps_on = false
        self.gps_vel = [0.0, 0.0, 0.0]
        self.aspd_on = false
        self.tas = 0.0
    }

    fn _due(self, k: int, period: int) -> bool {
        if self.t - self.last[k] < period { return false }
        self.last[k] = self.t
        return true
    }

    #: PX4's SensorSimulator::runSeconds at rest: 1 ms steps, IMU 200 Hz, mag and baro 80 Hz, GNSS 5 Hz (110 ms
    #: late), airspeed 100 Hz, a filter update after every IMU sample.
    pub fn run(self, seconds: float) -> void {
        let end = self.t + int(seconds * 1.0e6)
        let g = 9.80665
        while self.t < end {
            let prev = self.last[0]
            let imu = self._due(0, 5000)
            if imu {
                let dt = float(self.t - prev) * 1.0e-6
                self.e.set_imu(
                    self.t,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, -g * dt],
                    dt,
                    dt,
                    [false, false, false]
                )
            }
            if self._due(1, 12500) { self.e.set_mag(self.t, self.mag, false) }
            if self._due(2, 12500) { self.e.set_baro(self.t, 122.2, false) }
            if self.gps_on and self._due(3, 200000) {
                let v = self.gps_vel
                let fl = [422.056, v[0], v[1], v[2], 0.5, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
                self.e.set_gps(
                    self.t - 110000,
                    47.3566094,
                    8.5190237,
                    fl,
                    [3, 16, 1],
                    [false, false, true, true]
                )
            }
            if self.aspd_on and self._due(4, 10000) { self.e.set_airspeed(self.t, self.tas, 1.0) }
            if imu { self.e.update() }
            self.t += 1000
        }
    }

    pub fn cs(self, i: int) -> bool { return self.e.b[ekf.B_CS + i] }
}

#: PX4's test_EKF_airspeed.cpp `testResetWindUsingAirspeed` with its tolerances (common.h defaults for the airspeed
#: threshold, 2 m/s, and beta fusion enabled): the wind starts from the first airspeed sample.
fn test_reset_wind_using_airspeed() -> void {
    let yaw = math.PI / 4.0
    let s = Sim(yaw)
    s.e.set_param("EKF2_ARSP_THR", 2.0)
    ekf.ekf_params_changed(s.e.f)
    s.run(0.1)
    s.e.set_in_air(false)
    s.e.set_at_rest(true)
    s.run(7.0)
    s.gps_vel = [-3.6, 8.0, 0.0]
    s.gps_on = true
    s.run(11.0)
    s.e.set_in_air(true)
    s.e.set_at_rest(false)
    s.e.set_fixed_wing(true)
    s.e.set_param("EKF2_FUSE_BETA", 1.0)
    s.run(0.1)
    assert_true(s.cs(_FUSE_BETA), "intending beta fusion")
    s.aspd_on = true
    s.tas = 15.0
    s.run(0.1)
    assert_true(s.cs(_WIND), "wind estimated")
    assert_true(s.cs(_FUSE_ASPD), "intending airspeed fusion")
    let wn = -3.6 - 15.0 * math.cos(yaw)
    let we = 8.0 - 15.0 * math.sin(yaw)
    assert_true(math.fabs(s.e.f[ekf.S_WIND] - wn) < 1.0, f"wind north {s.e.f[ekf.S_WIND]} vs {wn}")
    assert_true(
        math.fabs(s.e.f[ekf.S_WIND + 1] - we) < 1.0,
        f"wind east {s.e.f[ekf.S_WIND + 1]} vs {we}"
    )
}

class Recorder extends Estimator {
    pub var got: list[list[float]]

    pub fn init(self) {
        super.init()
        self.got = []
    }

    pub fn set_airspeed(self, t: int, tas: float, eas2tas: float) -> void {
        self.got.push([float(t), tas, eas2tas])
        super.set_airspeed(t, tas, eas2tas)
    }
}

#: Checked against a reading of EKF2.cpp `UpdateAirspeedSample`: `airspeed_validated` with a sensor source passes the
#: CAS to TAS ratio, a synthetic source marks the samples synthetic, ground-minus-wind is dropped, and the raw `airspeed`
#: topic is used only once no validated sample came for 3 s.
fn test_ekf2_airspeed_input_path() -> void {
    let k = Ekf2(ParamStore())
    let rec = Recorder()
    k.est = rec
    k.airspeed_validated(1000000, 20.0, 16.0, 1)
    k.update_airspeed(1000000)
    assert_eq(rec.got.len(), 1)
    assert_eq(rec.got[0][1], 20.0)
    assert_eq(rec.got[0][2], 1.25)
    assert_false(rec.b[ekf.B_SYNTH_ASPD])
    k.airspeed_validated(1100000, 18.0, 0.0, 4)
    k.update_airspeed(1100000)
    assert_eq(rec.got[1][2], 1.0)
    assert_true(rec.b[ekf.B_SYNTH_ASPD])
    k.airspeed_validated(1200000, 18.0, 15.0, 0)
    k.update_airspeed(1200000)
    assert_eq(rec.got.len(), 2)
    k.airspeed(1300000, 12.0, 10.0)
    k.update_airspeed(3000000)
    assert_eq(rec.got.len(), 2)
    k.update_airspeed(4300000)
    assert_eq(rec.got.len(), 3)
    assert_eq(rec.got[2][0], 1300000.0)
    assert_eq(rec.got[2][2], 1.2000000476837158)
}
