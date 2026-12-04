#: PX4's `lib/battery` Battery and the SITL `battery_simulator` (100 Hz, a linear drain while armed down to
#: SIM_BAT_MIN_PCT), in float32 as PX4 computes them.
import std.math as math
from std.linalg import round32
import .ieee as ie
from .paramstore import ParamStore

const FLT_EPSILON: float = 1.1920928955078125e-07
const LITHIUM_BATTERY_RECOGNITION_VOLTAGE: float = 2.0999999046325684
const LAMBDA: float = 0.949999988079071
const R_DEFAULT: float = 0.004999999888241291
const OCV_DEFAULT: float = 4.199999809265137
const R_COVARIANCE: float = 0.10000000149011612
const OCV_COVARIANCE: float = 1.5
const BAT_TEMP_MAX: float = 100.0
const SOURCE_POWER_MODULE: int = 0
const FAULT_SPIKES: int = 1
const FAULT_OVER_TEMPERATURE: int = 6

#: The simulator's sample interval (BATTERY_SIMLATOR_SAMPLE_INTERVAL_US).
pub const SAMPLE_INTERVAL_US: int = 10000

fn _f(x: float) -> float { return round32(x) }

#: math::interpolate in float32.
fn _interpolate(value: float, x_low: float, x_high: float, y_low: float, y_high: float) -> float {
    if ie.le(value, x_low) { return y_low }
    if ie.gt(value, x_high) { return y_high }
    let a = _f(_f(y_high - y_low) / _f(x_high - x_low))
    let b = _f(y_low - _f(a * x_low))
    return _f(_f(a * value) + b)
}

#: AlphaFilter<float>.
pub class Alpha {
    pub var alpha: float
    pub var tau: float
    pub var state: float

    pub fn init(self) {
        self.alpha = 0.0
        self.tau = 0.0
        self.state = 0.0
    }

    pub fn set_parameters(self, dt: float, tau: float) -> void {
        let den = _f(tau + dt)
        if den > FLT_EPSILON { self.alpha = _f(dt / den) }
        self.tau = tau
    }

    pub fn update(self, sample: float) -> float {
        self.state = _f(self.state + _f(self.alpha * _f(sample - self.state)))
        return self.state
    }

    pub fn update_dt(self, sample: float, dt: float) -> float {
        self.set_parameters(dt, self.tau)
        return self.update(sample)
    }

    pub fn reset(self, sample: float) -> void { self.state = sample }
}

#: battery_status as Battery::getBatteryStatus fills it (the fields JaiPX4 publishes and checks).
pub class BatteryStatus {
    pub var timestamp: int
    pub var voltage_v: float
    pub var current_a: float
    pub var current_average_a: float
    pub var discharged_mah: float
    pub var remaining: float
    pub var scale: float
    pub var time_remaining_s: float
    pub var temperature: float
    pub var cell_count: int
    pub var connected: bool
    pub var source: int
    pub var capacity: int
    pub var id: int
    pub var warning: int
    pub var faults: int
    pub var internal_resistance_estimate: float
    pub var ocv_estimate: float
    pub var ocv_estimate_filtered: float
    pub var volt_based_soc_estimate: float

    pub fn init(self) {
        self.timestamp = 0
        self.voltage_v = 0.0
        self.current_a = -1.0
        self.current_average_a = 0.0
        self.discharged_mah = 0.0
        self.remaining = -1.0
        self.scale = 1.0
        self.time_remaining_s = math.NAN
        self.temperature = math.NAN
        self.cell_count = 0
        self.connected = false
        self.source = 0
        self.capacity = 0
        self.id = 1
        self.warning = 0
        self.faults = 0
        self.internal_resistance_estimate = 0.0
        self.ocv_estimate = 0.0
        self.ocv_estimate_filtered = 0.0
        self.volt_based_soc_estimate = -1.0
    }
}

#: lib/battery's Battery for instance `index` (BATn_* parameters), fed voltage and current samples.
pub class Battery {
    pub var index: int
    pub var source: int
    pub var p: ParamStore
    pub var connected: bool
    pub var armed: bool
    pub var voltage_v: float
    pub var voltage_valid: bool
    pub var current_a: float
    pub var temperature_c: float
    pub var discharged_mah: float
    pub var discharged_mah_loop: float
    pub var soc_volt_based: float
    pub var state_of_charge: float
    pub var scale: float
    pub var warning: int
    pub var initialized: bool
    var ocv_filter: Alpha
    var cell_filter: Alpha
    var current_filter: Alpha
    var dt: float
    var dt_discharge: float
    var capacity_mah: float
    var last_timestamp: int
    var last_unconnected: int
    var rls: list[float]
    var cov: list[float]
    var ir_initialized: bool
    var cov_norm: float
    var ir_estimate: float
    var voltage_prediction: float
    var prediction_error: float
    pub var n_cells: int
    pub var v_empty: float
    pub var v_charged: float
    var r_internal: float
    var src_param: int
    var low_thr: float
    var crit_thr: float
    var emergen_thr: float
    var avrg_current: float
    var i_overwrite: float
    var first_update: bool
    pub var pversion: int

    pub fn init(self, index: int, p: ParamStore, sample_interval_us: int, source: int) {
        self.index = if index < 1 or index > 9 { 1 } else { index }
        self.source = source
        self.p = p
        self.connected = false
        self.armed = false
        self.voltage_v = 0.0
        self.voltage_valid = true
        self.current_a = -1.0
        self.temperature_c = math.NAN
        self.discharged_mah = 0.0
        self.discharged_mah_loop = 0.0
        self.soc_volt_based = -1.0
        self.state_of_charge = -1.0
        self.scale = 1.0
        self.warning = 0
        self.initialized = false
        let dt = _f(_f(float(sample_interval_us)) * _f(1e-6))
        self.current_filter = Alpha()
        self.current_filter.set_parameters(dt, 50.0)
        self.ocv_filter = Alpha()
        self.ocv_filter.set_parameters(dt, 1.0)
        self.cell_filter = Alpha()
        self.cell_filter.set_parameters(dt, 1.0)
        self.dt = 0.0
        self.dt_discharge = 0.0
        self.capacity_mah = 0.0
        self.last_timestamp = 0
        self.last_unconnected = 0
        self.rls = [0.0, 0.0]
        self.cov = [0.0, 0.0, 0.0, 0.0]
        self.ir_initialized = false
        self.cov_norm = 0.0
        self.ir_estimate = R_DEFAULT
        self.voltage_prediction = 0.0
        self.prediction_error = 0.0
        self.n_cells = 0
        self.first_update = true
        self.pversion = -1
        self.update_params()
    }

    fn _norm(self) -> float {
        let c = self.cov
        return _f(math.sqrt(_f(_f(_f(c[0] * c[0]) + _f(2.0 * _f(c[2] * c[2]))) + _f(c[3] * c[3]))))
    }

    #: Battery::updateParams.
    pub fn update_params(self) -> void {
        let n_old = if self.first_update { 0 } else { self.n_cells }
        let i = self.index
        let p = self.p
        self.v_empty = p.get(f"BAT{i}_V_EMPTY")
        self.v_charged = p.get(f"BAT{i}_V_CHARGED")
        self.n_cells = p.get_int(f"BAT{i}_N_CELLS")
        self.r_internal = p.get(f"BAT{i}_R_INTERNAL")
        self.src_param = p.get_int(f"BAT{i}_SOURCE")
        self.low_thr = p.get("BAT_LOW_THR")
        self.crit_thr = p.get("BAT_CRIT_THR")
        self.emergen_thr = p.get("BAT_EMERGEN_THR")
        self.avrg_current = p.get("BAT_AVRG_CURRENT")
        self.i_overwrite = p.get(f"BAT{i}_I_OVERWRITE")
        let cap = p.get(f"BAT{i}_CAPACITY")
        self.capacity_mah = if ie.gt(cap, 0.0) { cap } else { 0.0 }
        if n_old != self.n_cells { self.ir_initialized = false }
        if not self.ir_initialized and self.n_cells > 0 {
            let n = float(self.n_cells)
            self.rls = [_f(OCV_DEFAULT * n), _f(R_DEFAULT * n)]
            self.cov = [_f(OCV_COVARIANCE * n), 0.0, 0.0, _f(R_COVARIANCE * n)]
            self.cov_norm = self._norm()
            self.ir_initialized = true
        }
        self.first_update = false
        self.pversion = p.version
    }

    pub fn update_voltage(self, v: float) -> void {
        self.voltage_valid = ie.finite(v)
        if self.voltage_valid { self.voltage_v = v }
    }

    pub fn update_current(self, a: float) -> void {
        if not self.armed and self.i_overwrite > FLT_EPSILON {
            self.current_a = self.i_overwrite
        } else {
            self.current_a = if ie.finite(a) { a } else { -1.0 }
        }
    }

    fn _update_dt(self, t: int) -> void {
        if self.last_timestamp != 0 {
            self.dt_discharge = _f(_f(float(t - self.last_timestamp)) / 1e6)
            self.dt = if self.dt_discharge < 2.0 { self.dt_discharge } else { 2.0 }
        }
        self.last_timestamp = t
    }

    fn _sum_discharged(self, a: float) -> void {
        if self.dt_discharge > FLT_EPSILON and ie.finite(a) and abs(_f(a + 1.0)) > FLT_EPSILON {
            self.discharged_mah_loop = _f(_f(a * 1e3) * _f(self.dt_discharge / 3600.0))
            self.discharged_mah = _f(self.discharged_mah + self.discharged_mah_loop)
        }
    }

    fn _update_ir(self, v: float, a: float) -> void {
        let r = self.rls
        let c = self.cov
        self.voltage_prediction = _f(r[0] + _f(-a * r[1]))
        self.prediction_error = _f(v - self.voltage_prediction)
        let px0 = _f(c[0] + _f(c[1] * -a))
        let px1 = _f(c[2] + _f(c[3] * -a))
        let xpx = _f(px0 + _f(-a * px1))
        let den = _f(LAMBDA + xpx)
        let g0 = _f(px0 / den)
        let g1 = _f(px1 / den)
        let est0 = _f(r[0] + _f(g0 * self.prediction_error))
        let est1 = _f(r[1] + _f(g1 * self.prediction_error))
        let xp0 = _f(c[0] + _f(-a * c[2]))
        let xp1 = _f(c[1] + _f(-a * c[3]))
        let t = [
            _f(_f(c[0] - _f(g0 * xp0)) / LAMBDA),
            _f(_f(c[1] - _f(g0 * xp1)) / LAMBDA),
            _f(_f(c[2] - _f(g1 * xp0)) / LAMBDA),
            _f(_f(c[3] - _f(g1 * xp1)) / LAMBDA),
        ]
        let norm = _f(
            math.sqrt(
                _f(_f(_f(t[0] * t[0]) + _f(2.0 * _f(t[2] * t[2]))) + _f(t[3] * t[3]))
            )
        )
        if norm < self.cov_norm {
            self.rls = [est0, est1]
            self.cov = t
            self.cov_norm = norm
            let ir = _f(est1 / float(self.n_cells))
            self.ir_estimate = if ir > 0.0 { ir } else { 0.0 }
        } else {
            self.rls[0] = _f(v + _f(r[1] * a))
        }
        let _o = self.ocv_filter.update(_f(v + _f(_f(self.ir_estimate * float(self.n_cells)) * a)))
    }

    fn _reset_ir(self, v: float, a: float) -> void {
        let n = float(self.n_cells)
        self.rls = [v, _f(R_DEFAULT * n)]
        self.cov = [_f(OCV_COVARIANCE * n), 0.0, 0.0, _f(R_COVARIANCE * n)]
        self.cov_norm = self._norm()
        self.ir_estimate = R_DEFAULT
        self.ocv_filter.reset(_f(v + _f(_f(self.ir_estimate * n) * a)))
        let r = if self.r_internal >= 0.0 { self.r_internal } else { self.ir_estimate }
        self.cell_filter.reset(_f(_f(v / n) + _f(r * a)))
    }

    fn _soc_volt_based(self, v: float, a: float) -> float {
        if self.n_cells == 0 { return -1.0 }
        var cell = _f(v / float(self.n_cells))
        if a > FLT_EPSILON {
            self._update_ir(v, a)
            let r = if self.r_internal >= 0.0 { self.r_internal } else { self.ir_estimate }
            cell = _f(cell + _f(r * a))
        }
        let _c = self.cell_filter.update(cell)
        return _interpolate(self.cell_filter.state, self.v_empty, self.v_charged, 0.0, 1.0)
    }

    fn _estimate_soc(self) -> void {
        if self.capacity_mah > 0.0 and self.initialized and self.n_cells > 0 {
            let w = _f(3e-2 * _f(1.0 - self.soc_volt_based))
            var soc = _f(_f(_f(1.0 - w) * self.state_of_charge) + _f(w * self.soc_volt_based))
            soc = _f(soc - _f(self.discharged_mah_loop / self.capacity_mah))
            if soc < 0.0 { soc = 0.0 }
            var by_current = _f(1.0 - _f(self.discharged_mah / self.capacity_mah))
            if by_current < 0.0 { by_current = 0.0 }
            self.state_of_charge = if by_current < soc { by_current } else { soc }
        } else {
            self.state_of_charge = self.soc_volt_based
        }
    }

    fn _scale(self) -> void {
        let cell = self.cell_filter.state
        if cell > FLT_EPSILON {
            let s = _f(self.v_charged / cell)
            self.scale = if s < 1.0 {
                1.0
            } elif s > 1.2999999523162842 {
                1.2999999523162842
            } else {
                s
            }
        } else {
            self.scale = 1.0
        }
    }

    fn _warning(self, soc: float) -> int {
        if ie.lt(soc, self.emergen_thr) { return 3 }
        if ie.lt(soc, self.crit_thr) { return 2 }
        if ie.lt(soc, self.low_thr) { return 1 }
        return 0
    }

    fn _faults(self) -> int {
        var f = 0
        if self.n_cells > 0 and
            ie.gt(self.voltage_v, _f(_f(float(self.n_cells) * self.v_charged) * 1.0499999523162842)) {
            f = f | 1 << FAULT_SPIKES
        }
        if ie.finite(self.temperature_c) and self.temperature_c > BAT_TEMP_MAX {
            f = f | 1 << FAULT_OVER_TEMPERATURE
        }
        return f
    }

    fn _remaining_time(self, a: float) -> float {
        let cf = self.current_filter
        if not ie.finite(cf.state) or cf.state < FLT_EPSILON { cf.reset(self.avrg_current) }
        if self.armed and ie.finite(a) and abs(_f(a + 1.0)) > FLT_EPSILON {
            let s = if a > 0.0 { a } else { 0.0 }
            if self.dt > FLT_EPSILON {
                let _u = cf.update_dt(s, self.dt)
            } else {
                let _u = cf.update(s)
            }
        }
        if self.capacity_mah > 0.0 and ie.ge(self.state_of_charge, 0.0) {
            let rem = _f(self.state_of_charge * self.capacity_mah)
            var ma = _f(cf.state * 1e3)
            if ma < FLT_EPSILON { ma = FLT_EPSILON }
            return _f(_f(rem / ma) * 3600.0)
        }
        return math.NAN
    }

    #: Battery::updateBatteryStatus at `t`, with `armed` from the latest vehicle_status (read after the warning).
    pub fn update_status(self, t: int, armed: bool) -> void {
        self._update_dt(t)
        if self.voltage_v < LITHIUM_BATTERY_RECOGNITION_VOLTAGE { self.connected = false }
        if not self.connected or self.last_unconnected == 0 { self.last_unconnected = t }
        self.initialized = self.connected and t > self.last_unconnected + 2000000
        if self.connected and not self.initialized and self.ir_initialized and self.n_cells > 0 {
            self._reset_ir(self.voltage_v, self.current_a)
        }
        self._sum_discharged(self.current_a)
        self.soc_volt_based = self._soc_volt_based(self.voltage_v, self.current_a)
        self._estimate_soc()
        self._scale()
        if self.connected and self.initialized {
            self.warning = self._warning(self.state_of_charge)
        }
        self.armed = armed
    }

    #: Battery::getBatteryStatus at `now`.
    pub fn status(self, now: int) -> BatteryStatus {
        let b = BatteryStatus()
        let n = float(self.n_cells)
        b.timestamp = now
        b.voltage_v = self.voltage_v
        b.current_a = self.current_a
        b.time_remaining_s = self._remaining_time(self.current_a)
        b.current_average_a = self.current_filter.state
        b.discharged_mah = self.discharged_mah
        b.remaining = self.state_of_charge
        b.scale = self.scale
        b.temperature = self.temperature_c
        b.cell_count = self.n_cells
        b.connected = self.connected
        b.source = self.source
        b.capacity = int(self.capacity_mah)
        b.id = self.index
        b.warning = self.warning
        b.faults = self._faults()
        b.internal_resistance_estimate = self.ir_estimate
        b.ocv_estimate = _f(self.voltage_v + _f(_f(self.ir_estimate * n) * self.current_a))
        b.ocv_estimate_filtered = self.ocv_filter.state
        b.volt_based_soc_estimate = if self.n_cells > 0 {
            _interpolate(_f(self.ocv_filter.state / n), self.v_empty, self.v_charged, 0.0, 1.0)
        } else {
            -1.0
        }
        return b
    }

    #: Whether this instance publishes (its source matches BATn_SOURCE).
    pub fn publishes(self) -> bool { return self.source == self.src_param }
}

#: The SITL battery simulator (one battery per BATn instance that publishes; PX4 runs MAX_INSTANCES = 3).
pub class BatterySimulator {
    pub var batteries: list[Battery]
    pub var percentage: list[float]
    pub var published: list[BatteryStatus?]
    pub var next_run: int
    var p: ParamStore
    var last_integration: int

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.batteries = []
        self.percentage = []
        self.published = []
        for i in 0..3 {
            self.batteries.push(Battery(i + 1, p, SAMPLE_INTERVAL_US, SOURCE_POWER_MODULE))
            self.percentage.push(1.0)
            self.published.push(null)
        }
        self.next_run = 0
        self.last_integration = 0
    }

    fn _drain(self, i: int) -> float {
        let o = self.p.get(f"SIM_BAT{i + 1}_DRAIN")
        return if o > 0.0 { o } else { self.p.get("SIM_BAT_DRAIN") }
    }

    fn _min_pct(self, i: int) -> float {
        let o = self.p.get(f"SIM_BAT{i + 1}_MIN_PCT")
        return if o >= 0.0 { o } else { self.p.get("SIM_BAT_MIN_PCT") }
    }

    #: True when the 100 Hz schedule is due at `now` (ScheduleOnInterval deadlines advance by the interval).
    pub fn due(self, now: int) -> bool {
        if now < self.next_run { return false }
        self.next_run = if self.next_run == 0 {
            now + SAMPLE_INTERVAL_US
        } else {
            self.next_run + SAMPLE_INTERVAL_US
        }
        if self.next_run <= now { self.next_run = now + SAMPLE_INTERVAL_US }
        return true
    }

    #: BatterySimulator::Run at `now` with the armed state of the latest vehicle_status.
    pub fn run(self, now: int, armed: bool) -> void {
        for b in self.batteries {
            if b.pversion != self.p.version { b.update_params() }
        }
        for i in 0..self.batteries.len() {
            var d = self._drain(i)
            if d < 1.0 { d = 1.0 }
            let interval = _f(_f(d * 1000.0) * 1000.0)
            if armed {
                if self.last_integration != 0 {
                    let step = _f(_f(float(now - self.last_integration)) / interval)
                    self.percentage[i] = _f(self.percentage[i] - step)
                }
            } else {
                self.percentage[i] = 1.0
            }
            let floor = _f(self._min_pct(i) / 100.0)
            if self.percentage[i] < floor { self.percentage[i] = floor }
            let b = self.batteries[i]
            var v = _interpolate(self.percentage[i], 0.0, 1.0, b.v_empty, b.v_charged)
            v = _f(v * float(b.n_cells))
            b.connected = true
            b.update_voltage(v)
            b.update_current(-1.0)
            if b.voltage_valid {
                b.update_status(now, armed)
                let st = b.status(now)
                self.published[i] = if b.publishes() { st } else { null }
            }
        }
        self.last_integration = if armed { now } else { 0 }
    }

    #: The published status of battery 1, or null before the first publication.
    pub fn status(self) -> BatteryStatus? { return self.published[0] }
}
