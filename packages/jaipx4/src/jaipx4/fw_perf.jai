#: JaiPX4 fixed-wing performance model: PX4's PerformanceModel (airspeed limits with weight, load factor and flaps,
#: density-compensated climb and sink rates, trim throttle) and the standard atmosphere it uses, in float32.
#: Port of PX4 src/lib/fw_performance_model/PerformanceModel.cpp and src/lib/atmosphere/atmosphere.cpp, Copyright (c) PX4 Development Team, BSD-3-Clause (see packages/jaipx4/NOTICE-PX4).
from std.linalg import f32, round32, zeros32
from std.math import sqrt
from jaipx4.fmath import finite as _finite, fmin as _min, fmax as _max, constrain as _constrain, nan as _nan
from jaipx4.outer import cosf

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665
const RHO_SEA_LEVEL: f32 = 1.225
const RHO_11KM: f32 = 0.3639
const GAS_CONSTANT: f32 = 287.1
const ABSOLUTE_NULL_C: f32 = -273.15
const PRESSURE_SEA_LEVEL: f32 = 101325.0
const MIN_WEIGHT_RATIO: f32 = 0.5
const MAX_WEIGHT_RATIO: f32 = 2.0
const CLIMB_AT_CEILING: f32 = 0.5
const PI_F: f32 = 3.14159265358979323846

#: Parameter slots (the model's `DEFINE_PARAMETERS`), the fuel fraction and the atmosphere power term at the
#: service ceiling.
pub const PM_AIRSPD_MAX: int = 0
pub const PM_AIRSPD_MIN: int = 1
pub const PM_AIRSPD_TRIM: int = 2
pub const PM_AIRSPD_STALL: int = 3
pub const PM_CLMB_MAX: int = 4
pub const PM_SINK_MIN: int = 5
pub const PM_WEIGHT_BASE: int = 6
pub const PM_WEIGHT_GROSS: int = 7
pub const PM_WEIGHT_FUEL: int = 8
pub const PM_SERVICE_CEIL: int = 9
pub const PM_THR_TRIM: int = 10
pub const PM_THR_MAX: int = 11
pub const PM_THR_MIN: int = 12
pub const PM_THR_ASPD_MIN: int = 13
pub const PM_THR_ASPD_MAX: int = 14
pub const PM_AIRSPD_FLP_SC: int = 15
pub const PM_R_LIM: int = 16
pub const PM_FUEL_FRACTION: int = 17
pub const PM_CEIL_POW: int = 18
pub const PM_SIZE: int = 19

#: The parameter names in slot order.
pub let PERF_PARAM_NAMES: list[str] = [
    "FW_AIRSPD_MAX",
    "FW_AIRSPD_MIN",
    "FW_AIRSPD_TRIM",
    "FW_AIRSPD_STALL",
    "FW_T_CLMB_MAX",
    "FW_T_SINK_MIN",
    "WEIGHT_BASE",
    "WEIGHT_GROSS",
    "WEIGHT_FUEL",
    "FW_SERVICE_CEIL",
    "FW_THR_TRIM",
    "FW_THR_MAX",
    "FW_THR_MIN",
    "FW_THR_ASPD_MIN",
    "FW_THR_ASPD_MAX",
    "FW_AIRSPD_FLP_SC",
    "FW_R_LIM",
]

#: PX4's defaults with the 4003_gz_rc_cessna overrides (`FW_T_CLMB_MAX` 5, `FW_T_SINK_MIN` 3).
pub let PERF_PARAMS: dict[str, float] = {
    "FW_AIRSPD_MAX": 20.0,
    "FW_AIRSPD_MIN": 10.0,
    "FW_AIRSPD_TRIM": 15.0,
    "FW_AIRSPD_STALL": 7.0,
    "FW_T_CLMB_MAX": 5.0,
    "FW_T_SINK_MIN": 3.0,
    "WEIGHT_BASE": -1.0,
    "WEIGHT_GROSS": -1.0,
    "WEIGHT_FUEL": -1.0,
    "FW_SERVICE_CEIL": -1.0,
    "FW_THR_TRIM": 0.6,
    "FW_THR_MAX": 1.0,
    "FW_THR_MIN": 0.0,
    "FW_THR_ASPD_MIN": 0.0,
    "FW_THR_ASPD_MAX": 0.0,
    "FW_AIRSPD_FLP_SC": 1.0,
    "FW_R_LIM": 50.0,
}

@ieee
fn _temp_gradient() -> f32 {
    let a: f32 = -6.5
    let b: f32 = 1000.0
    return a / b
}

@ieee
fn _temp_ref_kelvin() -> f32 {
    let t: f32 = 15.0
    return t - ABSOLUTE_NULL_C
}

#: The base of `getPressureFromAltitude`'s `powf` at the service ceiling.
@compile
@ieee
pub fn perf_pow_base(f: list[f32]) -> f32 {
    let ceiling: f32 = f[PM_SERVICE_CEIL]
    let tref = _temp_ref_kelvin()
    return (ceiling * _temp_gradient() + tref) / tref
}

#: The exponent of `getPressureFromAltitude`'s `powf`, `-g / (gradient * R)` folded in float32.
@compile
@ieee
pub fn perf_pow_exponent() -> f32 {
    let g: f32 = ONE_G
    let r: f32 = GAS_CONSTANT
    return -g / (_temp_gradient() * r)
}

@ieee
fn _ceiling_density(f: list[f32]) -> f32 {
    let ceiling: f32 = f[PM_SERVICE_CEIL]
    let power: f32 = f[PM_CEIL_POW]
    let pressure: f32 = PRESSURE_SEA_LEVEL * power
    let fifteen: f32 = 15.0
    let temperature: f32 = fifteen + _temp_gradient() * ceiling
    let r: f32 = GAS_CONSTANT
    return pressure / (r * (temperature - ABSOLUTE_NULL_C))
}

@ieee
fn _sanitise_density(rho: f32) -> f32 {
    var d = rho
    if not _finite(d) { d = RHO_SEA_LEVEL }
    return _max(d, RHO_11KM)
}

#: `getWeightRatio`: gross (less burnt fuel) over base weight, in [0.5, 2], or 1 without weights.
@compile
@ieee
pub fn perf_weight_ratio(f: list[f32]) -> f32 {
    var factor: f32 = 1.0
    let base: f32 = f[PM_WEIGHT_BASE]
    let gross: f32 = f[PM_WEIGHT_GROSS]
    if base > FLT_EPS and gross > FLT_EPS {
        var weight = gross
        let fuel: f32 = f[PM_WEIGHT_FUEL]
        let fraction: f32 = f[PM_FUEL_FRACTION]
        if fuel > FLT_EPS and _finite(fraction) {
            let one: f32 = 1.0
            weight = weight - (one - fraction) * fuel
        }
        factor = _constrain(weight / base, MIN_WEIGHT_RATIO, MAX_WEIGHT_RATIO)
    }
    return factor
}

#: `getMaximumClimbRate`: `FW_T_CLMB_MAX`, reduced toward 0.5 m/s at the service ceiling's density, over the weight ratio.
@compile
@ieee
pub fn perf_max_climb_rate(f: list[f32], air_density: f32) -> f32 {
    let rho = _sanitise_density(air_density)
    let clmb: f32 = f[PM_CLMB_MAX]
    var climb = clmb
    let ceiling: f32 = f[PM_SERVICE_CEIL]
    if ceiling > FLT_EPS {
        let ceiling_density = _ceiling_density(f)
        let zero: f32 = 0.0
        let gradient = _max((clmb - CLIMB_AT_CEILING) / (RHO_SEA_LEVEL - ceiling_density), zero)
        let delta: f32 = rho - RHO_SEA_LEVEL
        climb = _constrain(clmb + gradient * delta, CLIMB_AT_CEILING, clmb)
    }
    return climb / perf_weight_ratio(f)
}

#: `getMinimumSinkRate`: `FW_T_SINK_MIN` scaled by `sqrt(weight ratio * rho0 / rho)`.
@compile
@ieee
pub fn perf_min_sink_rate(f: list[f32], air_density: f32) -> f32 {
    let rho = _sanitise_density(air_density)
    let sink: f32 = f[PM_SINK_MIN]
    return sink * sqrt(perf_weight_ratio(f) * RHO_SEA_LEVEL / rho)
}

#: `getAirDensityThrottleScale`: `sqrt(rho0 / rho)` within [1, its value at 11 km].
@compile
@ieee
pub fn perf_density_throttle_scale(f: list[f32], air_density: f32) -> f32 {
    let rho = _sanitise_density(air_density)
    let rho0: f32 = RHO_SEA_LEVEL
    let rho11: f32 = RHO_11KM
    let eas2tas = sqrt(rho0 / rho)
    let at_11km = sqrt(rho0 / rho11)
    return _constrain(eas2tas, 1.0, at_11km)
}

@ieee
fn _trim_throttle_for_cas(f: list[f32], cas: f32) -> f32 {
    let trim: f32 = f[PM_THR_TRIM]
    let aspd_min: f32 = f[PM_THR_ASPD_MIN]
    let aspd_max: f32 = f[PM_THR_ASPD_MAX]
    let as_trim: f32 = f[PM_AIRSPD_TRIM]
    let as_min: f32 = f[PM_AIRSPD_MIN]
    let as_max: f32 = f[PM_AIRSPD_MAX]
    var throttle = trim
    let below: f32 = (trim - aspd_min) / (as_trim - as_min)
    let above: f32 = (aspd_max - trim) / (as_max - as_trim)
    if _finite(cas) and _finite(below) and aspd_min > FLT_EPS and cas < as_trim {
        throttle = trim - below * (as_trim - cas)
    } elif _finite(cas) and _finite(above) and aspd_max > FLT_EPS and cas > as_trim {
        throttle = trim + above * (cas - as_trim)
    }
    return throttle
}

#: `getTrimThrottle`: trim throttle at the calibrated airspeed setpoint, density-scaled, within the limits.
@compile
@ieee
pub fn perf_trim_throttle(
    f: list[f32],
    throttle_min: f32,
    throttle_max: f32,
    airspeed_sp: f32,
    air_density: f32
) -> f32 {
    let trim: f32 = _trim_throttle_for_cas(f, airspeed_sp) *
        perf_density_throttle_scale(f, air_density)
    return _constrain(trim, throttle_min, throttle_max)
}

#: `getCalibratedTrimAirspeed`.
@compile
@ieee
pub fn perf_trim_airspeed(f: list[f32]) -> f32 {
    let trim: f32 = f[PM_AIRSPD_TRIM]
    let lo: f32 = f[PM_AIRSPD_MIN]
    let hi: f32 = f[PM_AIRSPD_MAX]
    return _constrain(trim * sqrt(perf_weight_ratio(f)), lo, hi)
}

@ieee
fn _flap_airspeed(f: list[f32], slot: int, load_factor: f32, flaps: f32) -> f32 {
    let load = _max(load_factor, FLT_EPS)
    let scale: f32 = f[PM_AIRSPD_FLP_SC]
    let one: f32 = 1.0
    let flap_factor: f32 = (one - flaps) * one + flaps * scale
    let speed: f32 = f[slot]
    return speed * flap_factor * sqrt(perf_weight_ratio(f) * load)
}

#: `getMinimumCalibratedAirspeed` at a load factor and flaps setpoint.
@compile
@ieee
pub fn perf_min_airspeed(f: list[f32], load_factor: f32, flaps: f32) -> f32 {
    return _flap_airspeed(f, PM_AIRSPD_MIN, load_factor, flaps)
}

#: `getCalibratedStallAirspeed` at a load factor and flaps setpoint.
@compile
@ieee
pub fn perf_stall_airspeed(f: list[f32], load_factor: f32, flaps: f32) -> f32 {
    return _flap_airspeed(f, PM_AIRSPD_STALL, load_factor, flaps)
}

#: `getMaximumCalibratedAirspeed`.
@compile
@ieee
pub fn perf_max_airspeed(f: list[f32]) -> f32 {
    let v: f32 = f[PM_AIRSPD_MAX]
    return v
}

#: `setFuelFractionRemaining`: kept within [0, 1]; a NaN leaves the last value.
@compile
@ieee
pub fn perf_set_fuel_fraction(f: list[f32], fraction: f32) -> void {
    if _finite(fraction) { f[PM_FUEL_FRACTION] = _constrain(fraction, 0.0, 1.0) }
}

#: `getFuelFractionRemaining` from a `fuel_tank_status` message, NaN when nothing usable is reported.
@compile
@ieee
pub fn perf_fuel_fraction(
    percent_remaining: int,
    remaining: f32,
    capacity: f32,
    consumed: f32
) -> f32 {
    var fraction = _nan()
    let one: f32 = 1.0
    if percent_remaining <= 100 {
        let p: f32 = percent_remaining
        let k: f32 = 0.01
        fraction = p * k
    } elif _finite(remaining) and capacity > FLT_EPS {
        fraction = remaining / capacity
    } elif _finite(consumed) and capacity > FLT_EPS {
        fraction = one - consumed / capacity
    }
    return if _finite(fraction) { _constrain(fraction, 0.0, 1.0) } else { _nan() }
}

#: `runSanityChecks`: false when the airspeed limits, trim, stall or the bank limit are inconsistent.
@compile
@ieee
pub fn perf_sanity_checks(f: list[f32]) -> bool {
    var ok = true
    let as_max: f32 = f[PM_AIRSPD_MAX]
    let as_min: f32 = f[PM_AIRSPD_MIN]
    let as_trim: f32 = f[PM_AIRSPD_TRIM]
    let as_stall: f32 = f[PM_AIRSPD_STALL]
    let five: f32 = 5.0
    let hundred: f32 = 100.0
    if as_max < as_min { ok = false }
    if as_max < five or as_min > hundred { ok = false }
    if as_trim < as_min or as_trim > as_max { ok = false }
    if as_stall > as_min { ok = false }
    let r_lim: f32 = f[PM_R_LIM]
    let deg: f32 = 180.0
    let pi: f32 = PI_F
    let rad: f32 = pi / deg
    let one: f32 = 1.0
    let load: f32 = one / cosf(r_lim * rad)
    let zero: f32 = 0.0
    if perf_min_airspeed(f, load, zero) > as_max { ok = false }
    return ok
}

#: `isFuelCompensationEnabled`.
@compile
@ieee
pub fn perf_fuel_compensation(f: list[f32]) -> bool {
    let fuel: f32 = f[PM_WEIGHT_FUEL]
    return fuel > FLT_EPS
}

#: `updateParameters`: parameter values by name (missing names take `PERF_PARAMS`), with the atmosphere power term
#: computed as the crlibm reference does: the f64 `pow` of the float32 base and exponent, rounded once.
pub fn perf_set_params(f: list[f32], params: dict[str, float]) -> void {
    for k in 0..PERF_PARAM_NAMES.len() {
        let name = PERF_PARAM_NAMES[k]
        f[k] = round32(if name in params { params[name] } else { PERF_PARAMS[name] })
    }
    let base: float = perf_pow_base(f)
    let exponent: float = perf_pow_exponent()
    f[PM_CEIL_POW] = round32(base ** exponent)
}

#: A model buffer with no fuel fraction known.
pub fn perf_buffer(params: dict[str, float]) -> list[f32] {
    var f = zeros32(PM_SIZE)
    f[PM_FUEL_FRACTION] = _nan()
    perf_set_params(f, params)
    return f
}

#: PX4's fixed-wing performance model.
#:
#: ```
#: from jaipx4.fw_perf import PerformanceModel, PERF_PARAMS
#: let pm = PerformanceModel(PERF_PARAMS)
#: pm.max_climb_rate(1.225)
#: pm.min_airspeed(1.0, 0.0)
#: ```
pub class PerformanceModel {
    pub var f: list[f32]

    pub fn init(self, params: dict[str, float]) { self.f = perf_buffer(params) }

    #: `getMaximumClimbRate`.
    pub fn max_climb_rate(self, air_density: float) -> float {
        return perf_max_climb_rate(self.f, air_density)
    }

    #: `getMinimumSinkRate`.
    pub fn min_sink_rate(self, air_density: float) -> float {
        return perf_min_sink_rate(self.f, air_density)
    }

    #: `getWeightRatio`.
    pub fn weight_ratio(self) -> float { return perf_weight_ratio(self.f) }

    #: `setFuelFractionRemaining`.
    pub fn set_fuel_fraction(self, fraction: float) -> void {
        perf_set_fuel_fraction(self.f, fraction)
    }

    #: `isFuelCompensationEnabled`.
    pub fn fuel_compensation_enabled(self) -> bool { return perf_fuel_compensation(self.f) }

    #: `updateParameters`.
    pub fn update_parameters(self, params: dict[str, float]) -> void {
        perf_set_params(self.f, params)
    }

    #: `getTrimThrottle`.
    pub fn trim_throttle(
        self,
        throttle_min: float,
        throttle_max: float,
        airspeed_sp: float,
        air_density: float
    ) -> float {
        return perf_trim_throttle(self.f, throttle_min, throttle_max, airspeed_sp, air_density)
    }

    #: `getAirDensityThrottleScale`.
    pub fn density_throttle_scale(self, air_density: float) -> float {
        return perf_density_throttle_scale(self.f, air_density)
    }

    #: `getCalibratedTrimAirspeed`.
    pub fn trim_airspeed(self) -> float { return perf_trim_airspeed(self.f) }

    #: `getMinimumCalibratedAirspeed`.
    pub fn min_airspeed(self, load_factor: float, flaps: float) -> float {
        return perf_min_airspeed(self.f, load_factor, flaps)
    }

    #: `getCalibratedStallAirspeed`.
    pub fn stall_airspeed(self, load_factor: float, flaps: float) -> float {
        return perf_stall_airspeed(self.f, load_factor, flaps)
    }

    #: `getMaximumCalibratedAirspeed`.
    pub fn max_airspeed(self) -> float { return perf_max_airspeed(self.f) }

    #: `runSanityChecks`.
    pub fn sanity_checks(self) -> bool { return perf_sanity_checks(self.f) }
}
