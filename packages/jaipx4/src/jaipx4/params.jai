#: PX4 parameters the flight core reads, under their PX4 names, with PX4 main's defaults and the
#: `4001_gz_x500` airframe overrides. Configuration time only: nothing here is on a hot path.

let _GENERIC: dict[str, float] = {
    "IMU_GYRO_CUTOFF": 40.0,
    "IMU_DGYRO_CUTOFF": 20.0,
    "IMU_GYRO_NF0_FRQ": 0.0,
    "IMU_GYRO_NF0_BW": 20.0,
    "IMU_GYRO_NF1_FRQ": 0.0,
    "IMU_GYRO_NF1_BW": 20.0,
    "IMU_GYRO_RATEMAX": 800.0,
    "MC_ROLLRATE_P": 0.15,
    "MC_ROLLRATE_I": 0.2,
    "MC_ROLLRATE_D": 0.003,
    "MC_ROLLRATE_FF": 0.0,
    "MC_ROLLRATE_K": 1.0,
    "MC_RR_INT_LIM": 0.3,
    "MC_PITCHRATE_P": 0.15,
    "MC_PITCHRATE_I": 0.2,
    "MC_PITCHRATE_D": 0.003,
    "MC_PITCHRATE_FF": 0.0,
    "MC_PITCHRATE_K": 1.0,
    "MC_PR_INT_LIM": 0.3,
    "MC_YAWRATE_P": 0.2,
    "MC_YAWRATE_I": 0.1,
    "MC_YAWRATE_D": 0.0,
    "MC_YAWRATE_FF": 0.0,
    "MC_YAWRATE_K": 1.0,
    "MC_YR_INT_LIM": 0.3,
    "MC_YAW_TQ_CUTOFF": 2.0,
    "MC_BAT_SCALE_EN": 0.0,
    "MC_GC_EN": 0.0,
    "MC_ROLL_P": 4.0,
    "MC_PITCH_P": 4.0,
    "MC_YAW_P": 2.8,
    "MC_YAW_WEIGHT": 0.4,
    "MC_ROLLRATE_MAX": 220.0,
    "MC_PITCHRATE_MAX": 220.0,
    "MC_YAWRATE_MAX": 200.0,
    "MC_REF_W_N": 50.0,
    "MC_REF_FF": 0.0,
    "MC_REF_FF_MAX": 100.0,
    "MPC_XY_P": 0.95,
    "MPC_Z_P": 1.0,
    "MPC_XY_VEL_P_ACC": 1.8,
    "MPC_XY_VEL_I_ACC": 0.4,
    "MPC_XY_VEL_D_ACC": 0.2,
    "MPC_Z_VEL_P_ACC": 4.0,
    "MPC_Z_VEL_I_ACC": 2.0,
    "MPC_Z_VEL_D_ACC": 0.0,
    "MPC_XY_VEL_MAX": 12.0,
    "MPC_Z_VEL_MAX_UP": 3.0,
    "MPC_Z_VEL_MAX_DN": 1.5,
    "MPC_TILTMAX_AIR": 45.0,
    "MPC_TILTMAX_LND": 12.0,
    "MPC_THR_MIN": 0.12,
    "MPC_THR_MAX": 1.0,
    "MPC_THR_HOVER": 0.5,
    "MPC_THR_XY_MARG": 0.3,
    "MPC_ACC_DECOUPLE": 1.0,
    "CA_AIRFRAME": 0.0,
    "CA_METHOD": 2.0,
    "CA_ROTOR_COUNT": 0.0,
    "CA_R_REV": 0.0,
    "MC_AIRMODE": 0.0,
    "THR_MDL_FAC": 0.0,
}

let _ROTOR_DEFAULTS: dict[str, float] = {
    "PX": 0.0,
    "PY": 0.0,
    "PZ": 0.0,
    "AX": 0.0,
    "AY": 0.0,
    "AZ": -1.0,
    "CT": 6.5,
    "KM": 0.05,
}

let _X500: dict[str, float] = {
    "CA_AIRFRAME": 0.0,
    "CA_ROTOR_COUNT": 4.0,
    "CA_ROTOR0_PX": 0.174,
    "CA_ROTOR0_PY": 0.174,
    "CA_ROTOR0_KM": 0.05,
    "CA_ROTOR1_PX": -0.174,
    "CA_ROTOR1_PY": -0.174,
    "CA_ROTOR1_KM": 0.05,
    "CA_ROTOR2_PX": 0.174,
    "CA_ROTOR2_PY": -0.174,
    "CA_ROTOR2_KM": -0.05,
    "CA_ROTOR3_PX": -0.174,
    "CA_ROTOR3_PY": 0.174,
    "CA_ROTOR3_KM": -0.05,
    "MPC_THR_HOVER": 0.6,
    "SIM_GZ_EC_MIN1": 150.0,
    "SIM_GZ_EC_MIN2": 150.0,
    "SIM_GZ_EC_MIN3": 150.0,
    "SIM_GZ_EC_MIN4": 150.0,
}

let _ESC_DEFAULTS: dict[str, float] = {"MIN": 0.0, "MAX": 1000.0, "DIS": 0.0}

#: Maximum rotors PX4's rotor effectiveness reads (`NUM_ROTORS_MAX`).
pub const NUM_ROTORS_MAX: int = 12
#: Motor outputs of the gz ESC interface (`SIM_GZ_EC_*1` to `*8`).
pub const NUM_ESC_OUTPUTS: int = 8

#: A parameter set: PX4 names to values. Unset names fall back to PX4's defaults.
pub class Params {
    pub var values: dict[str, float]

    pub fn init(self) { self.values = _GENERIC.copy() }

    #: The value of `name`, raising `KeyError` for a name PX4's flight core does not read.
    pub fn get(self, name: str) -> float {
        if name in self.values { return self.values[name] }
        let rotor = _rotor_field(name)
        if rotor != "" { return _ROTOR_DEFAULTS[rotor] }
        let esc = _esc_field(name)
        if esc != "" { return _ESC_DEFAULTS[esc] }
        throw KeyError(f"unknown parameter {name}")
    }

    #: Set `name` to `value`; the name must be one `get` knows.
    pub fn set(self, name: str, value: float) -> void {
        self.get(name)
        self.values[name] = value
    }

    #: `get` as an int, for enum and count parameters.
    pub fn get_int(self, name: str) -> int { return int(self.get(name)) }
}

fn _rotor_field(name: str) -> str {
    if not name.starts_with("CA_ROTOR") or name.len() < 12 { return "" }
    let field = name[name.len() - 2:]
    let index = name[8:name.len() - 3].to_int()
    if index is null or name[name.len() - 3] != "_" or field not in _ROTOR_DEFAULTS { return "" }
    let i = index ?? 0
    if i < 0 or i >= NUM_ROTORS_MAX { return "" }
    return field
}

fn _esc_field(name: str) -> str {
    if not name.starts_with("SIM_GZ_EC_") or name.len() != 14 { return "" }
    let field = name[10:13]
    let index = name[13:].to_int()
    if index is null or field not in _ESC_DEFAULTS { return "" }
    let i = index ?? 0
    if i < 1 or i > NUM_ESC_OUTPUTS { return "" }
    return field
}

#: PX4 main's defaults for a generic multicopter (`rc.mc_defaults` applied).
pub fn generic_quad() -> Params { return Params() }

#: The `4001_gz_x500` airframe: generic multicopter defaults plus its geometry and ESC mapping.
pub fn x500() -> Params {
    let p = Params()
    for name in _X500.keys() { p.values[name] = _X500[name] }
    return p
}
