#: The uORB messages of the sensor port (PX4's msg/*.msg fields the sensor path reads or writes).

#: `sensor_accel` and `sensor_gyro`.
pub class SensorImu {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var is_external: bool
    pub var temperature: float
    pub var error_count: int
    pub var x: float
    pub var y: float
    pub var z: float
    pub var clip: list[int]
    pub var samples: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.is_external = false
        self.temperature = 0.0
        self.error_count = 0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.clip = [0, 0, 0]
        self.samples = 0
    }
}

#: `sensor_accel_fifo` and `sensor_gyro_fifo` with one sample.
pub class SensorFifo {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var is_external: bool
    pub var dt: float
    pub var scale: float
    pub var samples: int
    pub var raw: list[int]

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.is_external = false
        self.dt = 0.0
        self.scale = 0.0
        self.samples = 0
        self.raw = [0, 0, 0]
    }
}

#: `sensor_mag`.
pub class SensorMag {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var is_external: bool
    pub var x: float
    pub var y: float
    pub var z: float
    pub var temperature: float
    pub var error_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.is_external = false
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.temperature = 0.0
        self.error_count = 0
    }
}

#: `sensor_baro`.
pub class SensorBaro {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var is_external: bool
    pub var pressure: float
    pub var temperature: float
    pub var error_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.is_external = false
        self.pressure = 0.0
        self.temperature = 0.0
        self.error_count = 0
    }
}

#: `sensor_gnss` (the fields simulator_mavlink fills).
pub class SensorGnss {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var eph: float
    pub var epv: float
    pub var hdop: float
    pub var vdop: float
    pub var vel: list[float]
    pub var sacc: float
    pub var vel_ned_valid: bool
    pub var fix: int
    pub var sats: int
    pub var jamming_state: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.lat = 0.0
        self.lon = 0.0
        self.alt = 0.0
        self.eph = 0.0
        self.epv = 0.0
        self.hdop = 0.0
        self.vdop = 0.0
        self.vel = [0.0, 0.0, 0.0]
        self.sacc = 0.0
        self.vel_ned_valid = false
        self.fix = 0
        self.sats = 0
        self.jamming_state = 0
    }
}

#: `vehicle_imu`.
pub class VehicleImuMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var accel_device_id: int
    pub var gyro_device_id: int
    pub var delta_angle: list[float]
    pub var delta_angle_dt: int
    pub var delta_velocity: list[float]
    pub var delta_velocity_dt: int
    pub var delta_angle_clipping: int
    pub var delta_velocity_clipping: int
    pub var accel_calibration_count: int
    pub var gyro_calibration_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.accel_device_id = 0
        self.gyro_device_id = 0
        self.delta_angle = [0.0, 0.0, 0.0]
        self.delta_angle_dt = 0
        self.delta_velocity = [0.0, 0.0, 0.0]
        self.delta_velocity_dt = 0
        self.delta_angle_clipping = 0
        self.delta_velocity_clipping = 0
        self.accel_calibration_count = 0
        self.gyro_calibration_count = 0
    }
}

#: `vehicle_imu_status`.
pub class VehicleImuStatus {
    pub var timestamp: int
    pub var accel_device_id: int
    pub var gyro_device_id: int
    pub var accel_clipping: list[int]
    pub var gyro_clipping: list[int]
    pub var accel_error_count: int
    pub var gyro_error_count: int
    pub var accel_rate_hz: float
    pub var gyro_rate_hz: float
    pub var accel_raw_rate_hz: float
    pub var gyro_raw_rate_hz: float
    pub var accel_vibration_metric: float
    pub var gyro_vibration_metric: float
    pub var delta_angle_coning_metric: float
    pub var temperature_accel: float
    pub var temperature_gyro: float

    pub fn init(self) {
        self.timestamp = 0
        self.accel_device_id = 0
        self.gyro_device_id = 0
        self.accel_clipping = [0, 0, 0]
        self.gyro_clipping = [0, 0, 0]
        self.accel_error_count = 0
        self.gyro_error_count = 0
        self.accel_rate_hz = 0.0
        self.gyro_rate_hz = 0.0
        self.accel_raw_rate_hz = 0.0
        self.gyro_raw_rate_hz = 0.0
        self.accel_vibration_metric = 0.0
        self.gyro_vibration_metric = 0.0
        self.delta_angle_coning_metric = 0.0
        self.temperature_accel = 0.0
        self.temperature_gyro = 0.0
    }

    pub fn copy(self) -> VehicleImuStatus {
        let s = VehicleImuStatus()
        s.timestamp = self.timestamp
        s.accel_device_id = self.accel_device_id
        s.gyro_device_id = self.gyro_device_id
        s.accel_clipping = self.accel_clipping.copy()
        s.gyro_clipping = self.gyro_clipping.copy()
        s.accel_error_count = self.accel_error_count
        s.gyro_error_count = self.gyro_error_count
        s.accel_rate_hz = self.accel_rate_hz
        s.gyro_rate_hz = self.gyro_rate_hz
        s.accel_raw_rate_hz = self.accel_raw_rate_hz
        s.gyro_raw_rate_hz = self.gyro_raw_rate_hz
        s.accel_vibration_metric = self.accel_vibration_metric
        s.gyro_vibration_metric = self.gyro_vibration_metric
        s.delta_angle_coning_metric = self.delta_angle_coning_metric
        s.temperature_accel = self.temperature_accel
        s.temperature_gyro = self.temperature_gyro
        return s
    }
}

#: `sensor_selection`.
pub class SensorSelection {
    pub var timestamp: int
    pub var accel_device_id: int
    pub var gyro_device_id: int

    pub fn init(self) {
        self.timestamp = 0
        self.accel_device_id = 0
        self.gyro_device_id = 0
    }
}

#: `estimator_sensor_bias` (gyro and accel parts; the magnetometer part is left unset).
pub class EstimatorSensorBias {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var gyro_device_id: int
    pub var gyro_bias: list[float]
    pub var gyro_bias_valid: bool
    pub var accel_device_id: int
    pub var accel_bias: list[float]
    pub var accel_bias_valid: bool

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.gyro_device_id = 0
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.gyro_bias_valid = false
        self.accel_device_id = 0
        self.accel_bias = [0.0, 0.0, 0.0]
        self.accel_bias_valid = false
    }
}

#: The `estimator_status_flags` bits VehicleAirData reads.
pub class EstimatorStatusFlags {
    pub var timestamp: int
    pub var cs_in_air: bool
    pub var cs_gps_hgt: bool
    pub var cs_baro_fault: bool

    pub fn init(self) {
        self.timestamp = 0
        self.cs_in_air = false
        self.cs_gps_hgt = false
        self.cs_baro_fault = false
    }
}

#: `vehicle_control_mode.flag_armed` and `vehicle_status.arming_state` as one flag.
pub class ArmedMsg {
    pub var timestamp: int
    pub var armed: bool

    pub fn init(self, timestamp: int, armed: bool) {
        self.timestamp = timestamp
        self.armed = armed
    }
}

#: `vehicle_land_detected.landed` and `at_rest`.
pub class LandMsg {
    pub var timestamp: int
    pub var landed: bool
    pub var at_rest: bool

    pub fn init(self, timestamp: int, landed: bool, at_rest: bool) {
        self.timestamp = timestamp
        self.landed = landed
        self.at_rest = at_rest
    }
}

#: `vehicle_angular_velocity`.
pub class AngularVelocityMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var xyz: list[float]
    pub var xyz_derivative: list[float]

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.xyz = [0.0, 0.0, 0.0]
        self.xyz_derivative = [0.0, 0.0, 0.0]
    }
}

#: `vehicle_acceleration`.
pub class AccelerationMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var xyz: list[float]

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.xyz = [0.0, 0.0, 0.0]
    }
}

#: `sensor_combined`.
pub class SensorCombined {
    pub var timestamp: int
    pub var gyro_rad: list[float]
    pub var gyro_integral_dt: int
    pub var accelerometer_timestamp_relative: int
    pub var accelerometer_m_s2: list[float]
    pub var accelerometer_integral_dt: int
    pub var accelerometer_clipping: int
    pub var gyro_clipping: int
    pub var accel_calibration_count: int
    pub var gyro_calibration_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.gyro_rad = [0.0, 0.0, 0.0]
        self.gyro_integral_dt = 0
        self.accelerometer_timestamp_relative = 0
        self.accelerometer_m_s2 = [0.0, 0.0, 0.0]
        self.accelerometer_integral_dt = 0
        self.accelerometer_clipping = 0
        self.gyro_clipping = 0
        self.accel_calibration_count = 0
        self.gyro_calibration_count = 0
    }

    pub fn copy(self) -> SensorCombined {
        let c = SensorCombined()
        c.timestamp = self.timestamp
        let g = c.gyro_rad
        let a = c.accelerometer_m_s2
        for i in 0..3 {
            g[i] = self.gyro_rad[i]
            a[i] = self.accelerometer_m_s2[i]
        }
        c.gyro_integral_dt = self.gyro_integral_dt
        c.accelerometer_timestamp_relative = self.accelerometer_timestamp_relative
        c.accelerometer_integral_dt = self.accelerometer_integral_dt
        c.accelerometer_clipping = self.accelerometer_clipping
        c.gyro_clipping = self.gyro_clipping
        c.accel_calibration_count = self.accel_calibration_count
        c.gyro_calibration_count = self.gyro_calibration_count
        return c
    }
}

#: `sensors_status_imu` for instance 0.
pub class SensorsStatusImu {
    pub var timestamp: int
    pub var accel_inconsistency: float
    pub var gyro_inconsistency: float
    pub var accel_healthy: bool
    pub var gyro_healthy: bool
    pub var accel_priority: int
    pub var gyro_priority: int

    pub fn init(self) {
        self.timestamp = 0
        self.accel_inconsistency = 0.0
        self.gyro_inconsistency = 0.0
        self.accel_healthy = false
        self.gyro_healthy = false
        self.accel_priority = 0
        self.gyro_priority = 0
    }
}

#: `sensors_status_baro` / `sensors_status_mag` for instance 0.
pub class SensorsStatus {
    pub var timestamp: int
    pub var inconsistency: float
    pub var healthy: bool

    pub fn init(self, timestamp: int, inconsistency: float, healthy: bool) {
        self.timestamp = timestamp
        self.inconsistency = inconsistency
        self.healthy = healthy
    }
}

#: `vehicle_air_data`.
pub class AirDataMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var baro_device_id: int
    pub var baro_alt_meter: float
    pub var baro_pressure_pa: float
    pub var ambient_temperature: float
    pub var temperature_source: int
    pub var rho: float
    pub var calibration_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.baro_device_id = 0
        self.baro_alt_meter = 0.0
        self.baro_pressure_pa = 0.0
        self.ambient_temperature = 0.0
        self.temperature_source = 0
        self.rho = 0.0
        self.calibration_count = 0
    }
}

#: `vehicle_magnetometer`.
pub class MagnetometerMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var device_id: int
    pub var magnetometer_ga: list[float]
    pub var calibration_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.device_id = 0
        self.magnetometer_ga = [0.0, 0.0, 0.0]
        self.calibration_count = 0
    }
}

#: `sensor_preflight_mag`.
pub class PreflightMag {
    pub var timestamp: int
    pub var mag_inconsistency_angle: float

    pub fn init(self, timestamp: int, angle: float) {
        self.timestamp = timestamp
        self.mag_inconsistency_angle = angle
    }
}

#: `vehicle_gnss`.
pub class VehicleGnssMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var receiver: SensorGnss
    pub var selected_instance: int
    pub var selection_count: int
    pub var usable: bool
    pub var strict: bool
    pub var failed_strict_checks: int
    pub var failed_relaxed_checks: int

    pub fn init(self, receiver: SensorGnss) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.receiver = receiver
        self.selected_instance = 0
        self.selection_count = 0
        self.usable = false
        self.strict = false
        self.failed_strict_checks = 0
        self.failed_relaxed_checks = 0
    }
}
