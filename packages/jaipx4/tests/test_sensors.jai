#: The sensor front end against PX4's sensor path: simulator_mavlink's int16 FIFO (truncating cast, clipping), the
#: drivers' two-sample trapezoid, VehicleIMU's trapezoid integrator with coning correction, VehicleAirData and
#: VehicleMagnetometer averaging at SENS_BARO_RATE/SENS_MAG_RATE, the ISA altitude, and the GNSS delay.
from std.test import assert_eq, assert_true, assert_false, assert_near
from std.linalg import round32
import jaipx4.sensors as sn

fn _feed(s: sn.SensorFrontEnd, t: int, acc: list[float], gyr: list[float], fields: int) -> void {
    s.clear()
    s.hil_sensor(t, acc, gyr, [0.2, 0.0, 0.4], 950.0, 15.0, fields)
}

fn test_fifo_counts_truncate_and_trapezoid() -> void {
    let s = sn.SensorFrontEnd()
    let a = sn.ACCEL_SCALE
    _feed(s, 4000, [0.0, 0.0, -9.80665], [0.0, 0.0, 0.0], 0x3F)
    assert_eq(s.sensor_accel[2], round32(round32(0.5 * -2048.0) * a))
    _feed(s, 8000, [0.0, 0.0, -9.80665], [0.0, 0.0, 0.0], 0x3F)
    assert_eq(s.sensor_accel[2], round32(-2048.0 * a))
    _feed(s, 12000, [1.7 * a, -1.7 * a, 0.0], [0.0, 0.0, 0.0], 0x3F)
    assert_eq(s.sensor_accel[0], round32(round32(0.5 * 1.0) * a))
    assert_eq(s.sensor_accel[1], round32(round32(0.5 * -1.0) * a))
    _feed(s, 16000, [0.0, 0.0, 0.0], [0.0, 3.5 * sn.GYRO_SCALE, 0.0], 0x3F)
    assert_eq(s.gyro_fifo[1], round32(3.0 * sn.GYRO_SCALE))
    _feed(s, 20000, [400.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0x3F)
    assert_eq(s.sensor_accel[0], round32(round32(0.5 * 32767.0) * a))
}

fn test_integrator_publishes_every_sample_after_configuration() -> void {
    let s = sn.SensorFrontEnd()
    var published = 0
    var t = 4000
    for k in 0..30 {
        _feed(s, t, [0.0, 0.0, -9.80665], [0.01, 0.0, 0.0], 0x3F)
        if s.imu_new {
            published += 1
            assert_eq(s.gyro_dt, 4000)
            assert_eq(s.accel_dt, 4000)
            assert_eq(s.imu_ts, t)
        }
        t += 4000
    }
    assert_eq(published, 20)
    assert_near(s.gyro_rad[0], 0.01, 1e-3)
    assert_near(s.accel[2], -9.80665, 5e-3)
}

fn test_baro_and_mag_average_at_their_publication_rates() -> void {
    let s = sn.SensorFrontEnd(20.0, 15.0, 110)
    var baro = 0
    var mag = 0
    var t = 4000
    for k in 0..500 {
        var fields = 0x3F
        if k % 5 == 0 { fields = fields | 0x1A00 }
        if k % 2 == 0 { fields = fields | 0x1C0 }
        _feed(s, t, [0.0, 0.0, -9.8], [0.0, 0.0, 0.0], fields)
        if s.baro_new { baro += 1 }
        if s.mag_new { mag += 1 }
        t += 4000
    }
    assert_true(baro >= 38 and baro <= 41, f"{baro}")
    assert_true(mag >= 28 and mag <= 31, f"{mag}")
    assert_near(s.baro_alt, sn.altitude_from_pressure(95000.0, 101325.0), 1e-3)
}

fn test_isa_altitude() -> void {
    assert_eq(sn.altitude_from_pressure(101325.0, 101325.0), 0.0)
    assert_near(sn.altitude_from_pressure(95461.0, 101325.0), 500.0, 1.0)
}

fn test_gnss_delay_and_checks() -> void {
    let s = sn.SensorFrontEnd(20.0, 15.0, 110)
    var usable = false
    var t = 1000000
    for k in 0..400 {
        s.clear()
        s.hil_gps(t, 473979710, 85461637, 488000, 90, 178, 0, 0, 0, 3, 10)
        usable = s.gps_usable
        assert_eq(s.gps_ts_sample, t - 110000)
        t += 33000
    }
    assert_true(usable)
    assert_near(s.gps_lat, 47.397971, 1e-6)
    assert_eq(s.gps_eph, round32(0.9))
    s.clear()
    s.hil_gps(t, 473979710, 85461637, 488000, 90, 178, 0, 0, 0, 1, 3)
    assert_false(s.gps_usable)
}
