#: Sensor models against the gz reference numbers: ISA pressure, update schedules, WGS84 geodesy,
#: magnetometer frame conversion and the seeded Gaussian generator.
import std.math as math
import jaizebo.physics as ph
import jaizebo.sensors as sensors
from jaizebo.sensors import Schedule
from jaizebo.sim import Sim
from std.test import assert_eq, assert_near, assert_true

fn test_pressure_matches_gz_air_pressure() -> void {
    assert_near(sensors.pressure(0.0), 101325.0, 0.01)
    assert_near(sensors.pressure(0.24), 101322.12, 0.01)
    assert_near(sensors.pressure(10.0), 101204.93, 0.01)
    assert_near(sensors.pressure(100.0), 100129.46, 0.01)
}

fn _fires(period_ms: int, until_ms: int) -> list[int] {
    let c = Schedule(period_ms)
    let out: list[int] = []
    var t = 4000
    while t <= until_ms * 1000 {
        if c.due(t) { out.push(t // 1000) }
        t += 4000
    }
    return out
}

fn test_schedules_follow_gz_sensors() -> void {
    assert_eq(_fires(10, 60), [4, 12, 20, 32, 40, 52, 60])
    assert_eq(_fires(20, 60), [4, 20, 40, 60])
    assert_eq(_fires(33, 170), [4, 36, 68, 100, 132, 168])
}

fn test_geodesy_round_trips_through_wgs84() -> void {
    let home = sensors.geodetic(0.0, 0.0, 0.0)
    assert_near(home[0], sensors.HOME_LAT, 1e-10)
    assert_near(home[1], sensors.HOME_LON, 1e-10)
    assert_near(home[2], sensors.HOME_ALT, 1e-6)
    let north = sensors.geodetic(0.0, 100.0, 0.0)
    assert_near((north[0] - sensors.HOME_LAT) * 111194.9, 100.0, 0.5)
    let east = sensors.geodetic(100.0, 0.0, 10.0)
    assert_near(
        (east[1] - sensors.HOME_LON) * 111194.9 * math.cos(math.radians(sensors.HOME_LAT)),
        100.0,
        0.5
    )
    assert_near(east[2], sensors.HOME_ALT + 10.0, 0.01)
}

fn test_gaussian_is_seeded_and_standard() -> void {
    let a = sensors.rng(42)
    let b = sensors.rng(42)
    var sum = 0.0
    var sq = 0.0
    let n = 40000
    for _k in 0..n {
        let x = sensors.gaussian(a)
        assert_eq(x, sensors.gaussian(b))
        sum += x
        sq += x * x
    }
    let mean = sum / float(n)
    assert_near(mean, 0.0, 0.02)
    assert_near(math.sqrt(sq / float(n) - mean * mean), 1.0, 0.02)
}

fn test_level_vehicle_facing_east_reads_frd_sensors() -> void {
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let r = sensors.rng(1)
    let m = sensors.mag(s, r)
    assert_near(m[0], 0.00968, 0.01)
    assert_near(m[1], -0.21614, 0.01)
    assert_near(m[2], 0.4293, 0.01)
    let out: list[float] = [0.0] * 6
    sensors.imu(s, r, out)
    assert_near(out[2], -9.8, 0.05)
    assert_near(out[0], 0.0, 0.05)
}

fn test_sim_sends_sensor_bits_on_schedule() -> void {
    let sim = Sim(3)
    sim.step()
    let first = sim.messages()
    assert_eq(first.len(), 3)
    sim.step()
    assert_eq(sim.messages().len(), 2)
    assert_true(sim.time_us == 8000)
}
