#: JaiPX4 geo: PX4's `lib/geo` azimuthal equidistant `MapProjection` and the great-circle helpers,
#: in float64 where PX4 computes in double and rounded to float32 where PX4 returns float.
from std.linalg import f32
from std.math import fabs, floor, sqrt, sin, cos, asin, acos, atan2
from jaipx4.outer import atan2f, wrap_pi

const DEG2RAD: float = 0.017453292519943295
const RAD2DEG: float = 57.29577951308232
const EARTH_RADIUS: float = 6371000.0

#: MapProjection slots in a `list[float]`: reference latitude and longitude (radians), their sine
#: and cosine.
pub const MP_LAT: int = 0
pub const MP_LON: int = 1
pub const MP_SIN_LAT: int = 2
pub const MP_COS_LAT: int = 3
pub const MP_SIZE: int = 4

@ieee
fn _dnan() -> float {
    let inf: float = 1e308 * 10.0
    return inf - inf
}

@ieee
fn _dasin(x: float) -> float {
    if x != x or x > 1.0 or x < -1.0 { return _dnan() }
    return asin(x)
}

@ieee
fn _dacos(x: float) -> float {
    if x != x or x > 1.0 or x < -1.0 { return _dnan() }
    return acos(x)
}

#: `MapProjection::initReference` at `lat_0`, `lon_0` (degrees) into slots `o` of `d`.
@ieee
pub fn map_init(d: list[float], o: int, lat_0: float, lon_0: float) -> void {
    let lat: float = lat_0 * DEG2RAD
    let lon: float = lon_0 * DEG2RAD
    d[o + MP_LAT] = lat
    d[o + MP_LON] = lon
    d[o + MP_SIN_LAT] = sin(lat)
    d[o + MP_COS_LAT] = cos(lat)
}

#: `MapProjection::project`: north and east metres of `lat`, `lon` into `out[at]`, `out[at + 1]`.
@ieee
pub fn map_project(
    d: list[float],
    o: int,
    lat: float,
    lon: float,
    out: list[f32],
    at: int
) -> void {
    let rlon: float = d[o + MP_LON]
    let rs: float = d[o + MP_SIN_LAT]
    let rc: float = d[o + MP_COS_LAT]
    let lat_rad: float = lat * DEG2RAD
    let lon_rad: float = lon * DEG2RAD
    let sin_lat: float = sin(lat_rad)
    let cos_lat: float = cos(lat_rad)
    let cos_d_lon: float = cos(lon_rad - rlon)
    var arg: float = rs * sin_lat + rc * cos_lat * cos_d_lon
    if arg < -1.0 {
        arg = -1.0
    } elif arg > 1.0 {
        arg = 1.0
    }
    let c: float = _dacos(arg)
    var k: float = 1.0
    if fabs(c) > 0.0 { k = c / sin(c) }
    let x: f32 = k * (rc * sin_lat - rs * cos_lat * cos_d_lon) * EARTH_RADIUS
    let y: f32 = k * cos_lat * sin(lon_rad - rlon) * EARTH_RADIUS
    out[at] = x
    out[at + 1] = y
}

#: `MapProjection::reproject`: latitude and longitude (degrees) of local `x`, `y` into `out[at]`,
#: `out[at + 1]`.
@ieee
pub fn map_reproject(d: list[float], o: int, x: f32, y: f32, out: list[float], at: int) -> void {
    let rlat: float = d[o + MP_LAT]
    let rlon: float = d[o + MP_LON]
    let rs: float = d[o + MP_SIN_LAT]
    let rc: float = d[o + MP_COS_LAT]
    let xd: float = x
    let yd: float = y
    let x_rad: float = xd / EARTH_RADIUS
    let y_rad: float = yd / EARTH_RADIUS
    let c: float = sqrt(x_rad * x_rad + y_rad * y_rad)
    if fabs(c) > 0.0 {
        let sin_c: float = sin(c)
        let cos_c: float = cos(c)
        let lat_rad: float = _dasin(cos_c * rs + x_rad * sin_c * rc / c)
        let lon_rad: float = rlon + atan2(y_rad * sin_c, c * rc * cos_c - x_rad * rs * sin_c)
        out[at] = lat_rad * RAD2DEG
        out[at + 1] = lon_rad * RAD2DEG
    } else {
        out[at] = rlat * RAD2DEG
        out[at + 1] = rlon * RAD2DEG
    }
}

@ieee
fn _wrap_2pi(x: f32) -> f32 {
    let high: f32 = 6.283185307179586
    let low: f32 = 0.0
    if low <= x and x < high { return x }
    let range: f32 = high - low
    let inv: f32 = 1.0 / range
    let turns: f32 = floor((x - low) * inv)
    return x - range * turns
}

#: PX4 `waypoint_from_heading_and_distance`: the point `dist` metres from `lat_start`, `lon_start`
#: along `bearing` (radians), into `out[at]`, `out[at + 1]` (degrees).
@ieee
pub fn waypoint_from_heading_and_distance(
    lat_start: float,
    lon_start: float,
    bearing_in: f32,
    dist: f32,
    out: list[float],
    at: int
) -> void {
    let bearing = _wrap_2pi(bearing_in)
    let b: float = bearing
    let distd: float = dist
    let ratio: float = distd / EARTH_RADIUS
    let lat_rad: float = lat_start * DEG2RAD
    let lon_rad: float = lon_start * DEG2RAD
    let lat_t: float = _dasin(sin(lat_rad) * cos(ratio) + cos(lat_rad) * sin(ratio) * cos(b))
    let lon_t: float = lon_rad +
        atan2(sin(b) * sin(ratio) * cos(lat_rad), cos(ratio) - sin(lat_rad) * sin(lat_t))
    out[at] = lat_t * RAD2DEG
    out[at + 1] = lon_t * RAD2DEG
}

#: PX4 `get_bearing_to_next_waypoint` (radians, wrapped to [-pi, pi)).
@ieee
pub fn bearing_to_next_waypoint(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> f32 {
    let lat_now_rad: float = lat_now * DEG2RAD
    let lat_next_rad: float = lat_next * DEG2RAD
    let cos_lat_next: float = cos(lat_next_rad)
    let d_lon: float = (lon_next - lon_now) * DEG2RAD
    let y: f32 = sin(d_lon) * cos_lat_next
    let x: f32 = cos(lat_now_rad) * sin(lat_next_rad) - sin(lat_now_rad) * cos_lat_next * cos(d_lon)
    return wrap_pi(atan2f(y, x))
}

#: PX4 `get_distance_to_next_waypoint` (metres, haversine).
@ieee
pub fn distance_to_next_waypoint(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> f32 {
    let lat_now_rad: float = lat_now * DEG2RAD
    let lat_next_rad: float = lat_next * DEG2RAD
    let d_lat: float = lat_next_rad - lat_now_rad
    let d_lon: float = lon_next * DEG2RAD - lon_now * DEG2RAD
    let s_lat: float = sin(d_lat / 2.0)
    let s_lon: float = sin(d_lon / 2.0)
    let a: float = s_lat * s_lat + s_lon * s_lon * cos(lat_now_rad) * cos(lat_next_rad)
    let c: float = atan2(sqrt(a), sqrt(1.0 - a))
    let r: f32 = EARTH_RADIUS * 2.0 * c
    return r
}
