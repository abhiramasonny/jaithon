#: PX4's src/lib/geo in float64: great-circle distance and bearing, waypoint projection and the azimuthal
#: equidistant map projection, with C's NaN propagation.
import std.math as math
import .ieee as ie

#: CONSTANTS_RADIUS_OF_EARTH (m).
pub const RADIUS_OF_EARTH: float = 6371000.0
const DEG_TO_RAD: float = 0.017453292519943295
const RAD_TO_DEG: float = 57.29577951308232
const PI: float = 3.141592653589793

#: Degrees to radians.
pub fn radians(deg: float) -> float { return deg * DEG_TO_RAD }

#: `fabs` with C's NaN semantics (std.math.fabs raises on NaN when interpreted).
pub fn fabs(x: float) -> float { return if ie.lt(x, 0.0) { -x } else { x } }

#: `asin`, NaN outside [-1, 1] or for NaN as in C.
pub fn asin(x: float) -> float {
    if ie.ge(x, -1.0) and ie.le(x, 1.0) { return math.asin(x) }
    return math.NAN
}

#: `acos`, NaN outside [-1, 1] or for NaN as in C.
pub fn acos(x: float) -> float {
    if ie.ge(x, -1.0) and ie.le(x, 1.0) { return math.acos(x) }
    return math.NAN
}

#: Radians to degrees.
pub fn degrees(rad: float) -> float { return rad * RAD_TO_DEG }

#: matrix::wrap: `x` wrapped into [low, high), NaN stays NaN.
pub fn wrap(x: float, low: float, high: float) -> float {
    if ie.le(low, x) and ie.lt(x, high) { return x }
    let range = high - low
    return x - range * math.floor((x - low) * (1.0 / range))
}

#: matrix::wrap_pi: [-pi, pi).
pub fn wrap_pi(x: float) -> float { return wrap(x, -PI, PI) }

#: matrix::wrap_2pi: [0, 2 pi).
pub fn wrap_2pi(x: float) -> float { return wrap(x, 0.0, 2.0 * PI) }

#: Haversine distance (m) between two positions in degrees.
pub fn get_distance_to_next_waypoint(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> float {
    let lat_now_rad = radians(lat_now)
    let lat_next_rad = radians(lat_next)
    let d_lat = lat_next_rad - lat_now_rad
    let d_lon = radians(lon_next) - radians(lon_now)
    let s_lat = math.sin(d_lat / 2.0)
    let s_lon = math.sin(d_lon / 2.0)
    let a = s_lat * s_lat + s_lon * s_lon * math.cos(lat_now_rad) * math.cos(lat_next_rad)
    let c = math.atan2(ie.sqrt(a), ie.sqrt(1.0 - a))
    return RADIUS_OF_EARTH * 2.0 * c
}

#: Initial great-circle bearing (rad, wrapped to [-pi, pi)) from now to next.
pub fn get_bearing_to_next_waypoint(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> float {
    let lat_now_rad = radians(lat_now)
    let lat_next_rad = radians(lat_next)
    let cos_lat_next = math.cos(lat_next_rad)
    let d_lon = radians(lon_next - lon_now)
    let y = math.sin(d_lon) * cos_lat_next
    let x = math.cos(lat_now_rad) * math.sin(lat_next_rad) -
        math.sin(lat_now_rad) * cos_lat_next * math.cos(d_lon)
    return wrap_pi(math.atan2(y, x))
}

#: The position `dist` metres from the start along `bearing` (rad), as `(lat, lon)` in degrees.
pub fn waypoint_from_heading_and_distance(
    lat_start: float,
    lon_start: float,
    bearing: float,
    dist: float
) -> tuple[float, float] {
    let b = wrap_2pi(bearing)
    let ratio = dist / RADIUS_OF_EARTH
    let lat_start_rad = radians(lat_start)
    let lon_start_rad = radians(lon_start)
    let lat_t = asin(
        math.sin(lat_start_rad) * math.cos(ratio) +
            math.cos(lat_start_rad) * math.sin(ratio) * math.cos(b)
    )
    let lon_t = lon_start_rad +
        math.atan2(math.sin(b) * math.sin(ratio) * math.cos(lat_start_rad), math.cos(ratio) - math.sin(lat_start_rad) * math.sin(lat_t))
    return (degrees(lat_t), degrees(lon_t))
}

#: North and east components (m) of the great-circle vector from now to next.
pub fn get_vector_to_next_waypoint(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> tuple[float, float] {
    let lat_now_rad = radians(lat_now)
    let lat_next_rad = radians(lat_next)
    let d_lon = radians(lon_next) - radians(lon_now)
    let v_n = RADIUS_OF_EARTH *
        (math.cos(lat_now_rad) * math.sin(lat_next_rad) - math.sin(lat_now_rad) * math.cos(lat_next_rad) * math.cos(d_lon))
    let v_e = RADIUS_OF_EARTH * math.sin(d_lon) * math.cos(lat_next_rad)
    return (v_n, v_e)
}

#: Flat-earth north and east components (m) from now to next.
pub fn get_vector_to_next_waypoint_fast(
    lat_now: float,
    lon_now: float,
    lat_next: float,
    lon_next: float
) -> tuple[float, float] {
    let lat_now_rad = radians(lat_now)
    let d_lat = radians(lat_next) - lat_now_rad
    let d_lon = radians(lon_next) - radians(lon_now)
    return (RADIUS_OF_EARTH * d_lat, RADIUS_OF_EARTH * d_lon * math.cos(lat_now_rad))
}

#: The position `(v_n, v_e)` metres from now on a flat earth, as `(lat, lon)` in degrees.
pub fn add_vector_to_global_position(
    lat_now: float,
    lon_now: float,
    v_n: float,
    v_e: float
) -> tuple[float, float] {
    let lat_now_rad = radians(lat_now)
    let lon_now_rad = radians(lon_now)
    return (
        degrees(lat_now_rad + v_n / RADIUS_OF_EARTH),
        degrees(lon_now_rad + v_e / (RADIUS_OF_EARTH * math.cos(lat_now_rad)))
    )
}

#: 3D distance between two global positions as `(dist, dist_xy, dist_z)` (PX4's out-parameters are absolute).
pub fn get_distance_to_point_global_wgs84(
    lat_now: float,
    lon_now: float,
    alt_now: float,
    lat_next: float,
    lon_next: float,
    alt_next: float
) -> tuple[float, float, float] {
    let cur_x = radians(lat_next)
    let cur_y = radians(lon_next)
    let x_rad = radians(lat_now)
    let y_rad = radians(lon_now)
    let d_lat = x_rad - cur_x
    let d_lon = y_rad - cur_y
    let s_lat = math.sin(d_lat / 2.0)
    let s_lon = math.sin(d_lon / 2.0)
    let a = s_lat * s_lat + s_lon * s_lon * math.cos(cur_x) * math.cos(x_rad)
    let c = 2.0 * math.atan2(ie.sqrt(a), ie.sqrt(1.0 - a))
    let dxy = RADIUS_OF_EARTH * c
    let dz = alt_now - alt_next
    return (ie.sqrt(dxy * dxy + dz * dz), fabs(dxy), fabs(dz))
}

#: MapProjection: azimuthal equidistant projection about a reference (north `x`, east `y`, metres).
pub class MapProjection {
    pub var ref_timestamp: int
    pub var ref_lat: float
    pub var ref_lon: float
    pub var ref_sin_lat: float
    pub var ref_cos_lat: float
    pub var initialized: bool

    pub fn init(self) {
        self.ref_timestamp = 0
        self.ref_lat = 0.0
        self.ref_lon = 0.0
        self.ref_sin_lat = 0.0
        self.ref_cos_lat = 0.0
        self.initialized = false
    }

    #: Set the reference to `(lat_0, lon_0)` degrees.
    pub fn init_reference(self, lat_0: float, lon_0: float, timestamp: int = 0) -> void {
        self.ref_timestamp = timestamp
        self.ref_lat = radians(lat_0)
        self.ref_lon = radians(lon_0)
        self.ref_sin_lat = math.sin(self.ref_lat)
        self.ref_cos_lat = math.cos(self.ref_lat)
        self.initialized = true
    }

    #: `(x, y)` of `(lat, lon)` degrees.
    pub fn project(self, lat: float, lon: float) -> tuple[float, float] {
        let lat_rad = radians(lat)
        let lon_rad = radians(lon)
        let sin_lat = math.sin(lat_rad)
        let cos_lat = math.cos(lat_rad)
        let cos_d_lon = math.cos(lon_rad - self.ref_lon)
        let arg = ie.constrain(
            self.ref_sin_lat * sin_lat + self.ref_cos_lat * cos_lat * cos_d_lon,
            -1.0,
            1.0
        )
        let c = acos(arg)
        var k = 1.0
        if ie.gt(fabs(c), 0.0) { k = c / math.sin(c) }
        let x = k *
            (self.ref_cos_lat * sin_lat - self.ref_sin_lat * cos_lat * cos_d_lon) *
            RADIUS_OF_EARTH
        let y = k * cos_lat * math.sin(lon_rad - self.ref_lon) * RADIUS_OF_EARTH
        return (x, y)
    }

    #: `(lat, lon)` degrees of `(x, y)`.
    pub fn reproject(self, x: float, y: float) -> tuple[float, float] {
        let x_rad = x / RADIUS_OF_EARTH
        let y_rad = y / RADIUS_OF_EARTH
        let c = ie.sqrt(x_rad * x_rad + y_rad * y_rad)
        if ie.gt(fabs(c), 0.0) {
            let sin_c = math.sin(c)
            let cos_c = math.cos(c)
            let lat_rad = asin(cos_c * self.ref_sin_lat + x_rad * sin_c * self.ref_cos_lat / c)
            let lon_rad = self.ref_lon +
                math.atan2(y_rad * sin_c, c * self.ref_cos_lat * cos_c - x_rad * self.ref_sin_lat * sin_c)
            return (degrees(lat_rad), degrees(lon_rad))
        }
        return (degrees(self.ref_lat), degrees(self.ref_lon))
    }
}
