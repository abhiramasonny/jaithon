#: Camera rigs for demo recordings: a smoothed chase camera behind a moving subject, an orbit, and a fixed tripod
#: that pans and zooms to keep its subject framed. Each returns a std.render `Camera` per frame.
import std.math as math
from std.linalg import quat, transform, vec3
from std.render import Camera, RenderSettings, TONEMAP_ACES, look_at

#: The look the demos record with: the renderer's photoreal settings with ACES tone mapping (more contrast and
#: saturation than AgX for a sunlit outdoor scene) and a third of a stop under.
pub fn demo_settings() -> RenderSettings {
    let s = RenderSettings()
    s.tonemap = TONEMAP_ACES
    s.exposure_compensation = -0.3
    return s
}

#: The point to aim at from `eye` so that `subject` lands `thirds` of the half-width right of center (negative
#: is left; -1/3 puts it on the left third line) for a 16:9 frame with vertical field of view `fov_y`.
pub fn framed(eye: vec3, subject: vec3, fov_y: float, thirds: float) -> vec3 {
    if thirds == 0.0 { return subject }
    let d = subject - eye
    let dist = d.length()
    let right = d.cross(vec3(0.0, 0.0, 1.0)).normalized()
    let half = math.tan(fov_y / 2.0) * 16.0 / 9.0
    return subject - right * (thirds * half * dist)
}

#: Where `point` lands in a 16:9 frame from `cam`, as `[x, y]` in -1 to 1 (center 0, right and up positive), or
#: null when it is behind the camera.
pub fn screen_position(cam: Camera, point: vec3) -> list[float]? {
    let local = cam.pose.inverse().apply(point)
    if local.x <= 0.0 { return null }
    let half_h = math.tan(cam.fov_y / 2.0)
    let half_w = half_h * 16.0 / 9.0
    return [-local.y / local.x / half_w, local.z / local.x / half_h]
}

#: Ease between two cameras: positions and fields of view interpolated, orientations by normalized quaternion
#: interpolation, with a smoothstep on `s` (0 gives `a`, 1 gives `b`).
pub fn blend(a: Camera, b: Camera, s: float) -> Camera {
    let u0 = min(1.0, max(0.0, s))
    let u = u0 * u0 * (3.0 - 2.0 * u0)
    if u <= 0.0 { return a }
    if u >= 1.0 { return b }
    let qa = a.pose.q
    var qb = b.pose.q
    let dot = qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w
    let sign = if dot < 0.0 { -1.0 } else { 1.0 }
    let q = quat(qa.x + (sign * qb.x - qa.x) * u, qa.y + (sign * qb.y - qa.y) * u, qa.z + (sign * qb.z - qa.z) * u, qa.w + (sign * qb.w - qa.w) * u).normalized()
    let p = a.pose.p + (b.pose.p - a.pose.p) * u
    return Camera(
        transform(q, p),
        fov_y: a.fov_y + (b.fov_y - a.fov_y) * u,
        near: a.near,
        far: a.far
    )
}

fn _damp(current: vec3, target: vec3, rate: float, dt: float) -> vec3 {
    let k = 1.0 - math.exp(-rate * dt)
    return current + (target - current) * k
}

fn _angle_damp(current: float, target: float, rate: float, dt: float) -> float {
    var d = target - current
    while d > math.PI { d -= 2.0 * math.PI }
    while d < -math.PI { d += 2.0 * math.PI }
    return current + d * (1.0 - math.exp(-rate * dt))
}

#: Follows a subject from behind and above its heading (or its velocity when moving), with exponential smoothing;
#: `thirds` places the subject off center and `focus` is its distance (for depth of field).
pub class ChaseCam {
    pub var distance: float
    pub var height: float
    pub var side: float
    pub var fov_y: float
    pub var rate: float
    pub var look_rate: float
    pub var thirds: float
    pub var focus: float
    var _eye: vec3
    var _look: vec3
    var _yaw: float
    var _started: bool

    #: A chase camera `distance` behind and `height` above, `side` meters to the right.
    pub fn init(
        self,
        distance: float = 3.2,
        height: float = 1.2,
        side: float = 0.6,
        fov_y: float = 0.75,
        rate: float = 1.6,
        look_rate: float = 4.0
    ) {
        self.distance = distance
        self.height = height
        self.side = side
        self.fov_y = fov_y
        self.rate = rate
        self.look_rate = look_rate
        self.thirds = 0.0
        self.focus = distance
        self._eye = vec3()
        self._look = vec3()
        self._yaw = 0.0
        self._started = false
    }

    #: The camera for a subject at `pos` heading `yaw` (radians, world Z up) moving at `vel`, `dt` after the last.
    pub fn update(self, pos: vec3, yaw: float, vel: vec3, dt: float) -> Camera {
        let speed = (vel.x * vel.x + vel.y * vel.y) ** 0.5
        let course = if speed > 0.8 { math.atan2(vel.y, vel.x) } else { yaw }
        if not self._started {
            self._yaw = course
        } else {
            self._yaw = _angle_damp(self._yaw, course, self.rate * 0.6, dt)
        }
        let c = math.cos(self._yaw)
        let s = math.sin(self._yaw)
        let want = pos +
            vec3(-c * self.distance + s * self.side, -s * self.distance - c * self.side, self.height)
        let look = pos + vec3(c * 0.6, s * 0.6, 0.1)
        if not self._started {
            self._eye = want
            self._look = look
            self._started = true
        } else {
            self._eye = _damp(self._eye, want, self.rate, dt)
            self._look = _damp(self._look, look, self.look_rate, dt)
        }
        if self._eye.z < 0.25 { self._eye = vec3(self._eye.x, self._eye.y, 0.25) }
        self.focus = (pos - self._eye).length()
        return Camera(
            look_at(self._eye, framed(self._eye, self._look, self.fov_y, self.thirds)),
            fov_y: self.fov_y,
            near: 0.08,
            far: 1500.0
        )
    }
}

#: Circles `center` at `radius` and `height`, `rate` radians per second, starting at `phase`.
pub class OrbitRig {
    pub var center: vec3
    pub var radius: float
    pub var height: float
    pub var rate: float
    pub var phase: float
    pub var fov_y: float

    #: An orbit around `center`.
    pub fn init(
        self,
        center: vec3,
        radius: float,
        height: float,
        rate: float = 0.15,
        phase: float = 0.0,
        fov_y: float = 0.7
    ) {
        self.center = center
        self.radius = radius
        self.height = height
        self.rate = rate
        self.phase = phase
        self.fov_y = fov_y
    }

    #: The camera at time `t` seconds, looking at `center` (or `look` when given).
    pub fn at(self, t: float, look: vec3? = null) -> Camera {
        let a = self.phase + self.rate * t
        let eye = self.center +
            vec3(self.radius * math.cos(a), self.radius * math.sin(a), self.height)
        return Camera(look_at(eye, look ?? self.center), fov_y: self.fov_y, near: 0.08, far: 1500.0)
    }
}

#: A fixed camera that pans smoothly after its subject and zooms so the subject keeps `size` meters of frame height;
#: `thirds` places the subject off center and `focus` is its distance (for depth of field).
pub class Tripod {
    pub var eye: vec3
    pub var size: float
    pub var rate: float
    pub var min_fov: float
    pub var max_fov: float
    pub var thirds: float
    pub var focus: float
    var _look: vec3
    var _fov: float
    var _started: bool

    #: A tripod at `eye` framing `size` meters of its subject.
    pub fn init(
        self,
        eye: vec3,
        size: float = 2.5,
        rate: float = 2.5,
        min_fov: float = 0.08,
        max_fov: float = 0.9
    ) {
        self.eye = eye
        self.size = size
        self.rate = rate
        self.min_fov = min_fov
        self.max_fov = max_fov
        self.thirds = 0.0
        self.focus = 1.0
        self._look = vec3()
        self._fov = max_fov
        self._started = false
    }

    #: The camera aimed at `subject`, `dt` after the last.
    pub fn update(self, subject: vec3, dt: float) -> Camera {
        let dist = (subject - self.eye).length()
        let want = min(self.max_fov, max(self.min_fov, 2.0 * math.atan2(self.size / 2.0, dist)))
        if not self._started {
            self._look = subject
            self._fov = want
            self._started = true
        } else {
            self._look = _damp(self._look, subject, self.rate, dt)
            self._fov = self._fov + (want - self._fov) * (1.0 - math.exp(-self.rate * 0.5 * dt))
        }
        self.focus = dist
        return Camera(
            look_at(self.eye, framed(self.eye, self._look, self._fov, self.thirds)),
            fov_y: self._fov,
            near: 0.08,
            far: 1500.0
        )
    }
}
