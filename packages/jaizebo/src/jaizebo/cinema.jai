#: Camera rigs for demo recordings: a smoothed chase camera behind a moving subject, an orbit, and a fixed tripod
#: that pans and zooms to keep its subject framed. Each returns a std.render `Camera` per frame.
import std.math as math
from std.linalg import vec3
from std.render import Camera, look_at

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

#: Follows a subject from behind and above its heading (or its velocity when moving), with exponential smoothing.
pub class ChaseCam {
    pub var distance: float
    pub var height: float
    pub var side: float
    pub var fov_y: float
    pub var rate: float
    pub var look_rate: float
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
        return Camera(look_at(self._eye, self._look), fov_y: self.fov_y, near: 0.08, far: 1500.0)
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

#: A fixed camera that pans smoothly after its subject and zooms so the subject keeps `size` meters of frame height.
pub class Tripod {
    pub var eye: vec3
    pub var size: float
    pub var rate: float
    pub var min_fov: float
    pub var max_fov: float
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
        return Camera(look_at(self.eye, self._look), fov_y: self._fov, near: 0.08, far: 1500.0)
    }
}
