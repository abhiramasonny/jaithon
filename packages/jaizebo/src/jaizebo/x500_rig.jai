#: The x500 with rendered sensors: PX4's x500 SDF as a World posed from a `Sim` each time a camera or lidar is due,
#: in a scene of ground and obstacles, carrying the sensors of gz's `x500_depth` and `x500_lidar_2d` plus an airspeed
#: tube, mounted where those models mount them. Renders are submitted without waiting and completed before the scene
#: is next posed (or by `finish`), so the GPU works while physics and PX4 run, as gz renders on its own thread. The flight itself (physics, IMU, baro, mag, GPS, what PX4 receives) stays in `Sim`, untouched by rendering.
import std.math as math
from std.time import monotonic_ns
import .px4 as px4
import .sensors as sensors
from .phys.multibody import GEOM_BOX, GEOM_CYLINDER, GEOM_PLANE
from .phys.sdf import load_sdf
from .phys.world import World
from std.gpu import Launch
from .robot_sensors import Camera, GpuLidar, RobotSensors
from .sim import Sim
import .x500 as x500

#: OakD-Lite on `x500_depth`: IMX214 RGB 1920x1080 and OV7251 stereo depth 640x480, both 30 Hz.
pub const RGB_WIDTH: int = 1920
pub const RGB_HEIGHT: int = 1080
pub const RGB_HFOV: float = 1.204
pub const DEPTH_WIDTH: int = 640
pub const DEPTH_HEIGHT: int = 480
pub const DEPTH_HFOV: float = 1.274
pub const CAMERA_RATE: float = 30.0
#: `lidar_2d_v2` on `x500_lidar_2d`: 1080 samples over 270 degrees, 0.1 to 30 m, 30 Hz.
pub const LIDAR_SAMPLES: int = 1080
pub const LIDAR_RATE: float = 30.0
pub const AIRSPEED_PERIOD_US: int = 20000

#: A World mirroring one `Sim` for rendering, and the rendered and extra sensors on it.
pub class X500Rig {
    pub let world: World
    pub let sensors: RobotSensors
    pub let rgb: Camera
    pub let depth: Camera
    pub let lidar: GpuLidar
    pub var diff_pressure: float
    pub var airspeed_samples: int
    pub var render_ns: int
    var noise: list[int]
    var next_airspeed_us: int
    var rotor_angle: list[float]
    var posed_us: int
    var pending: list[Launch]

    #: Load the model and set up the sensors; `seed` drives the airspeed noise (its own stream, so the flight's
    #: sensor noise does not change).
    pub fn init(self, seed: int = 1) {
        let b = load_sdf(f"{px4.root()}/Tools/simulation/gz/models/x500/model.sdf")
        b.gravity = [0.0, 0.0, 0.0]
        let floor = b.add_geom("ground", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
        floor.contype = 0
        floor.conaffinity = 0
        floor.rgba = [0.45, 0.5, 0.42, 1.0]
        for k in 0..12 {
            let a = 2.0 * math.PI * k / 12.0
            let r = 6.0 + 2.0 * (k % 3)
            let ob = b.add_body(
                f"obstacle{k}",
                0,
                [r * math.cos(a), r * math.sin(a), 2.0],
                [1.0, 0.0, 0.0, 0.0]
            )
            let g = if k % 2 == 0 {
                b.add_geom(f"block{k}", ob, GEOM_BOX, [0.5, 0.5, 2.0])
            } else {
                b.add_geom(f"pillar{k}", ob, GEOM_CYLINDER, [0.3, 2.0])
            }
            g.contype = 0
            g.conaffinity = 0
            g.rgba = [0.6, 0.35 + 0.05 * (k % 4), 0.3, 1.0]
        }
        self.world = World(b.build())
        let base = self.world.model.body_id("base_link")
        self.sensors = RobotSensors(self.world)
        let ahead = [1.0, 0.0, 0.0, 0.0]
        self.rgb = self.sensors.camera(
            "rgb",
            base,
            [0.12, 0.03, 0.242],
            ahead,
            width: RGB_WIDTH,
            height: RGB_HEIGHT,
            hfov: RGB_HFOV,
            rate: CAMERA_RATE
        )
        self.depth = self.sensors.camera(
            "depth",
            base,
            [0.12, 0.03, 0.242],
            ahead,
            width: DEPTH_WIDTH,
            height: DEPTH_HEIGHT,
            hfov: DEPTH_HFOV,
            rgb: false,
            depth: true,
            rate: CAMERA_RATE
        )
        self.lidar = self.sensors.lidar(
            "lidar",
            base,
            [0.12, 0.0, 0.26],
            samples: LIDAR_SAMPLES,
            h_min: -0.75 * math.PI,
            h_max: 0.75 * math.PI,
            range_min: 0.1,
            range_max: 30.0,
            rate: LIDAR_RATE
        )
        self.noise = sensors.rng(seed ^ 0x5A17)
        self.diff_pressure = 0.0
        self.airspeed_samples = 0
        self.next_airspeed_us = 0
        self.render_ns = 0
        self.rotor_angle = [0.0, 0.0, 0.0, 0.0]
        self.posed_us = 0
        self.pending = []
    }

    #: Wait for every render still in flight; afterwards the images and ranges of the last samples are complete.
    pub fn finish(self) -> void {
        let t0 = monotonic_ns()
        for l in self.pending { l.wait() }
        self.pending = []
        self.render_ns += monotonic_ns() - t0
    }

    #: Whether rendering works here (a Metal GPU with ray tracing).
    pub fn rendering(self) -> bool {
        return self.rgb.sensor is not null and self.lidar.lidar is not null
    }

    #: Sample whatever is due at `sim`'s time: the airspeed tube every 20 ms, and the cameras and lidar on their
    #: rates after posing the World from `sim.state`. Returns the number of rendered sensors sampled.
    pub fn update(self, sim: Sim) -> int {
        if sim.time_us >= self.next_airspeed_us {
            self.diff_pressure = sensors.airspeed_pressure(sim.state, sim.wind, self.noise)
            self.airspeed_samples += 1
            self.next_airspeed_us += AIRSPEED_PERIOD_US
        }
        let w = self.world
        w.time = sim.time_us / 1e6
        var due = false
        for s in self.sensors.sensors {
            if s.due(w.time) { due = true }
        }
        if not due { return 0 }
        self.finish()
        let t0 = monotonic_ns()
        self._pose(sim)
        w.sync()
        let sc = self.sensors.scene ?? (throw RuntimeError("no GPU scene"))
        sc.update()
        var done = 0
        for cam in [self.rgb, self.depth] {
            if not cam.due(w.time) { continue }
            let c = cam.sensor ?? (throw RuntimeError("no GPU"))
            self.pending.push(c.render(sc.scene, cam.render_pose(w), wait: false))
            cam.mark(w.time)
            done += 1
        }
        if self.lidar.due(w.time) {
            let l = self.lidar.lidar ?? (throw RuntimeError("no ray tracing"))
            self.pending.push(l.scan(sc.scene, self.lidar.render_pose(w), wait: false))
            self.lidar.mark(w.time)
            done += 1
        }
        self.render_ns += monotonic_ns() - t0
        return done
    }

    fn _pose(self, sim: Sim) -> void {
        let s = sim.state
        let w = self.world
        let r = sensors.rotation(s)
        let c = x500.com_height()
        w.qpos[0] = s[0] - r[2] * c
        w.qpos[1] = s[1] - r[5] * c
        w.qpos[2] = s[2] - r[8] * c
        for k in 0..4 { w.qpos[3 + k] = s[6 + k] }
        let dt = (sim.time_us - self.posed_us) / 1e6
        self.posed_us = sim.time_us
        let nq = w.model.nq
        for i in 0..4 {
            if 7 + i >= nq { break }
            let a = self.rotor_angle[i] + x500.ROTOR_DIR[i] * s[13 + i] / x500.SLOWDOWN * dt
            self.rotor_angle[i] = math.fmod(a, 2.0 * math.PI)
            w.qpos[7 + i] = self.rotor_angle[i]
        }
    }
}
