#: The x500 with rendered sensors: PX4's x500 SDF as a World posed from a `Sim` each time a camera or lidar is due,
#: in a scene of ground and obstacles, carrying the sensors of gz's `x500_depth` and `x500_lidar_2d` plus an airspeed
#: tube, mounted where those models mount them. `in_flight` copies of the scene and sensors (3 by default) take frames in turn and renders are
#: submitted without waiting, so the GPU works while physics and PX4 run (gz renders on its own thread) and a frame is
#: only waited for when its copy is posed again `in_flight` frames later (or by `finish`). The flight itself (physics, IMU,
#: baro, mag, GPS, what PX4 receives) stays in `Sim`, untouched by rendering.
import std.math as math
from std.time import monotonic_ns
import .px4 as px4
import .sensors as sensors
from .phys.multibody import GEOM_BOX, GEOM_CYLINDER, GEOM_PLANE
from .phys.sdf import load_sdf
from .phys.world import World
from std.gpu import Launch
from std.isolate import Channel
import .physics as physics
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

#: One scene copy: the World posed for a frame, its sensors and the renders it has in flight.
class _Slot {
    pub let world: World
    pub let sensors: RobotSensors
    pub let rgb: Camera
    pub let depth: Camera
    pub let lidar: GpuLidar
    pub var pending: list[Launch]

    pub fn init(self) {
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
        self.pending = []
    }

    pub fn wait(self) -> void {
        for l in self.pending { l.wait() }
        self.pending = []
    }
}

#: The rendered sensors and airspeed tube of one `Sim`; `rgb`, `depth` and `lidar` are those of the latest frame
#: (reading their outputs waits for it).
pub class X500Rig {
    pub var world: World
    pub var rgb: Camera
    pub var depth: Camera
    pub var lidar: GpuLidar
    pub var frames: int
    pub var diff_pressure: float
    pub var airspeed_samples: int
    pub var render_ns: int
    pub var wait_ns: int
    var slots: list[_Slot]
    var noise: list[int]
    var next_airspeed_us: int
    var next_frame_us: float
    var rotor_angle: list[float]
    var posed_us: int

    #: Load the model twice and set up the sensors; `seed` drives the airspeed noise (its own stream, so the flight's
    #: sensor noise does not change).
    pub fn init(self, seed: int = 1, in_flight: int = 3) {
        self.slots = []
        for _k in 0..max(1, in_flight) { self.slots.push(_Slot()) }
        let s0 = self.slots[0]
        self.world = s0.world
        self.rgb = s0.rgb
        self.depth = s0.depth
        self.lidar = s0.lidar
        self.frames = 0
        self.noise = sensors.rng(seed ^ 0x5A17)
        self.diff_pressure = 0.0
        self.airspeed_samples = 0
        self.next_airspeed_us = 0
        self.next_frame_us = 0.0
        self.render_ns = 0
        self.wait_ns = 0
        self.rotor_angle = [0.0, 0.0, 0.0, 0.0]
        self.posed_us = 0
    }

    #: Wait for every render still in flight; afterwards the images and ranges of the last frames are complete.
    pub fn finish(self) -> void {
        let t0 = monotonic_ns()
        for s in self.slots { s.wait() }
        self.render_ns += monotonic_ns() - t0
    }

    #: Whether rendering works here (a Metal GPU with ray tracing).
    pub fn rendering(self) -> bool {
        return self.rgb.sensor is not null and self.lidar.lidar is not null
    }

    #: Sample whatever is due at `sim`'s time: the airspeed tube every 20 ms, and a frame of both cameras and the lidar
    #: at 30 Hz after posing the next scene copy from `sim.state`. Returns the number of rendered sensors sampled.
    pub fn update(self, sim: Sim) -> int {
        if sim.time_us >= self.next_airspeed_us {
            self.diff_pressure = sensors.airspeed_pressure(sim.state, sim.wind, self.noise)
            self.airspeed_samples += 1
            self.next_airspeed_us += AIRSPEED_PERIOD_US
        }
        if sim.time_us < self.next_frame_us { return 0 }
        self.next_frame_us += 1e6 / CAMERA_RATE
        return self.render_at(sim.time_us, sim.state)
    }

    #: Render one frame of both cameras and the lidar for the x500 state `s` (a `physics` state vector; the first
    #: `physics.S_ROTOR + 4` entries are read) at sim time `time_us`, stamped with that time. Returns 3.
    pub fn render_at(self, time_us: int, s: list[float]) -> int {
        let slot = self.slots[self.frames % self.slots.len()]
        let t0 = monotonic_ns()
        slot.wait()
        self.wait_ns += monotonic_ns() - t0
        let w = slot.world
        w.time = time_us / 1e6
        self._pose(time_us, s, w)
        w.sync()
        let sc = slot.sensors.scene ?? (throw RuntimeError("no GPU scene"))
        sc.update()
        for cam in [slot.rgb, slot.depth] {
            let c = cam.sensor ?? (throw RuntimeError("no GPU"))
            slot.pending.push(c.render(sc.scene, cam.render_pose(w), wait: false))
            cam.mark(w.time)
        }
        let l = slot.lidar.lidar ?? (throw RuntimeError("no ray tracing"))
        slot.pending.push(l.scan(sc.scene, slot.lidar.render_pose(w), wait: false))
        slot.lidar.mark(w.time)
        self.world = w
        self.rgb = slot.rgb
        self.depth = slot.depth
        self.lidar = slot.lidar
        self.frames += 1
        self.render_ns += monotonic_ns() - t0
        return 3
    }

    fn _pose(self, time_us: int, s: list[float], w: World) -> void {
        let r = sensors.rotation(s)
        let c = x500.com_height()
        w.qpos[0] = s[0] - r[2] * c
        w.qpos[1] = s[1] - r[5] * c
        w.qpos[2] = s[2] - r[8] * c
        for k in 0..4 { w.qpos[3 + k] = s[6 + k] }
        let dt = (time_us - self.posed_us) / 1e6
        self.posed_us = time_us
        let nq = w.model.nq
        for i in 0..4 {
            if 7 + i >= nq { break }
            let a = self.rotor_angle[i] + x500.ROTOR_DIR[i] * s[13 + i] / x500.SLOWDOWN * dt
            self.rotor_angle[i] = math.fmod(a, 2.0 * math.PI)
            w.qpos[7 + i] = self.rotor_angle[i]
        }
    }
}

#: Frames per pose snapshot in `render_worker`'s optional check: the depth at the image centre and the lidar's middle
#: range, read after the frame completes (only when `check` is set, since reading waits for the GPU).
fn _frame_check(rig: X500Rig) -> list[float] {
    rig.finish()
    let d = rig.depth.depth()
    let l = rig.lidar.lidar ?? (throw RuntimeError("no ray tracing"))
    return [d[DEPTH_HEIGHT // 2 * DEPTH_WIDTH + DEPTH_WIDTH // 2], l.ranges[LIDAR_SAMPLES // 2]]
}

#: The rendering side of a split run, on the main (GPU-owning) isolate with a ready `rig`: renders one frame per
#: snapshot `[time_us, state...]` received on `requests` until an empty list arrives, and returns `[frames, render s,
#: GPU wait s, receive wait s]` followed, with `check`, by each frame's `_frame_check` pair.
pub fn render_frames(rig: X500Rig, check: bool, requests: Channel[list[float]]) -> list[float] {
    var checks: list[float] = []
    var recv_ns = 0
    loop {
        let t0 = monotonic_ns()
        let req = requests.recv()
        recv_ns += monotonic_ns() - t0
        if req.len() == 0 { break }
        let _n = rig.render_at(int(req[0]), req[1:])
        if check { checks.extend(_frame_check(rig)) }
    }
    rig.finish()
    var out: list[float] = [
        float(rig.frames),
        rig.render_ns / 1e9,
        rig.wait_ns / 1e9,
        recv_ns / 1e9,
    ]
    out.extend(checks)
    return out
}

#: The simulation side of a split run, in a worker isolate (GPU calls are main-isolate only): samples the airspeed
#: tube and, on each 30 Hz frame, sends `render_frames` a snapshot of the state stamped with its sim time. Physics and
#: PX4 never wait for rendering unless `requests` is full; then the send blocks, so no frame is dropped and the frames
#: equal the synchronous rig's.
pub class FrameFeed {
    pub var frames: int
    pub var diff_pressure: float
    pub var airspeed_samples: int
    pub var send_ns: int
    var requests: Channel[list[float]]
    var noise: list[int]
    var next_airspeed_us: int
    var next_frame_us: float

    pub fn init(self, requests: Channel[list[float]], seed: int = 1) {
        self.requests = requests
        self.frames = 0
        self.diff_pressure = 0.0
        self.airspeed_samples = 0
        self.send_ns = 0
        self.noise = sensors.rng(seed ^ 0x5A17)
        self.next_airspeed_us = 0
        self.next_frame_us = 0.0
    }

    #: As `X500Rig.update`, but the frame is only sent to the rendering side.
    pub fn update(self, sim: Sim) -> int {
        if sim.time_us >= self.next_airspeed_us {
            self.diff_pressure = sensors.airspeed_pressure(sim.state, sim.wind, self.noise)
            self.airspeed_samples += 1
            self.next_airspeed_us += AIRSPEED_PERIOD_US
        }
        if sim.time_us < self.next_frame_us { return 0 }
        self.next_frame_us += 1e6 / CAMERA_RATE
        let t0 = monotonic_ns()
        let n = physics.S_ROTOR + 4
        var snap: list[float] = [float(sim.time_us)]
        for k in 0..n { snap.push(sim.state[k]) }
        self.requests.send(snap)
        self.send_ns += monotonic_ns() - t0
        self.frames += 1
        return 3
    }

    #: Tell the rendering side no more frames follow.
    pub fn finish(self) -> void { self.requests.send([]) }
}
