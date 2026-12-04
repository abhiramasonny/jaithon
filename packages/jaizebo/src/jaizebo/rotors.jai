#: Spinning propellers: rotor hinge angles integrated from simulated motor speeds (render with motion samples, as
#: `record_scene(motion_samples: ...)` does, for true shutter blur), plus the faint disc a spinning prop shows.
import std.math as math
from std.render import Material, Mesh, Node, cylinder
from std.render.data import mul16
from .phys.world import World
from .scene_sync import SceneSync

#: Blade arc per frame (radians) below which no disc is drawn.
pub const SHARP_ARC: float = 0.12

class _Rotor {
    pub var joint: int
    pub var direction: float
    pub var angle: float
    pub var disc: Node
    pub var center: list[float]
    pub var radius: float

    fn init(self, joint: int, direction: float, disc: Node) {
        self.joint = joint
        self.direction = direction
        self.angle = 0.0
        self.disc = disc
        self.center = [0.0, 0.0, 0.0]
        self.radius = 0.0
    }
}

#: The rotors of one vehicle in a `SceneSync`: each hinge joint and its turning direction (+1 counter-clockwise
#: about the joint axis).
pub class RotorFx {
    pub let sync: SceneSync
    pub var shutter: float
    var _rotors: list[_Rotor]

    #: Rotor effects over `sync`; `shutter` is the exposure as a fraction of the frame time (0.5 is a 180 degree shutter).
    pub fn init(self, sync: SceneSync, shutter: float = 0.5) {
        self.sync = sync
        self.shutter = shutter
        self._rotors = []
    }

    #: Add the rotor on hinge `joint` turning `direction`.
    pub fn add(self, joint: int, direction: float) -> void {
        let sync = self.sync
        let scene = sync.scene
        let disc_mat = Material([0.02, 0.02, 0.02, 0.0], 0.0, 0.6, cast_shadows: false)
        let disc = scene.add(Mesh(cylinder(1.0, 1.0, 64)), disc_mat)
        disc.set_ids(0, 0)
        disc.set_visible(false)
        let r = _Rotor(joint, direction, disc)
        self._rotors.push(r)
    }

    #: Advance every rotor angle by `speeds[i]` (rad/s, magnitude) over `dt` seconds and write the hinge positions
    #: into `world.qpos` (call before `world.sync()`).
    pub fn spin(self, world: World, speeds: list[float], dt: float) -> void {
        let m = world.model
        for (i, r) in self._rotors.enumerate() {
            r.angle = (r.angle + r.direction * speeds[i] * dt) % (2.0 * math.PI)
            world.qpos[m.jnt_qposadr[r.joint]] = r.angle
        }
    }

    #: Set the rotor angles directly (radians) and write them into `world.qpos`.
    pub fn set_angles(self, world: World, angles: list[float]) -> void {
        let m = world.model
        for (i, r) in self._rotors.enumerate() {
            r.angle = angles[i]
            world.qpos[m.jnt_qposadr[r.joint]] = r.angle
        }
    }

    #: After `sync.update()`: show each rotor's disc, fading in with the arc its blades sweep in a `frame_dt` exposure
    #: at `speeds` (rad/s).
    pub fn update(self, world: World, speeds: list[float], frame_dt: float) -> void {
        for (i, r) in self._rotors.enumerate() {
            let arc = min(2.0 * math.PI, abs(speeds[i]) * frame_dt * self.shutter)
            let j = r.joint
            let p = [world.xanchor[3 * j], world.xanchor[3 * j + 1], world.xanchor[3 * j + 2]]
            let a = [world.xaxis[3 * j], world.xaxis[3 * j + 1], world.xaxis[3 * j + 2]]
            if arc < SHARP_ARC or r.radius <= 0.0 {
                r.disc.set_visible(false)
                continue
            }
            let fade = min(1.0, (arc - SHARP_ARC) / 1.5)
            let disc = [
                r.radius,
                0.0,
                0.0,
                r.center[0],
                0.0,
                r.radius,
                0.0,
                r.center[1],
                0.0,
                0.0,
                0.004,
                r.center[2],
                0.0,
                0.0,
                0.0,
                1.0,
            ]
            r.disc.set_matrix(mul16(_translate(p), mul16(_align_z(a), disc)))
            r.disc.set_material(
                Material([0.03, 0.03, 0.035, 0.16 * fade], 0.0, 0.5, cast_shadows: false)
            )
            r.disc.set_visible(true)
        }
    }

    #: Give rotor `i` a blur disc of `radius` meters, `height` meters along its axis from the hinge anchor.
    pub fn set_disc(self, i: int, radius: float, height: float) -> void {
        let r = self._rotors[i]
        r.radius = radius
        r.center = [0.0, 0.0, height]
    }
}

fn _translate(p: list[float]) -> list[float] {
    return [1.0, 0.0, 0.0, p[0], 0.0, 1.0, 0.0, p[1], 0.0, 0.0, 1.0, p[2], 0.0, 0.0, 0.0, 1.0]
}

fn _align_z(a: list[float]) -> list[float] {
    let z = a
    let helper = if abs(z[0]) < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }
    var x = [
        helper[1] * z[2] - helper[2] * z[1],
        helper[2] * z[0] - helper[0] * z[2],
        helper[0] * z[1] - helper[1] * z[0],
    ]
    let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) ** 0.5
    x = [x[0] / l, x[1] / l, x[2] / l]
    let y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    return [x[0], y[0], z[0], 0.0, x[1], y[1], z[1], 0.0, x[2], y[2], z[2], 0.0, 0.0, 0.0, 0.0, 1.0]
}
