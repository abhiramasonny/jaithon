#: Spinning propellers: rotor hinge angles integrated from simulated motor speeds, and a shutter-accurate motion
#: blur drawn as translucent copies of each blade spread over the arc it sweeps during the exposure, plus a faint disc.
import std.math as math
from std.render import Material, Mesh, Node, cylinder
from std.render.data import mul16
from .phys.world import World
from .scene_sync import SceneSync

#: Copies of a blade drawn across the swept arc at speed.
pub const GHOSTS: int = 48

#: Blade arc per frame (radians) below which the blade is drawn sharp.
pub const SHARP_ARC: float = 0.12

fn _rot_about(p: list[float], a: list[float], angle: float) -> list[float] {
    let c = math.cos(angle)
    let s = math.sin(angle)
    let t = 1.0 - c
    let x = a[0]
    let y = a[1]
    let z = a[2]
    let r = [
        t * x * x + c,
        t * x * y - s * z,
        t * x * z + s * y,
        t * x * y + s * z,
        t * y * y + c,
        t * y * z - s * x,
        t * x * z - s * y,
        t * y * z + s * x,
        t * z * z + c,
    ]
    var m: list[float] = [0.0] * 16
    for i in 0..3 {
        for j in 0..3 { m[4 * i + j] = r[3 * i + j] }
        m[4 * i + 3] = p[i] - (r[3 * i] * p[0] + r[3 * i + 1] * p[1] + r[3 * i + 2] * p[2])
    }
    m[15] = 1.0
    return m
}

class _Rotor {
    pub var joint: int
    pub var direction: float
    pub var angle: float
    pub var blades: list[int]
    pub var ghosts: list[list[Node]]
    pub var colors: list[list[float]]
    pub var disc: Node
    pub var center: list[float]
    pub var radius: float

    fn init(self, joint: int, direction: float, disc: Node) {
        self.joint = joint
        self.direction = direction
        self.angle = 0.0
        self.blades = []
        self.ghosts = []
        self.colors = []
        self.disc = disc
        self.center = [0.0, 0.0, 0.0]
        self.radius = 0.0
    }
}

#: The rotors of one vehicle in a `SceneSync`: each hinge joint, its turning direction (+1 counter-clockwise about
#: the joint axis) and the geoms that are its blades.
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

    #: Add the rotor on hinge `joint` turning `direction`, whose blades are `blade_geoms`.
    pub fn add(self, joint: int, direction: float, blade_geoms: list[int]) -> void {
        let sync = self.sync
        let scene = sync.scene
        let disc_mat = Material([0.02, 0.02, 0.02, 0.0], 0.0, 0.6, cast_shadows: false)
        let disc = scene.add(Mesh(cylinder(1.0, 1.0, 64)), disc_mat)
        disc.set_ids(0, 0)
        disc.set_visible(false)
        let r = _Rotor(joint, direction, disc)
        for (k, g) in sync.part_geoms.enumerate() {
            if not blade_geoms.contains(g) { continue }
            r.blades.push(k)
            let node = sync.part_nodes[k]
            let c = node.material.base_color
            r.colors.push(c)
            var copies: list[Node] = []
            for _i in 0..GHOSTS {
                let n = scene.add(
                    sync.part_meshes[k],
                    Material(
                        [c[0], c[1], c[2], 0.5],
                        node.material.metallic,
                        node.material.roughness,
                        cast_shadows: false
                    )
                )
                n.set_ids(0, 0)
                n.set_visible(false)
                copies.push(n)
            }
            r.ghosts.push(copies)
        }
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

    #: After `sync.update()`: draw each rotor sharp or blurred for `speeds` (rad/s) at a frame time `frame_dt`.
    pub fn update(self, world: World, speeds: list[float], frame_dt: float) -> void {
        let sync = self.sync
        for (i, r) in self._rotors.enumerate() {
            let arc = min(2.0 * math.PI, abs(speeds[i]) * frame_dt * self.shutter)
            let j = r.joint
            let p = [world.xanchor[3 * j], world.xanchor[3 * j + 1], world.xanchor[3 * j + 2]]
            let a = [world.xaxis[3 * j], world.xaxis[3 * j + 1], world.xaxis[3 * j + 2]]
            let sharp = arc < SHARP_ARC
            for (bi, k) in r.blades.enumerate() {
                sync.part_nodes[k].set_visible(sharp)
                let copies = r.ghosts[bi]
                if sharp {
                    for n in copies { n.set_visible(false) }
                    continue
                }
                let base = sync.part_matrix(k)
                let width = 0.35
                let overlap = max(1.0, GHOSTS * width / arc)
                let coverage = min(1.0, width / arc)
                let alpha = min(1.0, 1.0 - (1.0 - coverage) ** (1.0 / overlap))
                let c = r.colors[bi]
                for (gi, n) in copies.enumerate() {
                    let back = -r.direction * arc * (gi + 0.5) / GHOSTS
                    n.set_matrix(mul16(_rot_about(p, a, back), base))
                    n.material.base_color = [c[0], c[1], c[2], alpha]
                    n.set_material(n.material)
                    n.set_visible(true)
                }
            }
            if r.blades.len() > 0 and not sharp {
                let fade = min(1.0, (arc - SHARP_ARC) / 1.5)
                let radius = r.radius
                if radius > 0.0 {
                    let disc = [
                        radius,
                        0.0,
                        0.0,
                        r.center[0],
                        0.0,
                        radius,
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
                    let rot = _align_z(a)
                    let placed = mul16(_translate(p), mul16(rot, disc))
                    r.disc.set_matrix(placed)
                    r.disc.set_material(
                        Material([0.03, 0.03, 0.035, 0.12 * fade], 0.0, 0.5, cast_shadows: false)
                    )
                    r.disc.set_visible(true)
                }
            } else {
                r.disc.set_visible(false)
            }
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
