#: Collision checking as MoveIt's `CollisionEnv` does it: robot links against each other (self collision) and
#: against world objects, attached objects moving with their links, the AllowedCollisionMatrix, padding, and
#: contact reports; bounding spheres cull pairs before the GJK and BVH narrowphase.
from std.math import sqrt
from .kernels import MESH, PLANE, gjk_distance, mesh_vs_convex, mesh_vs_mesh
from .shapes import Shape, shape_from_urdf
from ..kernels import compose
from ..model import RobotModel
from ..state import RobotState

let _IDENTITY: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

#: MoveIt's AllowedCollisionMatrix: per-pair entries and per-object defaults.
pub class AllowedCollisionMatrix {
    pub var entries: dict[str, bool]
    pub var defaults: dict[str, bool]

    pub fn init(self) {
        self.entries = {}
        self.defaults = {}
    }

    #: The entry key of the pair `a`, `b` (names joined by `|`, sorted).
    pub fn key(self, a: str, b: str) -> str { return if a < b { a + "|" + b } else { b + "|" + a } }

    #: Allow (or forbid) collisions between `a` and `b`.
    pub fn set_entry(self, a: str, b: str, allowed: bool) -> void {
        self.entries[self.key(a, b)] = allowed
    }

    #: Allow (or forbid) collisions between `a` and everything without an explicit entry.
    pub fn set_default_entry(self, a: str, allowed: bool) -> void { self.defaults[a] = allowed }

    #: Remove the entry for `a` and `b`.
    pub fn remove_entry(self, a: str, b: str) -> void { self.entries.remove(self.key(a, b)) }

    #: Whether collisions between `a` and `b` are allowed: the pair entry, else either default.
    pub fn allowed(self, a: str, b: str) -> bool {
        let e = self.entries.get(self.key(a, b))
        if e != null { return e == true }
        return self.defaults.get(a) == true or self.defaults.get(b) == true
    }

    #: The SRDF's disabled collision pairs as allowed entries.
    pub static fn from_model(model: RobotModel) -> AllowedCollisionMatrix {
        let acm = AllowedCollisionMatrix()
        for (a, b, reason) in model.disabled_collisions { acm.set_entry(a, b, true) }
        return acm
    }
}

#: Shapes posed in some frame: each shape with its 12-float pose relative to the owner.
pub class Body {
    pub let name: str
    pub var shapes: list[Shape]
    pub var poses: list[list[float]]
    pub var link: int
    pub var touch_links: list[str]

    pub fn init(self, name: str, link: int = -1) {
        self.name = name
        self.shapes = []
        self.poses = []
        self.link = link
        self.touch_links = []
    }

    #: Add `shape` at `pose` (12 floats) relative to the body's frame.
    pub fn add(self, shape: Shape, pose: list[float] = _IDENTITY) -> void {
        self.shapes.push(shape)
        self.poses.push(pose)
    }
}

#: One contact or near pair from a check.
pub class Contact {
    pub let a: str
    pub let b: str
    pub let distance: float

    pub fn init(self, a: str, b: str, distance: float) {
        self.a = a
        self.b = b
        self.distance = distance
    }
}

#: The result of a check: whether anything collides, the contacts (up to `max_contacts`), the minimum distance
#: seen (when distances were asked for) and the number of narrowphase tests run.
pub class CollisionResult {
    pub var collision: bool
    pub var contacts: list[Contact]
    pub var distance: float
    pub var tests: int

    pub fn init(self) {
        self.collision = false
        self.contacts = []
        self.distance = 1.0e300
        self.tests = 0
    }
}

#: The collision world of a robot: link bodies from the URDF, world objects and attached objects.
pub class CollisionEnv {
    pub let model: RobotModel
    pub var link_bodies: list[Body?]
    pub var world: dict[str, Body]
    pub var attached: dict[str, Body]
    pub var padding: float
    pub var link_padding: dict[str, float]
    var poses: list[float]
    var scratch: list[float]
    var stack: list[int]
    var pairs: list[int]
    var witness: list[float]

    pub fn init(self, model: RobotModel) {
        self.model = model
        self.link_bodies = []
        for l in model.links {
            if l.shapes.is_empty() {
                self.link_bodies.push(null)
                continue
            }
            let b = Body(l.name, l.index)
            for s in l.shapes {
                let shape = shape_from_urdf(s.geometry, |uri| model.resolve_uri(uri))
                if shape != null { b.add(shape ?? (throw ValueError("shape")), s.origin) }
            }
            self.link_bodies.push(if b.shapes.is_empty() { null } else { b })
        }
        self.world = {}
        self.attached = {}
        self.padding = 0.0
        self.link_padding = {}
        self.poses = [0.0] * 24
        self.scratch = [0.0] * 160
        self.stack = [0] * 256
        self.pairs = [0] * 1024
        self.witness = [0.0] * 6
    }

    #: Add or replace world object `body` (its shape poses are in the model frame).
    pub fn add_world(self, body: Body) -> void { self.world[body.name] = body }

    #: Remove world object `name`.
    pub fn remove_world(self, name: str) -> void { self.world.remove(name) }

    #: Attach `body` to link `body.link` (shape poses relative to the link).
    pub fn attach(self, body: Body) -> void { self.attached[body.name] = body }

    #: Detach object `name`.
    pub fn detach(self, name: str) -> void { self.attached.remove(name) }

    fn pad(self, name: str) -> float { return self.link_padding.get(name) ?? self.padding }

    #: Narrowphase distance between shape `a` at pose pa[pao] and `b` at pb[pbo] when below `margin`, else a
    #: value of at least `margin` (negative when they overlap).
    pub fn shape_distance(
        self,
        a: Shape,
        pa: list[float],
        pao: int,
        b: Shape,
        pb: list[float],
        pbo: int,
        margin: float
    ) -> float {
        if a.kind == MESH and b.kind == MESH {
            return mesh_vs_mesh(
                a.verts,
                a.tris,
                a.node_sphere,
                a.node_child,
                a.node_tri,
                pa,
                pao,
                b.verts,
                b.tris,
                b.node_sphere,
                b.node_child,
                b.node_tri,
                pb,
                pbo,
                margin,
                self.scratch,
                self.pairs,
                _IDENTITY
            )
        }
        if a.kind == MESH or b.kind == MESH {
            let m = if a.kind == MESH { a } else { b }
            let c = if a.kind == MESH { b } else { a }
            let mp = if a.kind == MESH { pa } else { pb }
            let mo = if a.kind == MESH { pao } else { pbo }
            let cp = if a.kind == MESH { pb } else { pa }
            let co = if a.kind == MESH { pbo } else { pao }
            let bx = cp[co] * c.bound[0] +
                cp[co + 1] * c.bound[1] +
                cp[co + 2] * c.bound[2] +
                cp[co + 3]
            let by = cp[co + 4] * c.bound[0] +
                cp[co + 5] * c.bound[1] +
                cp[co + 6] * c.bound[2] +
                cp[co + 7]
            let bz = cp[co + 8] * c.bound[0] +
                cp[co + 9] * c.bound[1] +
                cp[co + 10] * c.bound[2] +
                cp[co + 11]
            return mesh_vs_convex(
                m.verts,
                m.tris,
                m.node_sphere,
                m.node_child,
                m.node_tri,
                mp,
                mo,
                c.kind,
                c.params,
                0,
                cp,
                co,
                bx,
                by,
                bz,
                c.bound[3],
                margin,
                self.scratch,
                self.stack,
                _IDENTITY
            )
        }
        return gjk_distance(
            a.kind,
            a.params,
            0,
            pa,
            pao,
            b.kind,
            b.params,
            0,
            pb,
            pbo,
            self.scratch,
            self.witness
        )
    }

    fn body_pose(self, body: Body, i: int, links: list[float], out: list[float], o: int) -> void {
        if body.link < 0 {
            for k in 0..12 { out[o + k] = body.poses[i][k] }
        } else {
            compose(links, 12 * body.link, body.poses[i], 0, out, o)
        }
    }

    fn sphere_gap(
        self,
        a: Shape,
        pa: list[float],
        pao: int,
        b: Shape,
        pb: list[float],
        pbo: int
    ) -> float {
        let ax = pa[pao] * a.bound[0] +
            pa[pao + 1] * a.bound[1] +
            pa[pao + 2] * a.bound[2] +
            pa[pao + 3]
        let ay = pa[pao + 4] * a.bound[0] +
            pa[pao + 5] * a.bound[1] +
            pa[pao + 6] * a.bound[2] +
            pa[pao + 7]
        let az = pa[pao + 8] * a.bound[0] +
            pa[pao + 9] * a.bound[1] +
            pa[pao + 10] * a.bound[2] +
            pa[pao + 11]
        let bx = pb[pbo] * b.bound[0] +
            pb[pbo + 1] * b.bound[1] +
            pb[pbo + 2] * b.bound[2] +
            pb[pbo + 3]
        let by = pb[pbo + 4] * b.bound[0] +
            pb[pbo + 5] * b.bound[1] +
            pb[pbo + 6] * b.bound[2] +
            pb[pbo + 7]
        let bz = pb[pbo + 8] * b.bound[0] +
            pb[pbo + 9] * b.bound[1] +
            pb[pbo + 10] * b.bound[2] +
            pb[pbo + 11]
        let d = sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (az - bz) * (az - bz))
        return d - a.bound[3] - b.bound[3]
    }

    fn check_bodies(
        self,
        a: Body,
        b: Body,
        links: list[float],
        margin: float,
        result: CollisionResult,
        max_contacts: int,
        distance: bool
    ) -> void {
        for i in 0..a.shapes.len() {
            self.body_pose(a, i, links, self.poses, 0)
            for j in 0..b.shapes.len() {
                self.body_pose(b, j, links, self.poses, 12)
                let sa = a.shapes[i]
                let sb = b.shapes[j]
                let limit = if distance { max(margin, result.distance) } else { margin }
                if sa.kind != PLANE and
                    sb.kind != PLANE and
                    self.sphere_gap(sa, self.poses, 0, sb, self.poses, 12) > limit {
                    continue
                }
                result.tests += 1
                let d = self.shape_distance(sa, self.poses, 0, sb, self.poses, 12, limit)
                if d < result.distance { result.distance = d }
                if d < margin or d < 0.0 {
                    result.collision = true
                    if result.contacts.len() < max_contacts {
                        result.contacts.push(Contact(a.name, b.name, d))
                    }
                    if not distance { return }
                }
            }
        }
    }

    fn robot_bodies(self) -> list[Body] {
        var out: list[Body] = []
        for b in self.link_bodies {
            if b != null { out.push(b ?? (throw ValueError("body"))) }
        }
        for (name, b) in self.attached.items() { out.push(b) }
        return out
    }

    fn allowed(self, acm: AllowedCollisionMatrix, a: Body, b: Body) -> bool {
        if acm.allowed(a.name, b.name) { return true }
        let model = self.model
        if a.link >= 0 and
            self.attached.has(a.name) and
            (a.touch_links.contains(b.name) or model.links[a.link].name == b.name) {
            return true
        }
        if b.link >= 0 and
            self.attached.has(b.name) and
            (b.touch_links.contains(a.name) or model.links[b.link].name == a.name) {
            return true
        }
        return false
    }

    #: Check `state`: self collision (`self_check`) and robot against world objects (`world_check`), skipping
    #: pairs `acm` allows. With `distance`, every pair is tested and the minimum distance kept.
    pub fn check(
        self,
        state: RobotState,
        acm: AllowedCollisionMatrix,
        self_check: bool = true,
        world_check: bool = true,
        max_contacts: int = 1,
        distance: bool = false
    ) -> CollisionResult {
        let links = state.link_transforms()
        let result = CollisionResult()
        let robot = self.robot_bodies()
        if self_check {
            for i in 0..robot.len() {
                for j in i + 1..robot.len() {
                    let a = robot[i]
                    let b = robot[j]
                    if self.allowed(acm, a, b) { continue }
                    self.check_bodies(
                        a,
                        b,
                        links,
                        self.pad(a.name) + self.pad(b.name),
                        result,
                        max_contacts,
                        distance
                    )
                    if result.collision and not distance and result.contacts.len() >= max_contacts {
                        return result
                    }
                }
            }
        }
        if world_check {
            for a in robot {
                for (name, w) in self.world.items() {
                    if acm.allowed(a.name, w.name) { continue }
                    self.check_bodies(a, w, links, self.pad(a.name), result, max_contacts, distance)
                    if result.collision and not distance and result.contacts.len() >= max_contacts {
                        return result
                    }
                }
            }
        }
        return result
    }
}
