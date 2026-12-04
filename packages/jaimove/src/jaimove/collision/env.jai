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
let _ACM_SERIAL: list[int] = [0]

#: MoveIt's AllowedCollisionMatrix: per-pair entries and per-object defaults.
pub class AllowedCollisionMatrix {
    pub var entries: dict[str, bool]
    pub var defaults: dict[str, bool]
    #: Bumped on every change, so collision environments know to rebuild their pair lists.
    pub var version: int

    pub fn init(self) {
        self.entries = {}
        self.defaults = {}
        _ACM_SERIAL[0] += 1
        self.version = _ACM_SERIAL[0] * 1000000
    }

    #: The entry key of the pair `a`, `b` (names joined by `|`, sorted).
    pub fn key(self, a: str, b: str) -> str { return if a < b { a + "|" + b } else { b + "|" + a } }

    #: Allow (or forbid) collisions between `a` and `b`.
    pub fn set_entry(self, a: str, b: str, allowed: bool) -> void {
        self.entries[self.key(a, b)] = allowed
        self.version += 1
    }

    #: Allow (or forbid) collisions between `a` and everything without an explicit entry.
    pub fn set_default_entry(self, a: str, allowed: bool) -> void {
        self.defaults[a] = allowed
        self.version += 1
    }

    #: Remove the entry for `a` and `b`.
    pub fn remove_entry(self, a: str, b: str) -> void {
        self.entries.remove(self.key(a, b))
        self.version += 1
    }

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
    var version: int
    var plan_key: str
    var plan_shapes: list[Shape]
    var plan_owner: list[int]
    var plan_local: list[float]
    var plan_bound: list[float]
    var plan_names: list[str]
    var plan_pairs: list[int]
    var plan_margins: list[float]
    var plan_split: int
    var plan_posed: list[float]
    var plan_cand: list[int]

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
        self.version = 0
        self.plan_key = ""
        self.plan_shapes = []
        self.plan_owner = []
        self.plan_local = []
        self.plan_bound = []
        self.plan_names = []
        self.plan_pairs = []
        self.plan_margins = []
        self.plan_split = 0
        self.plan_posed = []
        self.plan_cand = []
    }

    #: Add or replace world object `body` (its shape poses are in the model frame).
    pub fn add_world(self, body: Body) -> void {
        self.world[body.name] = body
        self.version += 1
    }

    #: Remove world object `name`.
    pub fn remove_world(self, name: str) -> void {
        self.world.remove(name)
        self.version += 1
    }

    #: Remove every world object.
    pub fn clear_world(self) -> void {
        self.world = {}
        self.version += 1
    }

    #: Set the padding of robot link or attached object `name`.
    pub fn set_link_padding(self, name: str, padding: float) -> void {
        self.link_padding[name] = padding
        self.version += 1
    }

    #: Attach `body` to link `body.link` (shape poses relative to the link).
    pub fn attach(self, body: Body) -> void {
        self.attached[body.name] = body
        self.version += 1
    }

    #: Detach object `name`.
    pub fn detach(self, name: str) -> void {
        self.attached.remove(name)
        self.version += 1
    }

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

    fn rebuild(self, acm: AllowedCollisionMatrix) -> void {
        let robot = self.robot_bodies()
        let world = self.world.values()
        var shapes: list[Shape] = []
        var owner: list[int] = []
        var local: list[float] = []
        var bound: list[float] = []
        var names: list[str] = []
        var first: list[int] = []
        for b in robot + world {
            first.push(shapes.len())
            for (i, s) in b.shapes.enumerate() {
                shapes.push(s)
                owner.push(b.link)
                for v in b.poses[i] { local.push(v) }
                if s.kind == PLANE {
                    bound = bound + [0.0, 0.0, 0.0, -1.0]
                } else {
                    for v in s.bound { bound.push(v) }
                }
                names.push(b.name)
            }
        }
        first.push(shapes.len())
        var pairs: list[int] = []
        var margins: list[float] = []
        let nr = robot.len()
        for i in 0..nr {
            for j in i + 1..nr {
                if self.allowed(acm, robot[i], robot[j]) { continue }
                for si in first[i]..first[i + 1] {
                    for sj in first[j]..first[j + 1] {
                        pairs.push(si)
                        pairs.push(sj)
                        margins.push(0.0)
                    }
                }
            }
        }
        let split = margins.len()
        for i in 0..nr {
            for (wi, w) in world.enumerate() {
                if acm.allowed(robot[i].name, w.name) { continue }
                let j = nr + wi
                let pad = self.pad(robot[i].name)
                for si in first[i]..first[i + 1] {
                    for sj in first[j]..first[j + 1] {
                        pairs.push(si)
                        pairs.push(sj)
                        margins.push(pad)
                    }
                }
            }
        }
        self.plan_shapes = shapes
        self.plan_owner = owner
        self.plan_local = local
        self.plan_bound = bound
        self.plan_names = names
        self.plan_pairs = pairs
        self.plan_margins = margins
        self.plan_split = split
        self.plan_posed = [0.0] * (12 * shapes.len())
        self.plan_cand = [0] * margins.len()
    }

    fn ensure_plan(self, acm: AllowedCollisionMatrix) -> void {
        let key = f"{acm.version}/{self.version}/{self.padding}/{self.world.len()}/{self.attached.len()}"
        if key != self.plan_key {
            self.rebuild(acm)
            self.plan_key = key
        }
    }

    #: Call after changing bodies, shapes or link padding in place, so the next check rebuilds its pair list.
    pub fn touch(self) -> void { self.version += 1 }

    #: Check `state`: self collision (`self_check`) and robot against world objects (`world_check`), skipping
    #: pairs `acm` allows. As in MoveIt, padding applies against the world and self collision is unpadded. With
    #: `distance`, every pair is tested and the minimum distance kept.
    pub fn check(
        self,
        state: RobotState,
        acm: AllowedCollisionMatrix,
        self_check: bool = true,
        world_check: bool = true,
        max_contacts: int = 1,
        distance: bool = false
    ) -> CollisionResult {
        self.ensure_plan(acm)
        let links = state.link_transforms()
        let result = CollisionResult()
        let n = self.plan_shapes.len()
        _place(links, self.plan_owner, self.plan_local, self.plan_posed, n)
        let lo = if self_check { 0 } else { self.plan_split }
        let hi = if world_check { self.plan_margins.len() } else { self.plan_split }
        let count = _cull(self.plan_posed, self.plan_bound, self.plan_pairs, self.plan_margins, lo, hi, if distance {
            1.0e300
        } else {
            0.0
        }, self.plan_cand)
        for c in 0..count {
            let p = self.plan_cand[c]
            let i = self.plan_pairs[2 * p]
            let j = self.plan_pairs[2 * p + 1]
            let margin = self.plan_margins[p]
            let limit = if distance { max(margin, result.distance) } else { margin }
            result.tests += 1
            let d = self.shape_distance(
                self.plan_shapes[i],
                self.plan_posed,
                12 * i,
                self.plan_shapes[j],
                self.plan_posed,
                12 * j,
                limit
            )
            if d < result.distance { result.distance = d }
            if d < margin or d < 0.0 {
                result.collision = true
                if result.contacts.len() < max_contacts {
                    result.contacts.push(Contact(self.plan_names[i], self.plan_names[j], d))
                }
                if not distance and result.contacts.len() >= max_contacts { return result }
            }
        }
        return result
    }
}

@compile
fn _place(
    links: list[float],
    owner: list[int],
    local: list[float],
    out: list[float],
    n: int
) -> void {
    for s in 0..n {
        let o: int = owner[s]
        if o < 0 {
            for k in 0..12 { out[12 * s + k] = local[12 * s + k] }
        } else {
            compose(links, 12 * o, local, 12 * s, out, 12 * s)
        }
    }
}

@compile
fn _cull(
    posed: list[float],
    bound: list[float],
    pairs: list[int],
    margins: list[float],
    lo: int,
    hi: int,
    extra: float,
    cand: list[int]
) -> int {
    var count: int = 0
    for p in lo..hi {
        let i: int = pairs[2 * p]
        let j: int = pairs[2 * p + 1]
        let ri: float = bound[4 * i + 3]
        let rj: float = bound[4 * j + 3]
        if ri < 0.0 or rj < 0.0 or extra > 1.0e299 {
            cand[count] = p
            count += 1
        } else {
            let a: int = 12 * i
            let b: int = 12 * j
            let ax: float = posed[a] * bound[4 * i] +
                posed[a + 1] * bound[4 * i + 1] +
                posed[a + 2] * bound[4 * i + 2] +
                posed[a + 3]
            let ay: float = posed[a + 4] * bound[4 * i] +
                posed[a + 5] * bound[4 * i + 1] +
                posed[a + 6] * bound[4 * i + 2] +
                posed[a + 7]
            let az: float = posed[a + 8] * bound[4 * i] +
                posed[a + 9] * bound[4 * i + 1] +
                posed[a + 10] * bound[4 * i + 2] +
                posed[a + 11]
            let bx: float = posed[b] * bound[4 * j] +
                posed[b + 1] * bound[4 * j + 1] +
                posed[b + 2] * bound[4 * j + 2] +
                posed[b + 3]
            let by: float = posed[b + 4] * bound[4 * j] +
                posed[b + 5] * bound[4 * j + 1] +
                posed[b + 6] * bound[4 * j + 2] +
                posed[b + 7]
            let bz: float = posed[b + 8] * bound[4 * j] +
                posed[b + 9] * bound[4 * j + 1] +
                posed[b + 10] * bound[4 * j + 2] +
                posed[b + 11]
            let dx: float = ax - bx
            let dy: float = ay - by
            let dz: float = az - bz
            let reach: float = ri + rj + margins[p]
            if dx * dx + dy * dy + dz * dz <= reach * reach {
                cand[count] = p
                count += 1
            }
        }
    }
    return count
}
