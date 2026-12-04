#: The robot model MoveIt builds from a URDF and an SRDF: joints in tree order with their variables and
#: bounds, links with collision geometry, planning groups, group states, end effectors, virtual and passive
#: joints and the SRDF's disabled collision pairs.
from std.math import sin, cos, sqrt
from std.xml import Element, parse as parse_xml
from jairos.urdf import parse as parse_urdf
from jairos.urdf.model import Robot, Joint, Link, Geometry, Origin
from .kernels import FIXED, REVOLUTE, CONTINUOUS, PRISMATIC, PLANAR, FLOATING, forward_kinematics

let _PI = 3.14159265358979323846
let _BIG = 1.0e300

#: Something wrong with the URDF, the SRDF or a request against the model.
pub class ModelError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: Position, velocity, acceleration and jerk bounds of one variable (MoveIt's `VariableBounds`).
pub class VariableBounds {
    pub var min_position: float
    pub var max_position: float
    pub var position_bounded: bool
    pub var max_velocity: float
    pub var velocity_bounded: bool
    pub var max_acceleration: float
    pub var acceleration_bounded: bool
    pub var max_jerk: float
    pub var jerk_bounded: bool

    pub fn init(self, lo: float = -_BIG, hi: float = _BIG, bounded: bool = false) {
        self.min_position = lo
        self.max_position = hi
        self.position_bounded = bounded
        self.max_velocity = 0.0
        self.velocity_bounded = false
        self.max_acceleration = 0.0
        self.acceleration_bounded = false
        self.max_jerk = 0.0
        self.jerk_bounded = false
    }
}

#: One joint: type, links, origin (12 floats), axis, first variable index, variable names and bounds.
pub class JointModel {
    pub let name: str
    pub let kind: int
    pub var index: int
    pub var parent_link: str
    pub var child_link: str
    pub var origin: list[float]
    pub var axis: list[float]
    pub var first_variable: int
    pub var variable_names: list[str]
    pub var bounds: list[VariableBounds]
    pub var mimic: str
    pub var mimic_multiplier: float
    pub var mimic_offset: float
    pub var passive: bool
    pub var distance_factor: float

    pub fn init(self, name: str, kind: int) {
        self.name = name
        self.kind = kind
        self.index = -1
        self.parent_link = ""
        self.child_link = ""
        self.origin = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.axis = [1.0, 0.0, 0.0]
        self.first_variable = -1
        self.variable_names = []
        self.bounds = []
        self.mimic = ""
        self.mimic_multiplier = 1.0
        self.mimic_offset = 0.0
        self.passive = false
        self.distance_factor = 1.0
    }

    #: Number of variables (0 fixed, 1 single DOF, 3 planar, 7 floating).
    pub fn variable_count(self) -> int { return self.variable_names.len() }

    #: Whether the joint moves and is driven by its own variables (not fixed, not a mimic).
    pub fn is_active(self) -> bool { return self.kind != FIXED and self.mimic == "" }
}

#: One collision shape of a link: URDF geometry and its origin in the link frame (12 floats).
pub class LinkShape {
    pub let geometry: Geometry
    pub let origin: list[float]

    pub fn init(self, geometry: Geometry, origin: list[float]) {
        self.geometry = geometry
        self.origin = origin
    }
}

#: One link: index, parent joint, child joints and collision shapes.
pub class LinkModel {
    pub let name: str
    pub var index: int
    pub var parent_joint: str
    pub var child_joints: list[str]
    pub var shapes: list[LinkShape]

    pub fn init(self, name: str, index: int) {
        self.name = name
        self.index = index
        self.parent_joint = ""
        self.child_joints = []
        self.shapes = []
    }
}

#: A planning group: its joints in tree order, the active ones and their variables, links, subgroups and
#: (for chains) base and tip.
pub class JointModelGroup {
    pub let name: str
    pub var joints: list[str]
    pub var active_joints: list[str]
    pub var variable_names: list[str]
    pub var variable_indices: list[int]
    pub var links: list[str]
    pub var subgroups: list[str]
    pub var subgroup_tips: list[str]
    pub var chain: (str, str)?
    pub var states: dict[str, dict[str, float]]
    pub var end_effector: str

    pub fn init(self, name: str) {
        self.name = name
        self.joints = []
        self.active_joints = []
        self.variable_names = []
        self.variable_indices = []
        self.links = []
        self.subgroups = []
        self.subgroup_tips = []
        self.chain = null
        self.states = {}
        self.end_effector = ""
    }

    #: The number of active variables.
    pub fn variable_count(self) -> int { return self.variable_names.len() }

    #: The end effector tip MoveIt reports for the group: its chain tip, else the chain tip of a subgroup.
    pub fn end_effector_tip(self) -> str {
        let c = self.chain
        if c != null { return (c ?? ("", ""))[1] }
        for s in self.subgroup_tips { return s }
        return ""
    }

    #: The tip link of a chain group (the last link otherwise).
    pub fn tip(self) -> str {
        let c = self.chain
        if c != null { return (c ?? ("", ""))[1] }
        return if self.links.is_empty() { "" } else { self.links[self.links.len() - 1] }
    }
}

#: An SRDF end effector: name, its group, the link it attaches to and that link's group.
pub class EndEffector {
    pub let name: str
    pub let group: str
    pub let parent_link: str
    pub let parent_group: str

    pub fn init(self, name: str, group: str, parent_link: str, parent_group: str) {
        self.name = name
        self.group = group
        self.parent_link = parent_link
        self.parent_group = parent_group
    }
}

fn _origin12(o: Origin) -> list[float] {
    let (r, p, y) = (o.rpy[0], o.rpy[1], o.rpy[2])
    let (cr, sr, cp, sp, cy, sy) = (cos(r), sin(r), cos(p), sin(p), cos(y), sin(y))
    return [
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        o.xyz[0],
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        o.xyz[1],
        -sp,
        cp * sr,
        cp * cr,
        o.xyz[2],
    ]
}

fn _kind(urdf_kind: str) -> int {
    if urdf_kind == "revolute" { return REVOLUTE }
    if urdf_kind == "continuous" { return CONTINUOUS }
    if urdf_kind == "prismatic" { return PRISMATIC }
    if urdf_kind == "planar" { return PLANAR }
    if urdf_kind == "floating" { return FLOATING }
    return FIXED
}

#: The model. `urdf` and `srdf` are document texts; `package_paths` maps ROS package names to directories for
#: `package://` mesh URIs.
pub class RobotModel {
    pub let name: str
    pub let urdf: Robot
    pub var root_frame: str
    pub var joints: list[JointModel]
    pub var joint_index: dict[str, int]
    pub var links: list[LinkModel]
    pub var link_index: dict[str, int]
    pub var variable_names: list[str]
    pub var variable_index: dict[str, int]
    pub var variable_bounds: list[VariableBounds]
    pub var groups: dict[str, JointModelGroup]
    pub var group_order: list[str]
    pub var end_effectors: list[EndEffector]
    pub var disabled_collisions: list[(str, str, str)]
    pub var package_paths: dict[str, str]
    var k_kind: list[int]
    var k_parent: list[int]
    var k_child: list[int]
    var k_origin: list[float]
    var k_axis: list[float]
    var k_var: list[int]
    var k_mimic: list[int]
    var k_mul: list[float]
    var k_off: list[float]
    var k_root: int
    var k_scratch: list[float]

    pub fn init(self, urdf: str, srdf: str = "", package_paths: dict[str, str] = {}) {
        self.urdf = parse_urdf(urdf)
        self.name = self.urdf.name
        self.package_paths = package_paths
        self.joints = []
        self.joint_index = {}
        self.links = []
        self.link_index = {}
        self.variable_names = []
        self.variable_index = {}
        self.variable_bounds = []
        self.groups = {}
        self.group_order = []
        self.end_effectors = []
        self.disabled_collisions = []
        let doc: Element? = if srdf.strip() != "" { parse_xml(srdf) } else { null }
        self.build_tree(doc)
        if doc != null { self.read_srdf(doc ?? (throw ModelError("srdf"))) }
        self.build_kernels()
    }

    fn add_link(self, name: str) -> LinkModel {
        let l = LinkModel(name, self.links.len())
        self.links.push(l)
        self.link_index[name] = l.index
        return l
    }

    fn add_joint(self, j: JointModel) -> void {
        j.index = self.joints.len()
        self.joints.push(j)
        self.joint_index[j.name] = j.index
        j.first_variable = if j.variable_names.is_empty() { -1 } else { self.variable_names.len() }
        for (i, v) in j.variable_names.enumerate() {
            self.variable_index[v] = self.variable_names.len()
            self.variable_names.push(v)
            self.variable_bounds.push(j.bounds[i])
        }
    }

    fn build_tree(self, doc: Element?) -> void {
        var virtual: Element? = null
        if doc != null {
            let vj = (doc ?? (throw ModelError("srdf"))).find_all("virtual_joint")
            if not vj.is_empty() { virtual = vj[0] }
        }
        var children: dict[str, list[Joint]] = {}
        for j in self.urdf.joints {
            if not children.has(j.parent) { children[j.parent] = [] }
            children[j.parent].push(j)
        }
        let root_link = self.urdf.root
        var urdf_links: dict[str, Link] = {}
        for l in self.urdf.links { urdf_links[l.name] = l }
        if virtual != null {
            let v = virtual ?? (throw ModelError("virtual joint"))
            let frame = v.get("parent_frame") ?? "world"
            self.root_frame = frame
            let child = v.get("child_link") ?? root_link
            if child != root_link {
                throw ModelError(
                    f"virtual joint child '{child}' is not the URDF root '{root_link}'"
                )
            }
            self.add_link(frame)
            let jm = JointModel(v.get("name") ?? "virtual_joint", _kind(v.get("type") ?? "fixed"))
            jm.parent_link = frame
            jm.child_link = child
            self.fill_variables(jm, null)
            self.add_joint(jm)
            self.links[0].child_joints.push(jm.name)
            self.add_link(child).parent_joint = jm.name
        } else {
            self.root_frame = root_link
            self.add_link(root_link)
        }
        var order: list[Joint] = []
        fn visit(link: str) -> void {
            for j in children.get(link) ?? [] {
                order.push(j)
                visit(j.child)
            }
        }
        visit(root_link)
        for j in order {
            let jm = JointModel(j.name, _kind(j.kind))
            jm.parent_link = j.parent
            jm.child_link = j.child
            jm.origin = _origin12(j.origin)
            let n = sqrt(j.axis[0] * j.axis[0] + j.axis[1] * j.axis[1] + j.axis[2] * j.axis[2])
            jm.axis = if n > 0.0 { j.axis.map(|a| a / n) } else { [1.0, 0.0, 0.0] }
            let m = j.mimic
            if m != null {
                let mm = m ?? (throw ModelError("mimic"))
                jm.mimic = mm.joint
                jm.mimic_multiplier = mm.multiplier
                jm.mimic_offset = mm.offset
            }
            self.fill_variables(jm, j)
            self.add_joint(jm)
            self.links[self.link_index[j.parent]].child_joints.push(jm.name)
            self.add_link(j.child).parent_joint = jm.name
        }
        for l in self.links {
            let u = urdf_links.get(l.name)
            if u == null { continue }
            for c in (u ?? (throw ModelError("link"))).collisions {
                l.shapes.push(LinkShape(c.geometry, _origin12(c.origin)))
            }
        }
    }

    fn fill_variables(self, jm: JointModel, j: Joint?) -> void {
        let k = jm.kind
        if k == FIXED { return }
        if k == PLANAR {
            jm.variable_names = ["x", "y", "theta"].map(|s| jm.name + "/" + s)
            jm.bounds = [VariableBounds(), VariableBounds(), VariableBounds(-_PI, _PI, false)]
            return
        }
        if k == FLOATING {
            jm.variable_names = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "rot_w"].map(
                |s| jm.name + "/" + s
            )
            jm.bounds = [VariableBounds(), VariableBounds(), VariableBounds()] +
                [0, 1, 2, 3].map(|i| VariableBounds(-1.0, 1.0, true))
            return
        }
        jm.variable_names = [jm.name]
        let b = if k == CONTINUOUS { VariableBounds(-_PI, _PI, false) } else { VariableBounds() }
        if j != null {
            let lim = (j ?? (throw ModelError("joint"))).limit
            if lim != null {
                let l = lim ?? (throw ModelError("limit"))
                if k != CONTINUOUS {
                    b.min_position = l.lower
                    b.max_position = l.upper
                    b.position_bounded = true
                    let safety = (j ?? (throw ModelError("joint"))).safety
                    if safety != null {
                        let sc = safety ?? (throw ModelError("safety"))
                        b.min_position = max(b.min_position, sc.soft_lower_limit)
                        b.max_position = min(b.max_position, sc.soft_upper_limit)
                    }
                }
                if l.velocity > 0.0 {
                    b.max_velocity = l.velocity
                    b.velocity_bounded = true
                }
            }
        }
        jm.bounds = [b]
    }

    fn read_srdf(self, doc: Element) -> void {
        for p in doc.find_all("passive_joint") {
            let n = p.get("name") ?? ""
            if self.joint_index.has(n) { self.joints[self.joint_index[n]].passive = true }
        }
        for g in doc.find_all("group") {
            for p in g.find_all("passive_joint") {
                let n = p.get("name") ?? ""
                if self.joint_index.has(n) { self.joints[self.joint_index[n]].passive = true }
            }
        }
        var pending: dict[str, Element] = {}
        for g in doc.find_all("group") {
            let n = g.get("name") ?? ""
            pending[n] = g
            self.group_order.push(n)
        }
        fn build(name: str, depth: int) -> JointModelGroup {
            if self.groups.has(name) { return self.groups[name] }
            if depth > 32 or not pending.has(name) {
                throw ModelError(f"group '{name}' is not defined")
            }
            let g = pending[name]
            var joint_set: dict[str, bool] = {}
            var link_set: dict[str, bool] = {}
            var subs: list[str] = []
            var chain: (str, str)? = null
            for c in g.children {
                let cn = c.get("name") ?? ""
                if c.name == "joint" or c.name == "passive_joint" {
                    if not self.joint_index.has(cn) {
                        throw ModelError(f"group '{name}' names unknown joint '{cn}'")
                    }
                    joint_set[cn] = true
                    link_set[self.joints[self.joint_index[cn]].child_link] = true
                } elif c.name == "link" {
                    if not self.link_index.has(cn) {
                        throw ModelError(f"group '{name}' names unknown link '{cn}'")
                    }
                    link_set[cn] = true
                    let pj = self.links[self.link_index[cn]].parent_joint
                    if pj != "" { joint_set[pj] = true }
                } elif c.name == "chain" {
                    let base = c.get("base_link") ?? ""
                    let tip = c.get("tip_link") ?? ""
                    let path = self.chain_joints(base, tip)
                    if path == null {
                        throw ModelError(f"group '{name}' chain {base} to {tip} is not a chain")
                    }
                    for jn in path ?? [] {
                        joint_set[jn] = true
                        link_set[self.joints[self.joint_index[jn]].child_link] = true
                    }
                    chain = (base, tip)
                } elif c.name == "group" {
                    let sub = build(cn, depth + 1)
                    subs.push(cn)
                    for jn in sub.joints { joint_set[jn] = true }
                    for ln in sub.links { link_set[ln] = true }
                }
            }
            let jmg = JointModelGroup(name)
            jmg.chain = chain
            jmg.subgroups = subs
            for s in subs {
                jmg.subgroup_tips = jmg.subgroup_tips + (if self.groups[s].end_effector_tip() != "" {
                    [self.groups[s].end_effector_tip()]
                } else {
                    []
                })
            }
            for j in self.joints {
                if joint_set.has(j.name) {
                    jmg.joints.push(j.name)
                    if j.is_active() and not j.passive {
                        jmg.active_joints.push(j.name)
                        for v in j.variable_names {
                            jmg.variable_names.push(v)
                            jmg.variable_indices.push(self.variable_index[v])
                        }
                    }
                }
            }
            for l in self.links {
                if link_set.has(l.name) { jmg.links.push(l.name) }
            }
            self.groups[name] = jmg
            return jmg
        }
        for n in self.group_order { build(n, 0) }
        for s in doc.find_all("group_state") {
            let g = s.get("group") ?? ""
            if not self.groups.has(g) { continue }
            var values: dict[str, float] = {}
            for j in s.find_all("joint") {
                values[j.get("name") ?? ""] = (j.get("value") ?? "0").to_float() ?? 0.0
            }
            self.groups[g].states[s.get("name") ?? ""] = values
        }
        for e in doc.find_all("end_effector") {
            let ee = EndEffector(
                e.get("name") ?? "",
                e.get("group") ?? "",
                e.get("parent_link") ?? "",
                e.get("parent_group") ?? ""
            )
            self.end_effectors.push(ee)
            if self.groups.has(ee.parent_group) {
                self.groups[ee.parent_group].end_effector = ee.name
            }
        }
        for d in doc.find_all("disable_collisions") {
            self.disabled_collisions.push(
                (d.get("link1") ?? "", d.get("link2") ?? "", d.get("reason") ?? "")
            )
        }
    }

    #: Joint names from link `base` down to link `tip`, or null when `tip` is not below `base`.
    pub fn chain_joints(self, base: str, tip: str) -> list[str]? {
        if not self.link_index.has(base) or not self.link_index.has(tip) { return null }
        var out: list[str] = []
        var at = tip
        while at != base {
            let pj = self.links[self.link_index[at]].parent_joint
            if pj == "" { return null }
            out.push(pj)
            at = self.joints[self.joint_index[pj]].parent_link
        }
        return out.reversed()
    }

    fn build_kernels(self) -> void {
        self.k_kind = self.joints.map(|j| j.kind)
        self.k_parent = self.joints.map(|j| self.link_index[j.parent_link])
        self.k_child = self.joints.map(|j| self.link_index[j.child_link])
        var origin: list[float] = []
        var axis: list[float] = []
        for j in self.joints {
            origin = origin + j.origin
            axis = axis + j.axis
        }
        self.k_origin = origin
        self.k_axis = axis
        self.k_var = self.joints.map(|j| j.first_variable)
        self.k_mimic = self.joints.map(|j| if j.mimic != "" and self.joint_index.has(j.mimic) {
            self.joint_index[j.mimic]
        } else {
            -1
        })
        self.k_mul = self.joints.map(|j| j.mimic_multiplier)
        self.k_off = self.joints.map(|j| j.mimic_offset)
        self.k_root = 0
        self.k_scratch = [0.0] * 24
    }

    #: Apply `joint_limits.yaml` style settings (`{"joint_limits": {joint: {has_velocity_limits, max_velocity,
    #: has_acceleration_limits, max_acceleration, has_jerk_limits, max_jerk, max_position, min_position}}}`).
    pub fn apply_joint_limits(self, settings: dict[str, any]) -> void {
        let table: dict[str, any] = settings.get("joint_limits") ?? settings
        for (name, raw) in table.items() {
            if not self.variable_index.has(name) { continue }
            let b = self.variable_bounds[self.variable_index[name]]
            let s: dict[str, any] = raw
            if s.has("has_position_limits") and s["has_position_limits"] == true {
                if s.has("min_position") { b.min_position = float(s["min_position"]) }
                if s.has("max_position") { b.max_position = float(s["max_position"]) }
                b.position_bounded = true
            }
            if s.has("has_velocity_limits") {
                b.velocity_bounded = s["has_velocity_limits"] == true
                if s.has("max_velocity") { b.max_velocity = float(s["max_velocity"]) }
            }
            if s.has("has_acceleration_limits") {
                b.acceleration_bounded = s["has_acceleration_limits"] == true
                if s.has("max_acceleration") { b.max_acceleration = float(s["max_acceleration"]) }
            }
            if s.has("has_jerk_limits") {
                b.jerk_bounded = s["has_jerk_limits"] == true
                if s.has("max_jerk") { b.max_jerk = float(s["max_jerk"]) }
            }
        }
    }

    #: MoveIt's default position of every variable: 0 when inside the bounds, else the middle; rot_w 1.
    pub fn default_positions(self) -> list[float] {
        var out: list[float] = []
        for (i, b) in self.variable_bounds.enumerate() {
            if self.variable_names[i].ends_with("/rot_w") {
                out.push(1.0)
            } elif b.min_position <= 0.0 and 0.0 <= b.max_position {
                out.push(0.0)
            } else {
                out.push((b.min_position + b.max_position) / 2.0)
            }
        }
        return out
    }

    #: Global transforms of every link (12 floats per link, in link index order) for variable values `vars`.
    pub fn link_transforms(self, vars: list[float], out: list[float]? = null) -> list[float] {
        var links = out ?? [0.0] * (12 * self.links.len())
        forward_kinematics(
            vars,
            self.k_kind,
            self.k_parent,
            self.k_child,
            self.k_origin,
            self.k_axis,
            self.k_var,
            self.k_mimic,
            self.k_mul,
            self.k_off,
            self.k_root,
            links,
            self.k_scratch
        )
        return links
    }

    #: The group called `name`.
    pub fn group(self, name: str) -> JointModelGroup {
        return self.groups.get(name) ?? (throw ModelError(f"no group '{name}'"))
    }

    #: The directory of a `package://` URI's package, or the path itself for plain files.
    pub fn resolve_uri(self, uri: str) -> str {
        if not uri.starts_with("package://") {
            return if uri.starts_with("file://") { uri.slice(7, uri.len()) } else { uri }
        }
        let rest = uri.slice(10, uri.len())
        let cut = rest.find("/")
        let pkg = if cut >= 0 { rest.slice(0, cut) } else { rest }
        let dir = self.package_paths.get(pkg) ?? (throw ModelError(f"unknown package '{pkg}' in {uri}"))
        return dir + (if cut >= 0 { rest.slice(cut, rest.len()) } else { "" })
    }
}
