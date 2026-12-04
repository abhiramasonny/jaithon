#: The Physics system: gz-sim's physics bridge on jaiZebo's engine. Applies joint, wrench, pose and velocity commands,
#: steps `phys.World`, and writes poses, velocities, accelerations and joint states back to the ECM as gz does.
from std.xml import Element
from jairos.tf2.math import Transform, Vector3, Quaternion
from jairos.sdf import JointAxis
from ..phys.multibody import Builder, Model, JNT_FREE, JNT_BALL, INT_IMPLICITFAST
from ..phys.world import World
from .ecs import Ecm, UpdateInfo, NULL_ENTITY
from .system import System

#: Velocity gain of the servo actuators that hold `JointVelocityCmd` (implicit, so stable at any gain).
pub let SERVO_GAIN = 1.0e5

fn _q(w: World, b: int) -> Quaternion {
    let q = w.xquat
    return Quaternion(q[4 * b + 1], q[4 * b + 2], q[4 * b + 3], q[4 * b])
}

#: World pose of engine body `b`.
pub fn body_transform(w: World, b: int) -> Transform {
    return Transform(Vector3(w.xpos[3 * b], w.xpos[3 * b + 1], w.xpos[3 * b + 2]), _q(w, b))
}

fn _index(names: list[str], name: str) -> int {
    for (i, n) in names.enumerate() {
        if n == name { return i }
    }
    return -1
}

#: A force and torque in the world frame acting at a link origin, as gz's `ExternalWorldWrenchCmd`.
pub class Wrench {
    pub var force: list[float]
    pub var torque: list[float]

    pub fn init(self, force: list[float]? = null, torque: list[float]? = null) {
        self.force = force ?? [0.0, 0.0, 0.0]
        self.torque = torque ?? [0.0, 0.0, 0.0]
    }

    pub fn clear(self) -> void {
        for i in 0..3 {
            self.force[i] = 0.0
            self.torque[i] = 0.0
        }
    }
}

#: Add a world-frame `force` and `torque` at the origin of `link` (gz `Link::AddWorldWrench`).
pub fn add_world_wrench(ecm: Ecm, link: int, force: list[float], torque: list[float]) -> void {
    var w = ecm.get(link, "ExternalWorldWrenchCmd")
    if w is null {
        let made = Wrench()
        ecm.set(link, "ExternalWorldWrenchCmd", made)
        w = made
    }
    let wr = w ?? Wrench()
    for i in 0..3 {
        wr.force[i] += force[i]
        wr.torque[i] += torque[i]
    }
}

#: World pose of `e` composed from `Pose` components up to the world (gz `worldPose`).
pub fn world_pose(ecm: Ecm, e: int) -> Transform {
    var t = Transform()
    var cur = e
    while cur != NULL_ENTITY and not ecm.has(cur, "World") {
        let p = ecm.get(cur, "Pose")
        if p is not null { t = (p ?? Transform()) * t }
        cur = ecm.parent.get(cur) ?? NULL_ENTITY
    }
    return t
}

#: Ask the Physics system to hold joint `joint`'s `JointVelocityCmd` with a velocity servo (gz/DART's SERVO actuator).
pub fn request_velocity_servo(ecm: Ecm, joint: int) -> void {
    ecm.set(joint, "VelocityServo", true)
}

class _JointMap {
    pub var joints: list[int]
    pub var actuators: list[int]

    pub fn init(self) {
        self.joints = []
        self.actuators = []
    }
}

#: gz-sim's `gz::sim::systems::Physics` on jaiZebo's engine.
pub class Physics extends System {
    pub var world: World?
    pub var builder: Builder?
    pub var link_body: dict[int, int]
    pub var body_link: dict[int, int]
    pub var joint_map: dict[int, _JointMap]
    pub var model_canon: dict[int, int]
    pub var model_offset: dict[int, Transform]
    pub var steps: int
    var _servoed: list[str]
    var _prev_lin: dict[int, list[float]]
    var _prev_ang: dict[int, list[float]]
    var _jp: list[float]
    var _jr: list[float]
    var _server: any

    pub fn init(self) {
        super()
        self.priority = -64
        self.world = null
        self.builder = null
        self.link_body = {}
        self.body_link = {}
        self.joint_map = {}
        self.model_canon = {}
        self.model_offset = {}
        self.steps = 0
        self._servoed = []
        self._prev_lin = {}
        self._prev_ang = {}
        self._jp = []
        self._jr = []
        self._server = null
    }

    pub fn phases(self) -> list[str] { return ["update"] }

    pub fn configure(self, entity: int, sdf: Element?, ecm: Ecm, server: any) -> void {
        self._server = server
        self.builder = server.builder
    }

    #: Build (or rebuild, keeping joint state by name) the engine world from the builder and map entities to bodies.
    pub fn build(self, ecm: Ecm) -> void {
        let b = self.builder ?? (throw RuntimeError("Physics has no builder"))
        for j in ecm.each(["Joint", "VelocityServo"]) {
            let name = ecm.scoped_name(j)
            if self._servoed.contains(name) { continue }
            self._servoed.push(name)
            for (k, suffix) in ["", "::axis2"].enumerate() {
                let ji = _index(b.joints.map(|js| js.name), name + suffix)
                if ji < 0 { continue }
                let a = b.add_actuator(name + suffix + "::servo", ji)
                a.gain = SERVO_GAIN
                a.bias = [0.0, 0.0, -SERVO_GAIN]
                let ax = ecm.get(j, if k == 0 { "JointAxis" } else { "JointAxis2" })
                if ax is not null {
                    let effort = (ax ?? (throw RuntimeError("unreachable"))).effort
                    if effort > 0.0 {
                        a.forcelimited = true
                        a.forcerange = [-effort, effort]
                    }
                }
                b.integrator = INT_IMPLICITFAST
            }
        }
        let old = self.world
        let w = World(b.build())
        if old is not null { self._transfer(old ?? w, w) }
        self.world = w
        w.sync()
        let m = w.model
        self.link_body = {}
        self.body_link = {}
        for l in ecm.each(["Link"]) {
            let name = ecm.scoped_name(l)
            let bi = _index(m.body_names, name)
            if bi >= 0 {
                self.link_body[l] = bi
                self.body_link[bi] = l
            }
        }
        self.joint_map = {}
        for j in ecm.each(["Joint"]) {
            let name = ecm.scoped_name(j)
            let jm = _JointMap()
            for suffix in ["", "::axis2"] {
                let ji = _index(m.jnt_names, name + suffix)
                if ji >= 0 { jm.joints.push(ji) }
                let ai = _index(m.actuator_names, name + suffix + "::servo")
                jm.actuators.push(ai)
            }
            self.joint_map[j] = jm
        }
        self.model_canon = {}
        for mdl in ecm.each(["Model"]) {
            var canon = NULL_ENTITY
            for l in ecm.children_with(mdl, "Link") {
                if ecm.has(l, "CanonicalLink") { canon = l }
            }
            if canon == NULL_ENTITY {
                let links = ecm.descendants_with(mdl, "Link")
                if links.len() > 0 { canon = links[0] }
            }
            if canon == NULL_ENTITY or not self.link_body.has(canon) { continue }
            self.model_canon[mdl] = canon
            if not self.model_offset.has(mdl) {
                let p = world_pose(ecm, canon)
                let mp = world_pose(ecm, mdl)
                self.model_offset[mdl] = mp.inverse() * p
            }
        }
        let nv = max(1, m.nv)
        self._jp = [0.0] * (3 * nv)
        self._jr = [0.0] * (3 * nv)
    }

    fn _transfer(self, old: World, w: World) -> void {
        let om = old.model
        let m = w.model
        for (ji, name) in m.jnt_names.enumerate() {
            let oi = _index(om.jnt_names, name)
            if oi < 0 { continue }
            let t = m.jnt_type[ji]
            let nq = if t == JNT_FREE { 7 } elif t == JNT_BALL { 4 } else { 1 }
            let ndof = if t == JNT_FREE { 6 } elif t == JNT_BALL { 3 } else { 1 }
            for k in 0..nq { w.qpos[m.jnt_qposadr[ji] + k] = old.qpos[om.jnt_qposadr[oi] + k] }
            for k in 0..ndof { w.qvel[m.jnt_dofadr[ji] + k] = old.qvel[om.jnt_dofadr[oi] + k] }
        }
        w.time = old.time
    }

    #: The engine world (built on first use).
    pub fn engine(self, ecm: Ecm) -> World {
        if self.world is null { self.build(ecm) }
        return self.world ?? (throw RuntimeError("unreachable"))
    }

    pub fn update(self, info: UpdateInfo, ecm: Ecm) -> void {
        let w = self.engine(ecm)
        if ecm.has(ecm.world(), "RebuildPhysics") {
            ecm.unset(ecm.world(), "RebuildPhysics")
            self.build(ecm)
        }
        self._resets(ecm)
        if info.paused or info.dt <= 0.0 {
            self._read_back(ecm, 0.0)
            return
        }
        self._commands(ecm)
        let ww = self.world ?? w
        ww.run(1)
        ww.sync()
        self.steps += 1
        self._read_back(ecm, info.dt)
        self._clear(ecm)
    }

    pub fn reset(self, info: UpdateInfo, ecm: Ecm) -> void {
        let w = self.engine(ecm)
        w.reset()
        w.sync()
        self._prev_lin = {}
        self._prev_ang = {}
        self._read_back(ecm, 0.0)
    }

    fn _resets(self, ecm: Ecm) -> void {
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let m = w.model
        var touched = false
        for j in ecm.each(["JointPositionReset"]) {
            let jm = self.joint_map.get(j)
            if jm is not null {
                let vals: list[float] = ecm.get(j, "JointPositionReset") ?? []
                for (k, ji) in (jm ?? _JointMap()).joints.enumerate() {
                    if k < vals.len() { w.qpos[m.jnt_qposadr[ji]] = vals[k] }
                }
                touched = true
            }
            ecm.unset(j, "JointPositionReset")
        }
        for j in ecm.each(["JointVelocityReset"]) {
            let jm = self.joint_map.get(j)
            if jm is not null {
                let vals: list[float] = ecm.get(j, "JointVelocityReset") ?? []
                for (k, ji) in (jm ?? _JointMap()).joints.enumerate() {
                    if k < vals.len() { w.qvel[m.jnt_dofadr[ji]] = vals[k] }
                }
            }
            ecm.unset(j, "JointVelocityReset")
        }
        for e in ecm.each(["WorldPoseCmd"]) {
            let target: Transform = ecm.get(e, "WorldPoseCmd") ?? Transform()
            ecm.unset(e, "WorldPoseCmd")
            if self._set_world_pose(ecm, e, target) { touched = true }
        }
        if touched { w.sync() }
    }

    fn _free_joint(self, ecm: Ecm, mdl: int) -> int {
        let canon = self.model_canon.get(mdl) ?? NULL_ENTITY
        if canon == NULL_ENTITY { return -1 }
        let b = self.link_body[canon]
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let m = w.model
        if m.body_jntnum[b] < 1 { return -1 }
        let ji = m.body_jntadr[b]
        return if m.jnt_type[ji] == JNT_FREE { ji } else { -1 }
    }

    fn _set_world_pose(self, ecm: Ecm, e: int, target: Transform) -> bool {
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let m = w.model
        var mdl = e
        var link_t = target
        if ecm.has(e, "Model") {
            let off = self.model_offset.get(e) ?? Transform()
            link_t = target * off
        } elif ecm.has(e, "Link") {
            mdl = ecm.ancestor_with(e, "Model")
        } else {
            return false
        }
        let ji = self._free_joint(ecm, mdl)
        if ji < 0 {
            ecm.set(e, "Pose", if ecm.has(e, "Model") { target } else { link_t })
            return false
        }
        let a = m.jnt_qposadr[ji]
        w.qpos[a] = link_t.origin.x
        w.qpos[a + 1] = link_t.origin.y
        w.qpos[a + 2] = link_t.origin.z
        w.qpos[a + 3] = link_t.rotation.w
        w.qpos[a + 4] = link_t.rotation.x
        w.qpos[a + 5] = link_t.rotation.y
        w.qpos[a + 6] = link_t.rotation.z
        return true
    }

    fn _commands(self, ecm: Ecm) -> void {
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let m = w.model
        let nv = m.nv
        for k in 0..nv { w.qfrc_applied[k] = 0.0 }
        for j in ecm.each(["JointForceCmd"]) {
            let jm = self.joint_map.get(j)
            if jm is null { continue }
            let vals: list[float] = ecm.get(j, "JointForceCmd") ?? []
            for (k, ji) in (jm ?? _JointMap()).joints.enumerate() {
                if k < vals.len() { w.qfrc_applied[m.jnt_dofadr[ji]] += vals[k] }
            }
        }
        for j in ecm.each(["JointVelocityCmd"]) {
            let jm0 = self.joint_map.get(j)
            if jm0 is null { continue }
            let jm = jm0 ?? _JointMap()
            let vals: list[float] = ecm.get(j, "JointVelocityCmd") ?? []
            for (k, ji) in jm.joints.enumerate() {
                if k >= vals.len() { continue }
                let ai = if k < jm.actuators.len() { jm.actuators[k] } else { -1 }
                if ai >= 0 {
                    w.ctrl[ai] = vals[k]
                } else {
                    w.qvel[m.jnt_dofadr[ji]] = vals[k]
                }
            }
        }
        for mdl in ecm.each(["Model", "LinearVelocityCmd"]) {
            let ji = self._free_joint(ecm, mdl)
            if ji < 0 { continue }
            let v: list[float] = ecm.get(mdl, "LinearVelocityCmd") ?? [0.0, 0.0, 0.0]
            let canon = self.model_canon[mdl]
            let q = _q(w, self.link_body[canon])
            let wv = q.rotate(Vector3(v[0], v[1], v[2]))
            let d = m.jnt_dofadr[ji]
            w.qvel[d] = wv.x
            w.qvel[d + 1] = wv.y
            w.qvel[d + 2] = wv.z
        }
        for mdl in ecm.each(["Model", "AngularVelocityCmd"]) {
            let ji = self._free_joint(ecm, mdl)
            if ji < 0 { continue }
            let v: list[float] = ecm.get(mdl, "AngularVelocityCmd") ?? [0.0, 0.0, 0.0]
            let d = m.jnt_dofadr[ji]
            w.qvel[d + 3] = v[0]
            w.qvel[d + 4] = v[1]
            w.qvel[d + 5] = v[2]
        }
        let jp = self._jp
        let jr = self._jr
        for l in ecm.each(["ExternalWorldWrenchCmd"]) {
            let b = self.link_body.get(l)
            if b is null { continue }
            let bi = b ?? 0
            let wr: Wrench = ecm.get(l, "ExternalWorldWrenchCmd") ?? Wrench()
            let f = wr.force
            let t = wr.torque
            if f[0] == 0.0 and
                f[1] == 0.0 and
                f[2] == 0.0 and
                t[0] == 0.0 and
                t[1] == 0.0 and
                t[2] == 0.0 {
                continue
            }
            w.body_jacobian(bi, w.xpos[3 * bi], w.xpos[3 * bi + 1], w.xpos[3 * bi + 2], jp, jr)
            for i in 0..nv {
                w.qfrc_applied[i] += jp[i] * f[0] +
                    jp[nv + i] * f[1] +
                    jp[2 * nv + i] * f[2] +
                    jr[i] * t[0] +
                    jr[nv + i] * t[1] +
                    jr[2 * nv + i] * t[2]
            }
        }
    }

    fn _clear(self, ecm: Ecm) -> void {
        for j in ecm.each(["JointForceCmd"]) {
            let vals: list[float] = ecm.get(j, "JointForceCmd") ?? []
            for k in 0..vals.len() { vals[k] = 0.0 }
        }
        for l in ecm.each(["ExternalWorldWrenchCmd"]) {
            let wr: Wrench = ecm.get(l, "ExternalWorldWrenchCmd") ?? Wrench()
            wr.clear()
        }
    }

    #: World (angular, linear) velocity of the origin of link entity `l`.
    pub fn link_velocity(self, l: int) -> list[float] {
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let b = self.link_body.get(l) ?? 0
        return w.point_velocity(b, w.xpos[3 * b:3 * b + 3])
    }

    fn _read_back(self, ecm: Ecm, dt: float) -> void {
        let w = self.world ?? (throw RuntimeError("unreachable"))
        let m = w.model
        let model_world: dict[int, Transform] = {}
        for (mdl, canon) in self.model_canon.items() {
            if ecm.get(mdl, "Static") == true { continue }
            let lt = body_transform(w, self.link_body[canon])
            let off = self.model_offset.get(mdl) ?? Transform()
            model_world[mdl] = lt * off.inverse()
        }
        for mdl in ecm.each(["Model"]) {
            let mw = model_world.get(mdl)
            if mw is null { continue }
            let parent = ecm.parent.get(mdl) ?? NULL_ENTITY
            var pw = Transform()
            if parent != NULL_ENTITY and not ecm.has(parent, "World") {
                pw = model_world.get(parent) ?? world_pose(ecm, parent)
            }
            ecm.set(mdl, "Pose", pw.inverse() * (mw ?? Transform()))
            if ecm.has(mdl, "WorldPose") { ecm.set(mdl, "WorldPose", mw ?? Transform()) }
        }
        for (l, b) in self.link_body.items() {
            let lt = body_transform(w, b)
            let mdl = ecm.parent.get(l) ?? NULL_ENTITY
            let mw = model_world.get(mdl)
            if mw is not null { ecm.set(l, "Pose", (mw ?? Transform()).inverse() * lt) }
            if ecm.has(l, "WorldPose") { ecm.set(l, "WorldPose", lt) }
            let want_vel = ecm.has(l, "WorldLinearVelocity") or
                ecm.has(l, "WorldAngularVelocity") or
                ecm.has(l, "LinearVelocity") or
                ecm.has(l, "AngularVelocity") or
                ecm.has(l, "WorldLinearAcceleration") or
                ecm.has(l, "LinearAcceleration") or
                ecm.has(l, "AngularAcceleration") or
                ecm.has(l, "WorldAngularAcceleration")
            if not want_vel { continue }
            let v = w.point_velocity(b, w.xpos[3 * b:3 * b + 3])
            let ang = v[0:3]
            let lin = v[3:6]
            let q = lt.rotation
            if ecm.has(l, "WorldLinearVelocity") { ecm.set(l, "WorldLinearVelocity", lin) }
            if ecm.has(l, "WorldAngularVelocity") { ecm.set(l, "WorldAngularVelocity", ang) }
            if ecm.has(l, "LinearVelocity") {
                let r = q.inverse().rotate(Vector3(lin[0], lin[1], lin[2]))
                ecm.set(l, "LinearVelocity", [r.x, r.y, r.z])
            }
            if ecm.has(l, "AngularVelocity") {
                let r = q.inverse().rotate(Vector3(ang[0], ang[1], ang[2]))
                ecm.set(l, "AngularVelocity", [r.x, r.y, r.z])
            }
            if dt > 0.0 {
                let pl = self._prev_lin.get(l) ?? lin
                let pa = self._prev_ang.get(l) ?? ang
                let la = [(lin[0] - pl[0]) / dt, (lin[1] - pl[1]) / dt, (lin[2] - pl[2]) / dt]
                let aa = [(ang[0] - pa[0]) / dt, (ang[1] - pa[1]) / dt, (ang[2] - pa[2]) / dt]
                if ecm.has(l, "WorldLinearAcceleration") {
                    ecm.set(l, "WorldLinearAcceleration", la)
                }
                if ecm.has(l, "WorldAngularAcceleration") {
                    ecm.set(l, "WorldAngularAcceleration", aa)
                }
                if ecm.has(l, "LinearAcceleration") {
                    let r = q.inverse().rotate(Vector3(la[0], la[1], la[2]))
                    ecm.set(l, "LinearAcceleration", [r.x, r.y, r.z])
                }
                if ecm.has(l, "AngularAcceleration") {
                    let r = q.inverse().rotate(Vector3(aa[0], aa[1], aa[2]))
                    ecm.set(l, "AngularAcceleration", [r.x, r.y, r.z])
                }
            }
            self._prev_lin[l] = lin
            self._prev_ang[l] = ang
        }
        for (j, jm) in self.joint_map.items() {
            if ecm.has(j, "JointPosition") {
                let out: list[float] = []
                for ji in jm.joints { out.push(w.qpos[m.jnt_qposadr[ji]]) }
                ecm.set(j, "JointPosition", out)
            }
            if ecm.has(j, "JointVelocity") {
                let out: list[float] = []
                for ji in jm.joints { out.push(w.qvel[m.jnt_dofadr[ji]]) }
                ecm.set(j, "JointVelocity", out)
            }
        }
    }
}
