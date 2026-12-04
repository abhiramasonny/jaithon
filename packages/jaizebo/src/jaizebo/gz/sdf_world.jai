#: SDF world to gz-sim entities: world, nested models, links, joints, collisions, visuals, sensors, lights and actors
#: with gz's component names and pose conventions; physics is built by the `phys.sdf` importer from the same file.
from std.io import Path
from std.xml import Element
from jairos.sdf import SdfLoader, Sdf, World, Model, Link, Joint, Pose, Plugin
from jairos.sdf.model import Light, Sensor
from jairos.tf2.math import Transform, Vector3, Quaternion
from ..phys.sdf import SdfImporter, default_model_paths
from ..phys.multibody import Builder
from .ecs import Ecm, NULL_ENTITY

#: A `<plugin>` to load and the entity it is attached to.
pub class PluginRef {
    pub var entity: int
    pub var filename: str
    pub var name: str
    pub var element: Element?

    pub fn init(self, entity: int, filename: str, name: str, element: Element?) {
        self.entity = entity
        self.filename = filename
        self.name = name
        self.element = element
    }
}

#: The result of loading a world: entities in `ecm`, the physics `builder`, the plugins in document order and
#: the loader's `issues`.
pub class LoadedWorld {
    pub var world: int
    pub var name: str
    pub var builder: Builder
    pub var plugins: list[PluginRef]
    pub var issues: list[str]
    pub var path: str
    pub var element: Element?

    pub fn init(self, world: int, name: str, builder: Builder, path: str) {
        self.world = world
        self.name = name
        self.builder = builder
        self.plugins = []
        self.issues = []
        self.path = path
        self.element = null
    }
}

fn _tf(p: Pose) -> Transform { return p.transform() }

#: Float text of child `tag` of `el`, or `fallback`.
pub fn child_float(el: Element?, tag: str, fallback: float) -> float {
    if el is null { return fallback }
    let c = (el ?? (throw RuntimeError("unreachable"))).find(tag)
    if c is null { return fallback }
    return c.text.strip().to_float() ?? fallback
}

#: Text of child `tag` of `el`, or `fallback`.
pub fn child_text(el: Element?, tag: str, fallback: str = "") -> str {
    if el is null { return fallback }
    let c = (el ?? (throw RuntimeError("unreachable"))).find(tag)
    if c is null { return fallback }
    return c.text.strip()
}

#: Boolean text of child `tag` of `el` ("true"/"1"), or `fallback`.
pub fn child_bool(el: Element?, tag: str, fallback: bool) -> bool {
    let t = child_text(el, tag, "").lower()
    if t == "true" or t == "1" { return true }
    if t == "false" or t == "0" { return false }
    return fallback
}

#: Whitespace-separated floats of child `tag`, or `fallback` when absent or short of `n`.
pub fn child_floats(el: Element?, tag: str, n: int, fallback: list[float]) -> list[float] {
    let t = child_text(el, tag, "")
    if t == "" { return fallback }
    let out: list[float] = []
    for part in t.split() {
        let v = part.to_float()
        if v is null { return fallback }
        out.push(v ?? 0.0)
    }
    if out.len() < n { return fallback }
    return out
}

#: An SDF `<pose>` element's text as a transform (`x y z r p y`, or `x y z qw qx qy qz` with `rotation_format`).
pub fn parse_pose(el: Element?) -> Transform {
    if el is null { return Transform() }
    let e = el ?? (throw RuntimeError("unreachable"))
    let vals: list[float] = []
    for part in e.text.split() { vals.push(part.to_float() ?? 0.0) }
    while vals.len() < 6 { vals.push(0.0) }
    let origin = Vector3(vals[0], vals[1], vals[2])
    if (e.get("rotation_format") ?? "") == "quat_xyzw" and vals.len() >= 7 {
        return Transform(origin, Quaternion(vals[3], vals[4], vals[5], vals[6]))
    }
    var r = vals[3]
    var p = vals[4]
    var y = vals[5]
    if (e.get("degrees") ?? "") == "true" {
        r = r * 3.141592653589793 / 180.0
        p = p * 3.141592653589793 / 180.0
        y = y * 3.141592653589793 / 180.0
    }
    return Transform(origin, Quaternion.from_rpy(r, p, y))
}

#: Builds the entity tree of a world in an `Ecm`.
pub class WorldLoader {
    pub var model_paths: list[str]
    pub var issues: list[str]
    var ecm: Ecm
    var out: LoadedWorld?

    pub fn init(self, model_paths: list[str] = []) {
        self.model_paths = model_paths
        self.issues = []
        self.ecm = Ecm()
        self.out = null
    }

    #: Load the world (or the models, wrapped in a world named `default`) in SDF file `path` into `ecm`.
    pub fn load(self, path: str, ecm: Ecm) -> LoadedWorld {
        self.ecm = ecm
        let paths = default_model_paths(path, self.model_paths)
        let loader = SdfLoader(paths)
        let sdf = loader.load(path)
        let importer = SdfImporter(paths)
        let builder = importer.load(path)
        let w = sdf.world()
        let name = if w is not null {
            (w ?? (throw RuntimeError("unreachable"))).name
        } else {
            "default"
        }
        let we = ecm.create(NULL_ENTITY)
        ecm.set(we, "World", true)
        ecm.set(we, "Name", name)
        let lw = LoadedWorld(we, name, builder, path)
        self.out = lw
        for msg in importer.issues { lw.issues.push(msg) }
        if w is not null {
            let world = w ?? (throw RuntimeError("unreachable"))
            lw.element = world.element
            self._world(world, we, lw)
        } else {
            ecm.set(we, "Gravity", builder.gravity[:])
            ecm.set(
                we,
                "Physics",
                {"max_step_size": builder.timestep, "real_time_factor": 1.0, "type": "ode"}
            )
            let models: list[Model] = sdf.models
            for m in models { self._model(m, we, m.pose.transform(), m.is_static, null) }
        }
        for msg in self.issues { lw.issues.push(msg) }
        return lw
    }

    fn _issue(self, msg: str) -> void {
        if not self.issues.contains(msg) { self.issues.push(msg) }
    }

    fn _plugins_of(self, entity: int, plugins: list[Plugin]) -> void {
        let lw = self.out ?? (throw RuntimeError("load first"))
        for p in plugins { lw.plugins.push(PluginRef(entity, p.filename, p.name, p.element)) }
    }

    fn _include_plugins(self, entity: int, inc: Element?) -> void {
        if inc is null { return }
        let lw = self.out ?? (throw RuntimeError("load first"))
        for c in (inc ?? (throw RuntimeError("unreachable"))).find_all("plugin") {
            lw.plugins.push(PluginRef(entity, c.get("filename") ?? "", c.get("name") ?? "", c))
        }
    }

    fn _world(self, w: World, we: int, lw: LoadedWorld) -> void {
        let ecm = self.ecm
        ecm.set(we, "Gravity", w.gravity[:])
        ecm.set(we, "MagneticField", w.magnetic_field[:])
        let el = w.element
        let atm = el.find("atmosphere")
        ecm.set(we, "Atmosphere", {"type": if atm is null {
            "adiabatic"
        } else {
            (atm ?? el).get("type") ?? "adiabatic"
        }, "temperature": child_float(atm, "temperature", 288.15), "pressure": child_float(atm, "pressure", 101325.0), "temperature_gradient": child_float(atm, "temperature_gradient", -0.0065)})
        if w.spherical_coordinates.len() > 0 {
            ecm.set(we, "SphericalCoordinates", w.spherical_coordinates)
        }
        let ph = if w.physics.len() > 0 { w.physics[0] } else { null }
        ecm.set(we, "Physics", {"max_step_size": if ph is not null {
            (ph ?? (throw RuntimeError("unreachable"))).max_step_size
        } else {
            0.001
        }, "real_time_factor": if ph is not null {
            (ph ?? (throw RuntimeError("unreachable"))).real_time_factor
        } else {
            1.0
        }, "type": if ph is not null {
            (ph ?? (throw RuntimeError("unreachable"))).kind
        } else {
            "ode"
        }})
        let wind = el.find("wind")
        if wind is not null {
            ecm.set(we, "Wind", child_floats(wind, "linear_velocity", 3, [0.0, 0.0, 0.0]))
        }
        if w.scene is not null { ecm.set(we, "Scene", w.scene) }
        ecm.set(we, "SdfElement", el)
        for l in w.lights { self._light(l, we) }
        let includes: list[Element?] = []
        for c in el.children {
            if c.name == "model" { includes.push(null) }
            if c.name == "include" { includes.push(c) }
        }
        for (i, m) in w.models.enumerate() {
            let inc = if i < includes.len() { includes[i] } else { null }
            self._model(m, we, w.model_pose(m.name), m.is_static, inc)
        }
        for c in el.find_all("actor") { self._actor(c, we) }
        self._plugins_of(we, w.plugins)
    }

    fn _light(self, l: Light, parent: int) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Light", true)
        ecm.set(e, "Name", l.name)
        ecm.set(e, "Pose", _tf(l.pose))
        ecm.set(e, "LightType", l.kind)
        ecm.set(e, "LightSpec", l)
        ecm.set(e, "SdfElement", l.element)
        return e
    }

    fn _actor(self, el: Element, parent: int) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Actor", true)
        ecm.set(e, "Name", el.get("name") ?? "actor")
        ecm.set(e, "Pose", parse_pose(el.find("pose")))
        ecm.set(e, "SdfElement", el)
        let lw = self.out ?? (throw RuntimeError("load first"))
        for c in el.find_all("plugin") {
            lw.plugins.push(PluginRef(e, c.get("filename") ?? "", c.get("name") ?? "", c))
        }
        return e
    }

    fn _model(self, m: Model, parent: int, pose: Transform, is_static: bool, inc: Element?) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Model", true)
        ecm.set(e, "Name", m.name)
        ecm.set(e, "Pose", pose)
        ecm.set(e, "Static", is_static)
        ecm.set(e, "SelfCollide", m.self_collide)
        ecm.set(e, "SdfElement", m.element)
        if m.uri != "" { ecm.set(e, "SourceUri", m.uri) }
        for l in m.links { self._link(m, l, e) }
        for j in m.joints { self._joint(m, j, e) }
        for n in m.models {
            self._model(n, e, m.pose_in_model(n.name), is_static or n.is_static, null)
        }
        if m.canonical_link != "" {
            let c = ecm.child_by_name(e, m.canonical_link, ["Link"])
            if c != NULL_ENTITY { ecm.set(c, "CanonicalLink", true) }
        }
        self._plugins_of(e, m.plugins)
        self._include_plugins(e, inc)
        return e
    }

    fn _local(self, m: Model, link: str, p: Pose) -> Transform {
        if p.relative_to == "" or p.relative_to == link { return _tf(p) }
        return m.pose_in_model(link).inverse() * m.pose_in_model(p.relative_to) * _tf(p)
    }

    fn _link(self, m: Model, l: Link, parent: int) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Link", true)
        ecm.set(e, "Name", l.name)
        ecm.set(e, "Pose", m.pose_in_model(l.name))
        ecm.set(e, "SdfElement", l.element)
        ecm.set(e, "Gravity", l.gravity)
        ecm.set(e, "Kinematic", l.kinematic)
        ecm.set(e, "WindMode", child_bool(l.element, "enable_wind", false))
        if l.inertial is not null {
            let i = l.inertial ?? (throw RuntimeError("unreachable"))
            ecm.set(
                e,
                "Inertial",
                {
                    "mass": i.mass,
                    "pose": _tf(i.pose),
                    "ixx": i.ixx,
                    "iyy": i.iyy,
                    "izz": i.izz,
                    "ixy": i.ixy,
                    "ixz": i.ixz,
                    "iyz": i.iyz,
                }
            )
        } else {
            ecm.set(
                e,
                "Inertial",
                {
                    "mass": 1.0,
                    "pose": Transform(),
                    "ixx": 1.0,
                    "iyy": 1.0,
                    "izz": 1.0,
                    "ixy": 0.0,
                    "ixz": 0.0,
                    "iyz": 0.0,
                }
            )
        }
        for c in l.collisions {
            let ce = ecm.create(e)
            ecm.set(ce, "Collision", true)
            ecm.set(ce, "Name", c.name)
            ecm.set(ce, "Pose", self._local(m, l.name, c.pose))
            if c.geometry is not null { ecm.set(ce, "Geometry", c.geometry) }
            ecm.set(ce, "SdfElement", c.element)
            ecm.set(ce, "LaserRetro", child_float(c.element, "laser_retro", 0.0))
        }
        for v in l.visuals {
            let ve = ecm.create(e)
            ecm.set(ve, "Visual", true)
            ecm.set(ve, "Name", v.name)
            ecm.set(ve, "Pose", self._local(m, l.name, v.pose))
            if v.geometry is not null { ecm.set(ve, "Geometry", v.geometry) }
            if v.material is not null { ecm.set(ve, "Material", v.material) }
            ecm.set(ve, "CastShadows", v.cast_shadows)
            ecm.set(ve, "Transparency", child_float(v.element, "transparency", 0.0))
            ecm.set(ve, "LaserRetro", child_float(v.element, "laser_retro", 0.0))
            ecm.set(ve, "SdfElement", v.element)
            let lw = self.out ?? (throw RuntimeError("load first"))
            for pc in v.element.find_all("plugin") {
                lw.plugins.push(PluginRef(ve, pc.get("filename") ?? "", pc.get("name") ?? "", pc))
            }
        }
        for s in l.sensors { self._sensor(m, l.name, s, e) }
        for le in l.element.find_all("light") {
            let lt = Light(le.get("name") ?? "", le.get("type") ?? "point", le)
            lt.pose.translation = parse_pose(le.find("pose")).origin
            lt.pose.rotation = parse_pose(le.find("pose")).rotation
            self._light(lt, e)
        }
        return e
    }

    fn _sensor(self, m: Model, link: str, s: Sensor, parent: int) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Sensor", true)
        ecm.set(e, "Name", s.name)
        ecm.set(e, "Pose", self._local(m, link, s.pose))
        ecm.set(e, "SensorType", s.kind)
        ecm.set(e, "UpdateRate", s.update_rate)
        ecm.set(e, "SensorTopic", s.topic)
        ecm.set(e, "AlwaysOn", s.always_on)
        ecm.set(e, "SdfElement", s.element)
        let lw = self.out ?? (throw RuntimeError("load first"))
        for c in s.element.find_all("plugin") {
            lw.plugins.push(PluginRef(e, c.get("filename") ?? "", c.get("name") ?? "", c))
        }
        return e
    }

    fn _joint(self, m: Model, j: Joint, parent: int) -> int {
        let ecm = self.ecm
        let e = ecm.create(parent)
        ecm.set(e, "Joint", true)
        ecm.set(e, "Name", j.name)
        ecm.set(e, "JointType", j.kind)
        ecm.set(e, "ParentLinkName", j.parent)
        ecm.set(e, "ChildLinkName", j.child)
        ecm.set(e, "SdfElement", j.element)
        var pose = Transform()
        try {
            pose = m.resolve_pose(j.name, j.child)
        } catch err: ValueError {
            self._issue(f"joint {j.name}: {err.message}")
        }
        ecm.set(e, "Pose", pose)
        if j.axis is not null { ecm.set(e, "JointAxis", j.axis) }
        if j.axis2 is not null { ecm.set(e, "JointAxis2", j.axis2) }
        ecm.set(e, "ThreadPitch", child_float(j.element, "thread_pitch", 1.0))
        for se in j.element.find_all("sensor") {
            let s = Sensor(se.get("name") ?? "", se.get("type") ?? "", se)
            let pe = parse_pose(se.find("pose"))
            s.pose.translation = pe.origin
            s.pose.rotation = pe.rotation
            s.update_rate = child_float(se, "update_rate", 0.0)
            s.topic = child_text(se, "topic", "")
            s.always_on = child_bool(se, "always_on", false)
            let sen = ecm.create(e)
            ecm.set(sen, "Sensor", true)
            ecm.set(sen, "Name", s.name)
            ecm.set(sen, "Pose", pe)
            ecm.set(sen, "SensorType", s.kind)
            ecm.set(sen, "UpdateRate", s.update_rate)
            ecm.set(sen, "SensorTopic", s.topic)
            ecm.set(sen, "AlwaysOn", s.always_on)
            ecm.set(sen, "SdfElement", se)
        }
        return e
    }
}

#: Load SDF file `path` into `ecm` (a fresh one when omitted).
pub fn load_world(path: str, ecm: Ecm, model_paths: list[str] = []) -> LoadedWorld {
    return WorldLoader(model_paths).load(path, ecm)
}
