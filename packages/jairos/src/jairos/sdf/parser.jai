#: Parse SDFormat files into the `jairos.sdf` model, resolving `<include>` through `model://` paths and merging like sdformat.
from std.io import read_file, Path
from std.math import PI
from std.os import env as os_env
from std.xml import Element, XmlError, parse as parse_xml
from jairos.tf2.math import Vector3, Quaternion
from .model import SdfError, Pose, Geometry, Material, Visual, Collision, Inertial, Plugin, Sensor, Light, Link, JointAxis, Joint, Frame
from .model import Model, Physics, World, Sdf

let _RESOURCE_VARS = [
    "GZ_SIM_RESOURCE_PATH",
    "IGN_GAZEBO_RESOURCE_PATH",
    "SDF_PATH",
    "GAZEBO_MODEL_PATH",
]

class _Bad extends ValueError {
    pub var line: int

    fn init(self, message: str, line: int) {
        super(message)
        self.line = line
    }
}

fn _text(el: Element, tag: str, fallback: str = "") -> str {
    let c = el.find(tag)
    if c is null { return fallback }
    return c.text.strip()
}

fn _bool(text: str, fallback: bool) -> bool {
    let t = text.strip().lower()
    if t == "true" or t == "1" { return true }
    if t == "false" or t == "0" { return false }
    return fallback
}

fn _number(text: str, line: int) -> float {
    let v = text.strip().to_float()
    if v is null { throw _Bad(f"`{text.strip()}` is not a number", line) }
    return v
}

fn _floats(text: str, count: int, line: int) -> list[float] {
    let parts = text.split()
    if parts.len() != count {
        throw _Bad(f"expected {count} numbers, found {parts.len()} in `{text.strip()}`", line)
    }
    var out: list[float] = []
    for p in parts { out.push(_number(p, line)) }
    return out
}

fn _float_child(el: Element, tag: str, fallback: float) -> float {
    let c = el.find(tag)
    if c is null { return fallback }
    return _number(c.text, c.line)
}

fn _list_child(el: Element, tag: str, count: int, fallback: list[float]) -> list[float] {
    let c = el.find(tag)
    if c is null { return fallback }
    return _floats(c.text, count, c.line)
}

fn _pose(el: Element) -> Pose {
    let p = el.find("pose")
    if p is null { return Pose() }
    let relative = (p.get("relative_to") ?? p.get("frame")) ?? ""
    let text = p.text.strip()
    if text == "" { return Pose(null, null, relative) }
    let parts = text.split()
    let degrees = _bool(p.get("degrees") ?? "false", false)
    let format = p.get("rotation_format") ?? "euler_rpy"
    if format == "quat_xyzw" {
        let v = _floats(text, 7, p.line)
        return Pose(
            Vector3(v[0], v[1], v[2]),
            Quaternion(v[3], v[4], v[5], v[6]).normalized(),
            relative
        )
    }
    if parts.len() != 6 {
        throw _Bad(f"a pose needs 6 numbers, found {parts.len()} in `{text}`", p.line)
    }
    let v = _floats(text, 6, p.line)
    let scale = if degrees { PI / 180.0 } else { 1.0 }
    return Pose(
        Vector3(v[0], v[1], v[2]),
        Quaternion.from_rpy(v[3] * scale, v[4] * scale, v[5] * scale),
        relative
    )
}

fn _geometry(el: Element) -> Geometry? {
    let g = el.find("geometry")
    if g is null or g.children.len() == 0 { return null }
    let shape = g.children[0]
    let out = Geometry(shape.name, shape)
    if shape.name == "box" {
        out.size = _list_child(shape, "size", 3, [1.0, 1.0, 1.0])
    } elif shape.name == "sphere" {
        out.radius = _float_child(shape, "radius", 1.0)
    } elif shape.name == "cylinder" or shape.name == "capsule" or shape.name == "cone" {
        out.radius = _float_child(shape, "radius", 1.0)
        out.length = _float_child(shape, "length", 1.0)
    } elif shape.name == "ellipsoid" {
        out.size = _list_child(shape, "radii", 3, [1.0, 1.0, 1.0])
    } elif shape.name == "plane" {
        out.normal = _list_child(shape, "normal", 3, [0.0, 0.0, 1.0])
        out.size2 = _list_child(shape, "size", 2, [1.0, 1.0])
    } elif shape.name == "mesh" {
        out.uri = _text(shape, "uri")
        out.scale = _list_child(shape, "scale", 3, [1.0, 1.0, 1.0])
    }
    return out
}

fn _color(el: Element, tag: str) -> list[float]? {
    let c = el.find(tag)
    if c is null { return null }
    if c.text.split().len() == 3 { return _floats(c.text, 3, c.line) + [1.0] }
    return _floats(c.text, 4, c.line)
}

fn _plugin(el: Element) -> Plugin {
    return Plugin(el.get("name") ?? "", el.get("filename") ?? "", el)
}

fn _sensor(el: Element) -> Sensor {
    let s = Sensor(el.get("name") ?? "", el.get("type") ?? "", el)
    s.pose = _pose(el)
    s.update_rate = _float_child(el, "update_rate", 0.0)
    s.topic = _text(el, "topic")
    s.always_on = _bool(_text(el, "always_on"), false)
    s.frame_id = _text(el, "gz_frame_id", _text(el, "ignition_frame_id"))
    return s
}

fn _link(el: Element) -> Link {
    let l = Link(el.get("name") ?? "", el)
    l.pose = _pose(el)
    l.gravity = _bool(_text(el, "gravity"), true)
    l.self_collide = _bool(_text(el, "self_collide"), false)
    l.kinematic = _bool(_text(el, "kinematic"), false)
    let inertial = el.find("inertial")
    if inertial is not null {
        let i = Inertial()
        i.pose = _pose(inertial)
        i.mass = _float_child(inertial, "mass", 1.0)
        let t = inertial.find("inertia")
        if t is not null {
            i.ixx = _float_child(t, "ixx", 1.0)
            i.ixy = _float_child(t, "ixy", 0.0)
            i.ixz = _float_child(t, "ixz", 0.0)
            i.iyy = _float_child(t, "iyy", 1.0)
            i.iyz = _float_child(t, "iyz", 0.0)
            i.izz = _float_child(t, "izz", 1.0)
        }
        l.inertial = i
    }
    for c in el.children {
        if c.name == "visual" {
            let v = Visual(c.get("name") ?? "", c)
            v.pose = _pose(c)
            v.geometry = _geometry(c)
            v.cast_shadows = _bool(_text(c, "cast_shadows"), true)
            let m = c.find("material")
            if m is not null {
                let mat = Material(m)
                mat.ambient = _color(m, "ambient")
                mat.diffuse = _color(m, "diffuse")
                mat.specular = _color(m, "specular")
                mat.emissive = _color(m, "emissive")
                v.material = mat
            }
            l.visuals.push(v)
        } elif c.name == "collision" {
            let col = Collision(c.get("name") ?? "", c)
            col.pose = _pose(c)
            col.geometry = _geometry(c)
            l.collisions.push(col)
        } elif c.name == "sensor" {
            l.sensors.push(_sensor(c))
        }
    }
    return l
}

fn _axis(el: Element) -> JointAxis {
    let a = JointAxis(el)
    let xyz = el.find("xyz")
    if xyz is not null {
        a.xyz = _floats(xyz.text, 3, xyz.line)
        a.expressed_in = xyz.get("expressed_in") ?? ""
    }
    let limit = el.find("limit")
    if limit is not null {
        a.lower = _float_child(limit, "lower", -1e16)
        a.upper = _float_child(limit, "upper", 1e16)
        a.effort = _float_child(limit, "effort", -1.0)
        a.velocity = _float_child(limit, "velocity", -1.0)
    }
    let dynamics = el.find("dynamics")
    if dynamics is not null {
        a.damping = _float_child(dynamics, "damping", 0.0)
        a.friction = _float_child(dynamics, "friction", 0.0)
    }
    return a
}

fn _joint(el: Element) -> Joint {
    let j = Joint(
        el.get("name") ?? "",
        el.get("type") ?? "",
        _text(el, "parent"),
        _text(el, "child"),
        el
    )
    if j.kind == "" { throw _Bad(f"joint [{j.name}] has no type", el.line) }
    j.pose = _pose(el)
    let axis = el.find("axis")
    if axis is not null { j.axis = _axis(axis) }
    let axis2 = el.find("axis2")
    if axis2 is not null { j.axis2 = _axis(axis2) }
    return j
}

fn _light(el: Element) -> Light {
    let l = Light(el.get("name") ?? "", el.get("type") ?? "", el)
    l.pose = _pose(el)
    l.cast_shadows = _bool(_text(el, "cast_shadows"), false)
    l.diffuse = _list_child(el, "diffuse", 4, l.diffuse)
    l.specular = _list_child(el, "specular", 4, l.specular)
    l.direction = _list_child(el, "direction", 3, l.direction)
    return l
}

#: Loads SDF files and resolves `model://` and `file://` URIs against `model_paths`.
#:
#: `model_paths` lists directories holding one directory per model; the colon-separated environment variables
#: `GZ_SIM_RESOURCE_PATH`, `IGN_GAZEBO_RESOURCE_PATH`, `SDF_PATH` and `GAZEBO_MODEL_PATH` are appended.
#:
#: ```
#: let sdf = SdfLoader(["/models"]).load("/models/x500/model.sdf")
#: sdf.model()?.link("rotor_0")
#: ```
pub class SdfLoader {
    pub var model_paths: list[str]
    #: Called as `uri_resolver(uri, base_dir)` for URIs with a scheme other than `model://` and `file://` (Fuel's
    #: `https://`); returns a local file or directory, or null.
    pub var uri_resolver: (fn(str, str) -> str?)?
    var depth: int

    pub fn init(
        self,
        model_paths: list[str]? = null,
        uri_resolver: (fn(str, str) -> str?)? = null
    ) {
        self.model_paths = model_paths ?? []
        self.uri_resolver = uri_resolver
        self.depth = 0
        for name in _RESOURCE_VARS {
            for p in (os_env(name) ?? "").split(":") {
                if p != "" and not self.model_paths.contains(p) { self.model_paths.push(p) }
            }
        }
    }

    fn model_dir(self, name: str) -> str? {
        for p in self.model_paths {
            let dir = Path(p).join(name)
            if dir.is_dir() { return dir.to_str() }
        }
        return null
    }

    fn model_file(self, dir: str) -> str {
        let config = Path(dir).join("model.config")
        if config.exists() {
            try {
                let root = parse_xml(config.read_text())
                var chosen = ""
                for s in root.find_all("sdf") {
                    if s.text.strip() != "" { chosen = s.text.strip() }
                }
                if chosen != "" and Path(dir).join(chosen).exists() {
                    return Path(dir).join(chosen).to_str()
                }
            } catch e: XmlError {
                throw SdfError(
                    f"cannot read {config.to_str()}: {e.message}",
                    config.to_str(),
                    e.line
                )
            }
        }
        return Path(dir).join("model.sdf").to_str()
    }

    #: The file a URI names: `model://name[/path]` through the model paths, `file://path`, or a relative or absolute path or bare model name; null when nothing matches.
    pub fn resolve_uri(self, uri: str, base_dir: str = ".") -> str? {
        let text = uri.strip()
        if text.starts_with("model://") {
            let rest = text.slice(8, text.len())
            let at = rest.find("/")
            let name = if at < 0 { rest } else { rest.slice(0, at) }
            let dir = self.model_dir(name)
            if dir is null { return null }
            if at < 0 or at == rest.len() - 1 { return self.model_file(dir) }
            let inner = Path(dir).join(rest.slice(at + 1, rest.len()))
            return if inner.exists() { inner.to_str() } else { null }
        }
        if text.starts_with("file://") {
            let path = text.slice(7, text.len())
            if Path(path).exists() { return path }
            let relative = Path(base_dir).join(path)
            return if relative.exists() { relative.to_str() } else { null }
        }
        if text.contains("://") {
            let r = self.uri_resolver
            if r is null { return null }
            let found = r(text, base_dir)
            if found is null { return null }
            let f = found ?? ""
            return if Path(f).is_dir() { self.model_file(f) } else { f }
        }
        if Path(text).is_absolute() { return if Path(text).exists() { text } else { null } }
        let relative = Path(base_dir).join(text)
        if relative.exists() and relative.is_file() { return relative.to_str() }
        let dir = self.model_dir(text)
        if dir is not null { return self.model_file(dir) }
        return null
    }

    fn include_model(self, inc: Element, base_dir: str, file: str) -> Model {
        let uri = _text(inc, "uri")
        if uri == "" { throw SdfError("an <include> needs a <uri>", file, inc.line) }
        let path = self.resolve_uri(uri, base_dir) ?? (throw SdfError(f"Unable to find uri[{uri}]", file, inc.line))
        if self.depth > 20 {
            throw SdfError(f"includes nested too deeply at {uri}", file, inc.line)
        }
        self.depth += 1
        let sdf = self.load(path)
        self.depth -= 1
        let model = sdf.model() ?? (throw SdfError(f"{path} holds no model", file, inc.line))
        model.uri = uri
        let name = _text(inc, "name")
        if name != "" { model.name = name }
        if inc.find("pose") is not null { model.pose = _pose(inc) }
        let fixed = inc.find("static")
        if fixed is not null { model.is_static = _bool(fixed.text, false) }
        return model
    }

    fn merge(self, into: Model, inc: Model, file: str, line: int) -> void {
        let frame_name = f"_merged__{inc.name}__model__"
        let frame = Frame(frame_name, inc.canonical_link)
        frame.pose = Pose(inc.pose.translation, inc.pose.rotation, if inc.pose.relative_to == "" {
            "__model__"
        } else {
            inc.pose.relative_to
        })
        for l in inc.links {
            if into.link(l.name) is not null {
                throw SdfError(
                    f"link with non-unique name [{l.name}] merged into model [{into.name}]",
                    file,
                    line
                )
            }
            if l.pose.relative_to == "" or l.pose.relative_to == "__model__" {
                l.pose.relative_to = frame_name
            }
            into.links.push(l)
        }
        for j in inc.joints {
            if into.joint(j.name) is not null {
                throw SdfError(
                    f"joint with non-unique name [{j.name}] merged into model [{into.name}]",
                    file,
                    line
                )
            }
            if j.pose.relative_to == "__model__" { j.pose.relative_to = frame_name }
            into.joints.push(j)
        }
        into.frames.push(frame)
        for f in inc.frames {
            if f.pose.relative_to == "__model__" { f.pose.relative_to = frame_name }
            into.frames.push(f)
        }
        for m in inc.models {
            if m.pose.relative_to == "" or m.pose.relative_to == "__model__" {
                m.pose.relative_to = frame_name
            }
            into.models.push(m)
        }
        for p in inc.plugins { into.plugins.push(p) }
    }

    fn model_from(self, el: Element, base_dir: str, file: str) -> Model {
        let model = Model(el.get("name") ?? "", el)
        model.pose = _pose(el)
        model.is_static = _bool(_text(el, "static"), false)
        model.self_collide = _bool(_text(el, "self_collide"), false)
        for c in el.children {
            if c.name == "link" {
                model.links.push(_link(c))
            } elif c.name == "joint" {
                model.joints.push(_joint(c))
            } elif c.name == "frame" {
                let f = Frame(c.get("name") ?? "", c.get("attached_to") ?? "")
                f.pose = _pose(c)
                model.frames.push(f)
            } elif c.name == "plugin" {
                model.plugins.push(_plugin(c))
            } elif c.name == "model" {
                model.models.push(self.model_from(c, base_dir, file))
            } elif c.name == "include" {
                let inc = self.include_model(c, base_dir, file)
                if _bool(c.get("merge") ?? "false", false) {
                    self.merge(model, inc, file, c.line)
                } else {
                    model.models.push(inc)
                }
            }
        }
        for j in model.joints {
            if model.link(j.name) is not null { j.name = j.name + "_joint" }
        }
        model.canonical_link = el.get("canonical_link") ?? (if model.links.len() > 0 {
            model.links[0].name
        } else {
            ""
        })
        return model
    }

    fn world_from(self, el: Element, base_dir: str, file: str) -> World {
        let w = World(el.get("name") ?? "default", el)
        w.gravity = _list_child(el, "gravity", 3, w.gravity)
        w.magnetic_field = _list_child(el, "magnetic_field", 3, w.magnetic_field)
        let atmosphere = el.find("atmosphere")
        if atmosphere is not null { w.atmosphere = atmosphere.get("type") ?? "adiabatic" }
        w.scene = el.find("scene")
        let sc = el.find("spherical_coordinates")
        if sc is not null {
            w.spherical_coordinates = {
                "surface_model": _text(sc, "surface_model", "EARTH_WGS84"),
                "world_frame_orientation": _text(sc, "world_frame_orientation", "ENU"),
                "latitude_deg": _float_child(sc, "latitude_deg", 0.0),
                "longitude_deg": _float_child(sc, "longitude_deg", 0.0),
                "elevation": _float_child(sc, "elevation", 0.0),
                "heading_deg": _float_child(sc, "heading_deg", 0.0),
            }
        }
        for c in el.children {
            if c.name == "physics" {
                let p = Physics(c)
                p.name = c.get("name") ?? ""
                p.kind = c.get("type") ?? "ode"
                p.max_step_size = _float_child(c, "max_step_size", 0.001)
                p.real_time_factor = _float_child(c, "real_time_factor", 1.0)
                p.real_time_update_rate = _float_child(c, "real_time_update_rate", 1000.0)
                w.physics.push(p)
            } elif c.name == "light" {
                w.lights.push(_light(c))
            } elif c.name == "model" {
                w.models.push(self.model_from(c, base_dir, file))
            } elif c.name == "include" {
                w.models.push(self.include_model(c, base_dir, file))
            } elif c.name == "plugin" {
                w.plugins.push(_plugin(c))
            }
        }
        return w
    }

    #: Parse the SDF `text`; relative URIs resolve against `base_dir`.
    pub fn parse(self, text: str, base_dir: str = ".", file: str = "") -> Sdf {
        var root: Element? = null
        try {
            root = parse_xml(text)
        } catch e: XmlError {
            throw SdfError(e.message, file, e.line)
        }
        return self.sdf_from(root ?? (throw SdfError("no root element", file, 0)), base_dir, file)
    }

    fn sdf_from(self, root: Element, base_dir: str, file: str) -> Sdf {
        if root.name != "sdf" {
            throw SdfError(f"the root element is <{root.name}>, expected <sdf>", file, root.line)
        }
        let sdf = Sdf(root.get("version") ?? "", root)
        try {
            for c in root.children {
                if c.name == "model" {
                    sdf.models.push(self.model_from(c, base_dir, file))
                } elif c.name == "world" {
                    sdf.worlds.push(self.world_from(c, base_dir, file))
                } elif c.name == "include" {
                    sdf.models.push(self.include_model(c, base_dir, file))
                }
            }
        } catch e: _Bad {
            throw SdfError(e.message, file, e.line)
        }
        return sdf
    }

    #: Read and parse the SDF file at `path`.
    pub fn load(self, path: str) -> Sdf {
        return self.parse(read_file(path), Path(path).parent().to_str(), path)
    }
}
