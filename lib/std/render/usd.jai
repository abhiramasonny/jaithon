#: USD scenes for `std.render`: a reader for text layers (`.usda`) that builds meshes, UsdPreviewSurface
#: materials, transforms, cameras and lights in Z-up meters. Composition (references, payloads, inherits,
#: variants, instancing) is refused with an error rather than loaded partly.
from std.io import Path, read_bytes, read_file
from std.linalg import quat, transform, vec3
from std.render.camera import Intrinsics, quat_from_columns
from std.render.data import MaterialData, MeshData, ModelData, ModelPart, identity16, mul16
from std.render.scene import PointLight, Scene, SpotLight
from std.render.shapes import box, capsule, cone, cylinder, sphere
import std.math as math

const _NUM: int = 0
const _STR: int = 1
const _IDENT: int = 2
const _PATH: int = 3
const _ASSET: int = 4
const _PUNCT: int = 5
const _END: int = 6

class _Tok {
    pub let kind: int
    pub let text: str
    pub let num: float
    pub let line: int

    fn init(self, kind: int, text: str, num: float, line: int) {
        self.kind = kind
        self.text = text
        self.num = num
        self.line = line
    }
}

class _Ref {
    pub let kind: int
    pub let text: str

    fn init(self, kind: int, text: str) {
        self.kind = kind
        self.text = text
    }
}

fn _ident_char(c: str) -> bool {
    let o = ord(c)
    return o >= 48 and o <= 57 or
        o >= 65 and o <= 90 or
        o >= 97 and o <= 122 or
        c == "_" or
        c == ":" or
        c == "."
}

fn _tokens(text: str) -> list[_Tok] {
    var out: list[_Tok] = []
    let n = text.len()
    var i = 0
    var line = 1
    if text.starts_with("#usda") {
        while i < n and text[i] != "\n" { i += 1 }
    }
    while i < n {
        let c = text[i]
        if c == "\n" {
            line += 1
            i += 1
            continue
        }
        if c == " " or c == "\t" or c == "\r" {
            i += 1
            continue
        }
        if c == "#" {
            while i < n and text[i] != "\n" { i += 1 }
            continue
        }
        if c == "\"" or c == "'" {
            let triple = i + 2 < n and text[i + 1] == c and text[i + 2] == c
            let q = if triple { c + c + c } else { c }
            i += q.len()
            var s = ""
            var start = i
            while i < n and text[i:i + q.len()] != q {
                if text[i] == "\\" and i + 1 < n {
                    s += text[start:i]
                    let e = text[i + 1]
                    s += if e == "n" { "\n" } elif e == "t" { "\t" } else { e }
                    i += 2
                    start = i
                    continue
                }
                if text[i] == "\n" { line += 1 }
                i += 1
            }
            s += text[start:i]
            i += q.len()
            out.push(_Tok(_STR, s, 0.0, line))
            continue
        }
        if c == "@" {
            let triple = text[i:i + 3] == "@@@"
            let q = if triple { "@@@" } else { "@" }
            i += q.len()
            let start = i
            while i < n and text[i:i + q.len()] != q { i += 1 }
            out.push(_Tok(_ASSET, text[start:i], 0.0, line))
            i += q.len()
            continue
        }
        if c == "<" {
            let start = i + 1
            while i < n and text[i] != ">" { i += 1 }
            out.push(_Tok(_PATH, text[start:i], 0.0, line))
            i += 1
            continue
        }
        let o = ord(c)
        if o >= 48 and o <= 57 or
            c == "-" or
            c == "+" or
            c == "." and i + 1 < n and ord(text[i + 1]) >= 48 and ord(text[i + 1]) <= 57 {
            let start = i
            i += 1
            while i < n {
                let d = text[i]
                let od = ord(d)
                if od >= 48 and od <= 57 or d == "." or d == "e" or d == "E" {
                    i += 1
                } elif (d == "-" or d == "+") and (text[i - 1] == "e" or text[i - 1] == "E") {
                    i += 1
                } else {
                    break
                }
            }
            let word = text[start:i]
            if word == "-" and text[i:i + 3] == "inf" {
                i += 3
                out.push(_Tok(_NUM, "-inf", -1.0e30, line))
                continue
            }
            out.push(_Tok(_NUM, word, float(word), line))
            continue
        }
        if _ident_char(c) or c == "!" {
            let start = i
            while i < n and (_ident_char(text[i]) or text[i] == "!") { i += 1 }
            if text[i:i + 2] == "[]" { i += 2 }
            out.push(_Tok(_IDENT, text[start:i], 0.0, line))
            continue
        }
        out.push(_Tok(_PUNCT, c, 0.0, line))
        i += 1
    }
    out.push(_Tok(_END, "", 0.0, line))
    return out
}

#: One prim of a USD layer: its type, attribute values (with their metadata in `attr_meta`), relationship
#: targets, input connections and children.
pub class UsdPrim {
    pub let path: str
    pub let name: str
    pub let specifier: str
    pub let type_name: str
    pub var meta: dict[str, any]
    pub var attrs: dict[str, any]
    pub var attr_meta: dict[str, any]
    pub var rels: dict[str, any]
    pub var connections: dict[str, str]
    pub var children: list[UsdPrim]

    #: A prim.
    pub fn init(self, path: str, name: str, specifier: str, type_name: str) {
        self.path = path
        self.name = name
        self.specifier = specifier
        self.type_name = type_name
        self.meta = {}
        self.attrs = {}
        self.attr_meta = {}
        self.rels = {}
        self.connections = {}
        self.children = []
    }

    #: Attribute `name`, or `fallback` when the layer does not author it.
    pub fn get(self, name: str, fallback: any = null) -> any {
        return self.attrs.get(name) ?? fallback
    }
}

class _Parser {
    pub let toks: list[_Tok]
    pub var at: int
    pub let file: str

    fn init(self, toks: list[_Tok], file: str) {
        self.toks = toks
        self.at = 0
        self.file = file
    }

    fn peek(self) -> _Tok { return self.toks[self.at] }

    fn next(self) -> _Tok {
        let t = self.toks[self.at]
        if t.kind != _END { self.at += 1 }
        return t
    }

    fn fail(self, what: str) -> ValueError {
        let t = self.peek()
        return ValueError(f"{self.file}:{t.line}: {what} (at '{t.text}')")
    }

    fn at_tok(self, text: str) -> bool {
        let t = self.peek()
        return (t.kind == _PUNCT or t.kind == _IDENT) and t.text == text
    }

    fn expect(self, text: str) -> void {
        if not self.at_tok(text) { throw self.fail(f"expected '{text}'") }
        self.at += 1
    }

    fn value(self) -> any {
        let t = self.next()
        if t.kind == _NUM { return t.num }
        if t.kind == _STR { return t.text }
        if t.kind == _PATH { return _Ref(_PATH, t.text) }
        if t.kind == _ASSET { return _Ref(_ASSET, t.text) }
        if t.kind == _IDENT {
            if t.text == "true" { return true }
            if t.text == "false" { return false }
            if t.text == "None" { return null }
            if t.text == "inf" { return 1.0e30 }
            if t.text == "nan" { return 0.0 }
            return t.text
        }
        if t.text == "(" or t.text == "[" {
            let close = if t.text == "(" { ")" } else { "]" }
            var items: list[any] = []
            while not self.at_tok(close) {
                if self.peek().kind == _END { throw self.fail("unterminated list") }
                items.push(self.value())
                if self.at_tok(",") { self.at += 1 }
            }
            self.at += 1
            return items
        }
        if t.text == "{" { return self.dict() }
        throw self.fail("expected a value")
    }

    fn dict(self) -> dict[str, any] {
        var d: dict[str, any] = {}
        while not self.at_tok("}") {
            if self.peek().kind == _END { throw self.fail("unterminated dictionary") }
            if self.peek().kind == _NUM {
                let key = self.next().text
                self.expect(":")
                d[key] = self.value()
            } else {
                var key = self.next().text
                if not self.at_tok("=") { key = self.next().text }
                self.expect("=")
                d[key] = self.value()
            }
            if self.at_tok(",") or self.at_tok(";") { self.at += 1 }
        }
        self.at += 1
        return d
    }

    fn metadata(self) -> dict[str, any] {
        var m: dict[str, any] = {}
        self.expect("(")
        while not self.at_tok(")") {
            let t = self.peek()
            if t.kind == _END { throw self.fail("unterminated metadata") }
            if t.kind == _STR {
                self.at += 1
                m["doc"] = t.text
                continue
            }
            if t.text == ";" {
                self.at += 1
                continue
            }
            var key = self.next().text
            if key == "prepend" or
                key == "append" or
                key == "add" or
                key == "delete" or
                key == "reorder" {
                key = self.next().text
            }
            if key == "variants" or key == "customData" or key == "assetInfo" {
                if self.at_tok("=") { self.at += 1 }
                m[key] = self.value()
                continue
            }
            self.expect("=")
            m[key] = self.value()
        }
        self.at += 1
        return m
    }

    pub fn layer(self) -> list[any] {
        var meta: dict[str, any] = {}
        if self.at_tok("(") { meta = self.metadata() }
        var prims: list[UsdPrim] = []
        while self.peek().kind != _END { prims.push(self.prim("")) }
        return [meta, prims]
    }

    fn prim(self, parent: str) -> UsdPrim {
        let spec = self.next().text
        if spec != "def" and spec != "over" and spec != "class" {
            throw self.fail("expected def, over or class")
        }
        var type_name = ""
        if self.peek().kind == _IDENT { type_name = self.next().text }
        let nt = self.next()
        if nt.kind != _STR { throw self.fail("expected a prim name") }
        let p = UsdPrim(f"{parent}/{nt.text}", nt.text, spec, type_name)
        if self.at_tok("(") { p.meta = self.metadata() }
        self.expect("{")
        while not self.at_tok("}") {
            let t = self.peek()
            if t.kind == _END { throw self.fail("unterminated prim") }
            if t.text == "def" or t.text == "over" or t.text == "class" {
                p.children.push(self.prim(p.path))
            } elif t.text == "variantSet" {
                throw ValueError(
                    f"{self.file}:{t.line}: {p.path} has variant sets, which are not supported yet"
                )
            } elif t.text == "reorder" {
                self.at += 2
                self.expect("=")
                let _v = self.value()
            } elif t.text == ";" {
                self.at += 1
            } else {
                self.property(p)
            }
        }
        self.at += 1
        return p
    }

    fn property(self, p: UsdPrim) -> void {
        var t = self.next()
        while t.text == "custom" or
            t.text == "uniform" or
            t.text == "varying" or
            t.text == "config" or
            t.text == "prepend" or
            t.text == "append" or
            t.text == "delete" or
            t.text == "add" {
            t = self.next()
        }
        let is_rel = t.text == "rel"
        let name = self.next().text
        var val: any = null
        var has = false
        if self.at_tok("=") {
            self.at += 1
            val = self.value()
            has = true
        }
        var meta: dict[str, any] = {}
        if self.at_tok("(") { meta = self.metadata() }
        if is_rel {
            p.rels[name] = val
            return
        }
        if name.ends_with(".connect") {
            let target = if isinstance(val, list) { val[0] } else { val }
            if target is _Ref { p.connections[name[0:name.len() - 8]] = target.text }
            return
        }
        if name.ends_with(".timeSamples") {
            let base = name[0:name.len() - 12]
            var first: any = null
            var best = 1.0e30
            if isinstance(val, dict) {
                for (k, v) in val.items() {
                    if float(k) < best {
                        best = float(k)
                        first = v
                    }
                }
            }
            if base not in p.attrs { p.attrs[base] = first }
            return
        }
        if has { p.attrs[name] = val }
        if meta.len() > 0 { p.attr_meta[name] = meta }
    }
}

#: A camera from the stage, in Z-up meters: `matrix` is its row-major local-to-world 4x4 (USD camera axes:
#: looking down -Z with +Y up), lengths are in the layer's tenths of a unit as USD defines them.
pub class UsdCamera {
    pub let path: str
    pub let matrix: list[float]
    pub let focal_length: float
    pub let horizontal_aperture: float
    pub let vertical_aperture: float
    pub let near: float
    pub let far: float

    #: A camera.
    pub fn init(
        self,
        path: str,
        matrix: list[float],
        focal_length: float,
        horizontal_aperture: float,
        vertical_aperture: float,
        near: float,
        far: float
    ) {
        self.path = path
        self.matrix = matrix
        self.focal_length = focal_length
        self.horizontal_aperture = horizontal_aperture
        self.vertical_aperture = vertical_aperture
        self.near = near
        self.far = far
    }

    #: Pinhole intrinsics for an image of `width` x `height` pixels (square pixels; the horizontal
    #: aperture sets the field of view).
    pub fn intrinsics(self, width: int, height: int) -> Intrinsics {
        let f = float(width) * self.focal_length / self.horizontal_aperture
        return Intrinsics(
            width,
            height,
            f,
            f,
            (float(width) - 1.0) * 0.5,
            (float(height) - 1.0) * 0.5
        )
    }

    #: The `std.render` camera pose (body to world, X forward, Z up) this camera has.
    pub fn pose(self) -> transform {
        let m = self.matrix
        let ax = _unit(vec3(m[0], m[4], m[8]))
        let ay = _unit(vec3(m[1], m[5], m[9]))
        let az = _unit(vec3(m[2], m[6], m[10]))
        let fwd = az * -1.0
        let left = ax * -1.0
        return transform(quat_from_columns(fwd, left, ay), vec3(m[3], m[7], m[11]))
    }
}

#: A light from the stage: `kind` is its USD type (DistantLight, SphereLight, RectLight, DiskLight,
#: CylinderLight, DomeLight), `matrix` its local-to-world placement in Z-up meters, `radiance` the color
#: times intensity times 2^exposure.
pub class UsdLight {
    pub let path: str
    pub let kind: str
    pub let matrix: list[float]
    pub let radiance: list[float]
    pub let radius: float
    pub let angle: float
    pub let cone: float
    pub let texture: str

    #: A light.
    pub fn init(
        self,
        path: str,
        kind: str,
        matrix: list[float],
        radiance: list[float],
        radius: float,
        angle: float,
        cone: float,
        texture: str
    ) {
        self.path = path
        self.kind = kind
        self.matrix = matrix
        self.radiance = radiance
        self.radius = radius
        self.angle = angle
        self.cone = cone
        self.texture = texture
    }

    #: The direction the light shines (its -Z axis) in world space.
    pub fn direction(self) -> vec3 {
        let m = self.matrix
        return _unit(vec3(-m[2], -m[6], -m[10]))
    }

    #: The light's position in world space.
    pub fn position(self) -> vec3 { return vec3(self.matrix[3], self.matrix[7], self.matrix[11]) }
}

#: A loaded USD stage: renderable parts in `model` (Z-up meters), plus cameras, lights and the prim tree.
pub class UsdStage {
    pub let model: ModelData
    pub let cameras: list[UsdCamera]
    pub let lights: list[UsdLight]
    pub let prims: list[UsdPrim]
    pub let up_axis: str
    pub let meters_per_unit: float

    #: A stage.
    pub fn init(
        self,
        model: ModelData,
        cameras: list[UsdCamera],
        lights: list[UsdLight],
        prims: list[UsdPrim],
        up_axis: str,
        meters_per_unit: float
    ) {
        self.model = model
        self.cameras = cameras
        self.lights = lights
        self.prims = prims
        self.up_axis = up_axis
        self.meters_per_unit = meters_per_unit
    }

    #: The camera at prim path `path`, or null.
    pub fn camera(self, path: str) -> UsdCamera? {
        for c in self.cameras {
            if c.path == path { return c }
        }
        return null
    }

    #: Add the stage to `scene`: every part as a node, sphere, disk, rect and cylinder lights as point lights,
    #: lights with a shaping cone as spot lights, and the first distant light as the sun. Returns the nodes.
    pub fn add_to(self, scene: Scene) -> list[any] {
        let nodes = scene.add_model(self.model)
        var sun = false
        for l in self.lights {
            let r = l.radiance
            if l.kind == "DistantLight" {
                if sun { continue }
                sun = true
                let peak = max(r[0], max(r[1], r[2]), 1.0e-6)
                scene.sky.sun_direction = l.direction()
                scene.sky.sun_color = [r[0] / peak, r[1] / peak, r[2] / peak]
                scene.sky.sun_intensity = peak
                scene.update_sky()
            } elif l.kind == "SphereLight" or
                l.kind == "DiskLight" or
                l.kind == "RectLight" or
                l.kind == "CylinderLight" {
                let area = math.PI * max(l.radius, 0.01) * max(l.radius, 0.01)
                let peak = max(r[0], max(r[1], r[2]), 1.0e-9)
                let color = [r[0] / peak, r[1] / peak, r[2] / peak]
                if l.cone > 0.0 and l.cone < 180.0 {
                    let half = l.cone * math.PI / 180.0
                    let _i = scene.add_light(
                        SpotLight(
                            l.position(),
                            l.direction(),
                            color: color,
                            intensity: peak * area,
                            inner: half * 0.8,
                            outer: half,
                            radius: l.radius
                        )
                    )
                } else {
                    let _i = scene.add_light(
                        PointLight(
                            l.position(),
                            color: color,
                            intensity: peak * area,
                            radius: l.radius
                        )
                    )
                }
            }
        }
        return nodes
    }
}

fn _unit(v: vec3) -> vec3 {
    let l = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    return if l > 0.0 { v * (1.0 / l) } else { v }
}

fn _f(v: any, fallback: float) -> float {
    if v is float { return v }
    if v is int { return float(v) }
    if v is bool { return if v { 1.0 } else { 0.0 } }
    return fallback
}

fn _v3(v: any, fallback: list[float]) -> list[float] {
    if isinstance(v, list) and v.len() >= 3 { return [_f(v[0], 0.0), _f(v[1], 0.0), _f(v[2], 0.0)] }
    return fallback
}

fn _translate(x: float, y: float, z: float) -> list[float] {
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]
}

fn _scale(x: float, y: float, z: float) -> list[float] {
    return [x, 0.0, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 0.0, z, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn _rot(axis: int, deg: float) -> list[float] {
    let a = deg * math.PI / 180.0
    let c = math.cos(a)
    let s = math.sin(a)
    if axis == 0 {
        return [1.0, 0.0, 0.0, 0.0, 0.0, c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0]
    }
    if axis == 1 {
        return [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0]
    }
    return [c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn _quat16(w: float, x: float, y: float, z: float) -> list[float] {
    let l = math.sqrt(w * w + x * x + y * y + z * z)
    let a = w / l
    let b = x / l
    let c = y / l
    let d = z / l
    return [
        1.0 - 2.0 * (c * c + d * d),
        2.0 * (b * c - a * d),
        2.0 * (b * d + a * c),
        0.0,
        2.0 * (b * c + a * d),
        1.0 - 2.0 * (b * b + d * d),
        2.0 * (c * d - a * b),
        0.0,
        2.0 * (b * d - a * c),
        2.0 * (c * d + a * b),
        1.0 - 2.0 * (b * b + c * c),
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

fn _invert_rigid(m: list[float]) -> list[float] {
    var out = identity16()
    for r in 0..3 {
        for c in 0..3 { out[r * 4 + c] = m[c * 4 + r] }
    }
    for r in 0..3 {
        out[r * 4 + 3] = -(out[r * 4] * m[3] + out[r * 4 + 1] * m[7] + out[r * 4 + 2] * m[11])
    }
    return out
}

fn _op(p: UsdPrim, name: str) -> list[float] {
    let inv = name.starts_with("!invert!")
    let key = if inv { name[8:name.len()] } else { name }
    let v = p.attrs.get(key)
    if v is null { throw ValueError(f"{p.path}: xformOpOrder names {key}, which has no value") }
    let parts = key.split(":")
    let kind = parts[1]
    var m = identity16()
    if kind == "translate" {
        let t = _v3(v, [0.0, 0.0, 0.0])
        m = _translate(t[0], t[1], t[2])
    } elif kind == "scale" {
        let s = if isinstance(v, list) {
            _v3(v, [1.0, 1.0, 1.0])
        } else {
            [_f(v, 1.0), _f(v, 1.0), _f(v, 1.0)]
        }
        m = _scale(s[0], s[1], s[2])
    } elif kind == "orient" {
        m = _quat16(_f(v[0], 1.0), _f(v[1], 0.0), _f(v[2], 0.0), _f(v[3], 0.0))
    } elif kind == "rotateX" {
        m = _rot(0, _f(v, 0.0))
    } elif kind == "rotateY" {
        m = _rot(1, _f(v, 0.0))
    } elif kind == "rotateZ" {
        m = _rot(2, _f(v, 0.0))
    } elif kind.starts_with("rotate") and kind.len() == 9 {
        let order = kind[6:9]
        let a = _v3(v, [0.0, 0.0, 0.0])
        for k in 0..3 {
            let ax = if order[k] == "X" { 0 } elif order[k] == "Y" { 1 } else { 2 }
            m = mul16(_rot(ax, a[ax]), m)
        }
    } elif kind == "transform" {
        for r in 0..4 {
            for c in 0..4 { m[r * 4 + c] = _f(v[c][r], 0.0) }
        }
    } else {
        throw ValueError(f"{p.path}: unsupported transform op {key}")
    }
    if inv {
        if kind == "scale" {
            m = _scale(1.0 / m[0], 1.0 / m[5], 1.0 / m[10])
        } elif kind == "transform" {
            throw ValueError(f"{p.path}: inverted matrix ops are not supported")
        } else {
            m = _invert_rigid(m)
        }
    }
    return m
}

fn _local(p: UsdPrim) -> list[float] {
    var m = identity16()
    let order = p.attrs.get("xformOpOrder")
    if isinstance(order, list) {
        for name in order {
            if name == "!resetXformStack!" { continue }
            m = mul16(m, _op(p, name))
        }
    }
    return m
}

fn _resets(p: UsdPrim) -> bool {
    let order = p.attrs.get("xformOpOrder")
    if isinstance(order, list) {
        for name in order {
            if name == "!resetXformStack!" { return true }
        }
    }
    return false
}

fn _interp(p: UsdPrim, name: str, fallback: str) -> str {
    let m = p.attr_meta.get(name)
    if isinstance(m, dict) {
        let v = m.get("interpolation")
        if v is str { return v }
    }
    return fallback
}

class _Builder {
    pub let unit: float
    pub let file: str
    pub let base_dir: str
    pub let index: dict[str, UsdPrim]
    pub var parts: list[ModelPart]
    pub var cameras: list[UsdCamera]
    pub var lights: list[UsdLight]
    pub var materials: dict[str, MaterialData]
    pub var textures: dict[str, bytes?]

    fn init(self, file: str, base_dir: str, unit: float) {
        self.unit = unit
        self.file = file
        self.base_dir = base_dir
        self.index = {}
        self.parts = []
        self.cameras = []
        self.lights = []
        self.materials = {}
        self.textures = {}
    }

    pub fn register(self, p: UsdPrim) -> void {
        self.index[p.path] = p
        for c in p.children { self.register(c) }
    }

    fn refuse(self, p: UsdPrim) -> void {
        for key in ["references", "payload", "inherits", "specializes"] {
            if p.meta.get(key) is not null {
                throw ValueError(
                    f"{self.file}: {p.path} uses USD {key}, which this reader does not resolve; flatten the stage first (usdcat --flatten)"
                )
            }
        }
        if p.meta.get("variantSets") is not null or p.meta.get("variants") is not null {
            throw ValueError(
                f"{self.file}: {p.path} has variants, which this reader does not resolve; flatten the stage first"
            )
        }
        if p.meta.get("instanceable") == true {
            throw ValueError(
                f"{self.file}: {p.path} is instanceable, which this reader does not resolve; flatten the stage first"
            )
        }
    }

    pub fn walk(self, p: UsdPrim, parent: list[float], material: str?) -> void {
        if p.specifier != "def" { return }
        self.refuse(p)
        if p.meta.get("active") == false { return }
        if p.get("visibility") == "invisible" { return }
        let base = if _resets(p) { identity16() } else { parent }
        let world = mul16(base, _local(p))
        var mat = material
        let b = p.rels.get("material:binding")
        if b is _Ref {
            mat = b.text
        } elif isinstance(b, list) and b.len() > 0 and b[0] is _Ref {
            mat = b[0].text
        }
        let t = p.type_name
        if t == "Mesh" or
            t == "Cube" or
            t == "Sphere" or
            t == "Cylinder" or
            t == "Cone" or
            t == "Capsule" {
            let mesh = self.geometry(p)
            if mesh is not null {
                self.parts.push(ModelPart(mesh, self.material(p, mat), world))
            }
        } elif t == "Camera" {
            let cr = p.get("clippingRange")
            let clip = if isinstance(cr, list) and cr.len() >= 2 {
                [_f(cr[0], 0.1), _f(cr[1], 1000.0)]
            } else {
                [0.1, 1000.0]
            }
            self.cameras.push(
                UsdCamera(
                    p.path,
                    world,
                    _f(p.get("focalLength"), 50.0),
                    _f(p.get("horizontalAperture"), 20.955),
                    _f(p.get("verticalAperture"), 15.2908),
                    clip[0] * self.unit,
                    clip[1] * self.unit
                )
            )
        } elif t.ends_with("Light") {
            let color = _v3(p.get("inputs:color", p.get("color")), [1.0, 1.0, 1.0])
            let k = _f(p.get("inputs:intensity", p.get("intensity")), 1.0) *
                2.0 ** _f(p.get("inputs:exposure", p.get("exposure")), 0.0)
            let tex = p.get("inputs:texture:file", p.get("texture:file"))
            self.lights.push(UsdLight(p.path, t, world, [color[0] * k, color[1] * k, color[2] * k], _f(p.get("inputs:radius", p.get("radius")), 0.5) * self.unit, _f(p.get("inputs:angle", p.get("angle")), 0.53), _f(p.get("inputs:shaping:cone:angle", p.get("shaping:cone:angle")), 180.0), if tex is _Ref {
                self.resolve(tex.text)
            } else {
                ""
            }))
        }
        for c in p.children { self.walk(c, world, mat) }
    }

    fn resolve(self, asset: str) -> str {
        if asset.starts_with("/") or self.base_dir == "" { return asset }
        let a = if asset.starts_with("./") { asset[2:asset.len()] } else { asset }
        return f"{self.base_dir}/{a}"
    }

    fn geometry(self, p: UsdPrim) -> MeshData? {
        let t = p.type_name
        if t == "Mesh" { return self.mesh(p) }
        let axis = p.get("axis", "Z")
        var d = MeshData([], [])
        if t == "Cube" {
            let s = _f(p.get("size"), 2.0)
            d = box(s, s, s)
        } elif t == "Sphere" {
            d = sphere(_f(p.get("radius"), 1.0))
        } elif t == "Cylinder" {
            d = cylinder(_f(p.get("radius"), 1.0), _f(p.get("height"), 2.0))
        } elif t == "Capsule" {
            d = capsule(_f(p.get("radius"), 0.5), _f(p.get("height"), 1.0))
        } else {
            let h = _f(p.get("height"), 2.0)
            d = cone(_f(p.get("radius"), 1.0), h)
            _apply(d, _translate(0.0, 0.0, -h * 0.5))
        }
        if axis == "X" {
            _apply(d, _rot(1, 90.0))
        } elif axis == "Y" {
            _apply(d, _rot(0, -90.0))
        }
        return d
    }

    fn mesh(self, p: UsdPrim) -> MeshData? {
        let pts = p.get("points")
        let counts = p.get("faceVertexCounts")
        let idx = p.get("faceVertexIndices")
        if not isinstance(pts, list) or not isinstance(counts, list) or not isinstance(idx, list) {
            return null
        }
        let left = p.get("orientation") == "leftHanded"
        var nname = "normals"
        var nv = p.get("normals")
        if nv is null {
            nname = "primvars:normals"
            nv = p.get("primvars:normals")
        }
        let ni = _interp(p, nname, "vertex")
        let nidx = p.get(f"{nname}:indices")
        var uname = ""
        for cand in ["primvars:st", "primvars:st0", "primvars:UVMap", "primvars:uv", "primvars:map1"] {
            if uname == "" and isinstance(p.get(cand), list) { uname = cand }
        }
        let uv = if uname != "" { p.get(uname) } else { null }
        let ui = if uname != "" { _interp(p, uname, "vertex") } else { "" }
        let uidx = if uname != "" { p.get(f"{uname}:indices") } else { null }
        let expand = ni == "faceVarying" or
            ni == "uniform" or
            ui == "faceVarying" or
            ui == "uniform" or
            isinstance(nidx, list) or
            isinstance(uidx, list)
        var pos: list[float] = []
        var nrm: list[float] = []
        var tex: list[float] = []
        var tris: list[int] = []
        let has_n = isinstance(nv, list) and nv.len() > 0
        let has_u = isinstance(uv, list) and uv.len() > 0
        if not expand {
            for q in pts { pos.extend([_f(q[0], 0.0), _f(q[1], 0.0), _f(q[2], 0.0)]) }
            if has_n and nv.len() == pts.len() {
                for q in nv { nrm.extend([_f(q[0], 0.0), _f(q[1], 0.0), _f(q[2], 0.0)]) }
            }
            if has_u and uv.len() == pts.len() {
                for q in uv { tex.extend([_f(q[0], 0.0), 1.0 - _f(q[1], 0.0)]) }
            }
        }
        var corner = 0
        for (face, cnt) in counts.enumerate() {
            let n = int(cnt)
            var ids: list[int] = []
            for k in 0..n {
                let fv = corner + k
                let v = int(idx[fv])
                if expand {
                    let q = pts[v]
                    pos.extend([_f(q[0], 0.0), _f(q[1], 0.0), _f(q[2], 0.0)])
                    if has_n {
                        var j = if ni == "faceVarying" {
                            fv
                        } elif ni == "uniform" {
                            face
                        } elif ni == "constant" {
                            0
                        } else {
                            v
                        }
                        if isinstance(nidx, list) { j = int(nidx[j]) }
                        let w = nv[min(j, nv.len() - 1)]
                        nrm.extend([_f(w[0], 0.0), _f(w[1], 0.0), _f(w[2], 0.0)])
                    }
                    if has_u {
                        var j = if ui == "faceVarying" {
                            fv
                        } elif ui == "uniform" {
                            face
                        } elif ui == "constant" {
                            0
                        } else {
                            v
                        }
                        if isinstance(uidx, list) { j = int(uidx[j]) }
                        let w = uv[min(j, uv.len() - 1)]
                        tex.extend([_f(w[0], 0.0), 1.0 - _f(w[1], 0.0)])
                    }
                    ids.push(pos.len() // 3 - 1)
                } else {
                    ids.push(v)
                }
            }
            for k in 1..n - 1 {
                if left {
                    tris.extend([ids[0], ids[k + 1], ids[k]])
                } else {
                    tris.extend([ids[0], ids[k], ids[k + 1]])
                }
            }
            corner += n
        }
        let vc = pos.len() // 3
        let d = MeshData(pos, tris, if nrm.len() == vc * 3 {
            nrm
        } else {
            []
        }, if tex.len() == vc * 2 {
            tex
        } else {
            []
        })
        return d
    }

    fn texture(self, shader: UsdPrim?) -> bytes? {
        if shader is null { return null }
        let f = shader.get("inputs:file")
        if not f is _Ref { return null }
        let path = self.resolve(f.text)
        if path in self.textures { return self.textures[path] }
        var data: bytes? = null
        if Path(path).exists() { data = read_bytes(path) }
        self.textures[path] = data
        return data
    }

    fn source(self, shader: UsdPrim, input: str) -> UsdPrim? {
        let c = shader.connections.get(input)
        if c is null { return null }
        let cut = c.rfind(".")
        let path = if cut > c.rfind("/") { c[0:cut] } else { c }
        return self.index.get(path)
    }

    fn material(self, p: UsdPrim, binding: str?) -> MaterialData {
        let display = p.get("primvars:displayColor")
        var fallback = [0.8, 0.8, 0.8, 1.0]
        if isinstance(display, list) and display.len() > 0 {
            let c = if isinstance(display[0], list) { display[0] } else { display }
            fallback = [_f(c[0], 0.8), _f(c[1], 0.8), _f(c[2], 0.8), 1.0]
        }
        let b = binding
        if b is null { return MaterialData(p.name, fallback) }
        if b in self.materials { return self.materials[b] }
        let m = self.index.get(b)
        var out = MaterialData(b, fallback)
        if m is not null {
            var surface = m.connections.get("outputs:surface")
            if surface is null { surface = m.connections.get("outputs:displacement") }
            if surface is not null {
                let cut = surface.rfind(".")
                let shader = self.index.get(if cut > surface.rfind("/") {
                    surface[0:cut]
                } else {
                    surface
                })
                if shader is not null and shader.get("info:id") == "UsdPreviewSurface" {
                    out = self.preview(b, shader)
                }
            }
        }
        self.materials[b] = out
        return out
    }

    fn preview(self, name: str, s: UsdPrim) -> MaterialData {
        let base = _v3(s.get("inputs:diffuseColor"), [0.18, 0.18, 0.18])
        let opacity = _f(s.get("inputs:opacity"), 1.0)
        let m = MaterialData(
            name,
            [base[0], base[1], base[2], opacity],
            _f(s.get("inputs:metallic"), 0.0),
            _f(s.get("inputs:roughness"), 0.5),
            _v3(s.get("inputs:emissiveColor"), [0.0, 0.0, 0.0])
        )
        let diffuse = self.source(s, "inputs:diffuseColor")
        let tex = self.texture(diffuse)
        if tex is not null {
            m.base_color_texture = tex
            m.base_color = [1.0, 1.0, 1.0, opacity]
        }
        m.normal_texture = self.texture(self.source(s, "inputs:normal"))
        m.occlusion_texture = self.texture(self.source(s, "inputs:occlusion"))
        m.emissive_texture = self.texture(self.source(s, "inputs:emissiveColor"))
        if m.emissive_texture is not null { m.emissive = [1.0, 1.0, 1.0] }
        let rough = self.source(s, "inputs:roughness")
        let metal = self.source(s, "inputs:metallic")
        if rough is not null and metal is not null and rough.path == metal.path {
            let rc = s.connections.get("inputs:roughness") ?? ""
            let mc = s.connections.get("inputs:metallic") ?? ""
            if rc.ends_with("outputs:g") and mc.ends_with("outputs:b") {
                m.metallic_roughness_texture = self.texture(rough)
                m.metallic = 1.0
                m.roughness = 1.0
            }
        }
        let cutoff = _f(s.get("inputs:opacityThreshold"), 0.0)
        if cutoff > 0.0 {
            m.alpha_mode = "mask"
            m.alpha_cutoff = cutoff
        } elif opacity < 1.0 {
            m.alpha_mode = "blend"
        }
        m.ior = _f(s.get("inputs:ior"), 1.5)
        m.clearcoat = _f(s.get("inputs:clearcoat"), 0.0)
        m.clearcoat_roughness = _f(s.get("inputs:clearcoatRoughness"), 0.01)
        return m
    }
}

fn _apply(d: MeshData, m: list[float]) -> void {
    let n = d.positions.len() // 3
    for i in 0..n {
        let x = d.positions[i * 3]
        let y = d.positions[i * 3 + 1]
        let z = d.positions[i * 3 + 2]
        d.positions[i * 3] = m[0] * x + m[1] * y + m[2] * z + m[3]
        d.positions[i * 3 + 1] = m[4] * x + m[5] * y + m[6] * z + m[7]
        d.positions[i * 3 + 2] = m[8] * x + m[9] * y + m[10] * z + m[11]
        if d.normals.len() == n * 3 {
            let a = d.normals[i * 3]
            let b = d.normals[i * 3 + 1]
            let c = d.normals[i * 3 + 2]
            d.normals[i * 3] = m[0] * a + m[1] * b + m[2] * c
            d.normals[i * 3 + 1] = m[4] * a + m[5] * b + m[6] * c
            d.normals[i * 3 + 2] = m[8] * a + m[9] * b + m[10] * c
        }
    }
}

#: The prims of a `.usda` layer as text, without building anything.
pub fn parse_usda_prims(text: str, file: str = "<usda>") -> list[any] {
    return _Parser(_tokens(text), file).layer()
}

#: Build a stage from `.usda` text; asset paths resolve against `base_dir`.
pub fn parse_usda(text: str, base_dir: str = "", file: str = "<usda>") -> UsdStage {
    let layer = parse_usda_prims(text, file)
    let meta: dict[str, any] = layer[0]
    let prims: list[UsdPrim] = layer[1]
    let up = meta.get("upAxis") ?? "Y"
    let mpu = _f(meta.get("metersPerUnit"), 0.01)
    var root = _scale(mpu, mpu, mpu)
    if up == "Y" { root = mul16(_rot(0, 90.0), root) }
    let b = _Builder(file, base_dir, mpu)
    for p in prims { b.register(p) }
    for p in prims { b.walk(p, root, null) }
    return UsdStage(ModelData(b.parts, false), b.cameras, b.lights, prims, up, mpu)
}

#: Load a `.usda` file. Binary crate files (`.usdc`, and `.usd` files holding one) are refused with a hint to
#: convert them with `usdcat`.
pub fn load_usd(path: str) -> UsdStage {
    let data = read_bytes(path)
    if data.len() >= 8 and data[0] == 80 and data[1] == 88 and data[2] == 82 and data[3] == 45 {
        throw ValueError(
            f"{path} is a binary USD crate file; convert it to text with `usdcat {path} -o out.usda`"
        )
    }
    let p = Path(path)
    return parse_usda(read_file(path), p.parent().to_str(), path)
}
