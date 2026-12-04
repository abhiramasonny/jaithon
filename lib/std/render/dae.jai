#: Minimal Collada (.dae) loader: triangle, polylist and polygon meshes, common-profile colors
#: and the visual scene's node tree, scaled to meters.
from std.io import Path, read_bytes, read_file
from std.math import cos, radians, sin
from std.render.data import MaterialData, MeshData, ModelData, ModelPart, identity16, mul16

#: Load a Collada file; diffuse texture images resolve against its directory.
pub fn load_dae(path: str) -> ModelData {
    return parse_dae(read_file(path), Path(path).parent().to_str())
}

#: Parse Collada XML text; positions and node translations are converted to meters. With `base_dir`, a
#: diffuse `<texture>` loads its `library_images` file (relative to `base_dir`) as the base color texture.
pub fn parse_dae(text: str, base_dir: str? = null) -> ModelData {
    let root = _parse_xml(text)
    let asset = root.child("asset")
    var meter = 1.0
    var up = "Y_UP"
    if asset is not null {
        let a = asset ?? root
        let unit = a.child("unit")
        if unit is not null { meter = float((unit ?? a).attrs.get("meter") ?? "1") }
        let axis = a.child("up_axis")
        if axis is not null { up = (axis ?? a).text.strip() }
    }
    let effects = _effects(root, _images(root), base_dir)
    let materials = _materials(root, effects)
    let geometries = _geometries(root, meter)
    var base = identity16()
    if up == "X_UP" {
        base = [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    }
    var parts: list[ModelPart] = []
    let scene = _visual_scene(root)
    if scene is not null {
        for node in (scene ?? root).all("node") {
            _visit(node, base, geometries, materials, meter, parts)
        }
    } else {
        for (_, prims) in geometries.items() {
            for prim in prims {
                parts.push(
                    ModelPart(
                        prim.mesh,
                        materials.get(prim.symbol) ?? MaterialData(prim.symbol),
                        base
                    )
                )
            }
        }
    }
    return ModelData(parts, up == "Y_UP")
}

class _Element {
    pub var tag: str
    pub var attrs: dict[str, str]
    pub var children: list[_Element]
    pub var text: str

    fn init(self, tag: str, attrs: dict[str, str]) {
        self.tag = tag
        self.attrs = attrs
        self.children = []
        self.text = ""
    }

    #: The first child element named `tag`.
    pub fn child(self, tag: str) -> _Element? {
        for c in self.children {
            if c.tag == tag { return c }
        }
        return null
    }

    #: Every child element named `tag`.
    pub fn all(self, tag: str) -> list[_Element] {
        return [c for c in self.children if c.tag == tag]
    }

    #: The `id` attribute, or an empty string.
    pub fn id(self) -> str { return self.attrs.get("id") ?? "" }
}

class _Prim {
    pub var mesh: MeshData
    pub var symbol: str

    fn init(self, mesh: MeshData, symbol: str) {
        self.mesh = mesh
        self.symbol = symbol
    }
}

fn _local_name(name: str) -> str {
    let colon = name.find(":")
    if colon >= 0 { return name.slice(colon + 1, name.len()) }
    return name
}

fn _parse_attrs(body: str) -> dict[str, str] {
    var attrs: dict[str, str] = {}
    var i = 0
    let n = body.len()
    while i < n {
        let eq = body.find("=", i)
        if eq < 0 { break }
        let name = body.slice(i, eq).strip()
        var q = eq + 1
        while q < n and body[q] != "\"" and body[q] != "'" { q += 1 }
        if q >= n { break }
        let close = body.find(body[q], q + 1)
        if close < 0 { break }
        attrs[_local_name(name)] = _unescape(body.slice(q + 1, close))
        i = close + 1
    }
    return attrs
}

fn _unescape(text: str) -> str {
    if text.find("&") < 0 { return text }
    return text.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace(
        "&amp;",
        "&"
    )
}

fn _parse_xml(text: str) -> _Element {
    let root = _Element("", {})
    var stack = [root]
    var texts: list[list[str]] = [[]]
    var i = 0
    let n = text.len()
    while i < n {
        let lt = text.find("<", i)
        let end = if lt < 0 { n } else { lt }
        if end > i { texts[-1].push(text.slice(i, end)) }
        if lt < 0 { break }
        if text.starts_with("<!--", lt) {
            let close = text.find("-->", lt + 4)
            i = if close < 0 { n } else { close + 3 }
            continue
        }
        if text.starts_with("<![CDATA[", lt) {
            let close = text.find("]]>", lt + 9)
            let stop = if close < 0 { n } else { close }
            texts[-1].push(text.slice(lt + 9, stop))
            i = if close < 0 { n } else { close + 3 }
            continue
        }
        let gt = text.find(">", lt + 1)
        if gt < 0 { break }
        i = gt + 1
        let first = text[lt + 1]
        if first == "?" or first == "!" { continue }
        if first == "/" {
            if stack.len() > 1 {
                stack[-1].text = _unescape("".join(texts[-1]))
                stack.pop()
                texts.pop()
            }
            continue
        }
        let self_closing = text[gt - 1] == "/"
        let inner = text.slice(lt + 1, if self_closing { gt - 1 } else { gt })
        var cut = 0
        while cut < inner.len() and not inner[cut].is_space() { cut += 1 }
        let element = _Element(
            _local_name(inner.slice(0, cut)),
            _parse_attrs(inner.slice(cut, inner.len()))
        )
        stack[-1].children.push(element)
        if not self_closing {
            stack.push(element)
            texts.push([])
        }
    }
    return root.child("COLLADA") ?? root
}

fn _numbers(text: str) -> list[float] { return [float(w) for w in text.split()] }

fn _ints(text: str) -> list[int] { return [int(w) for w in text.split()] }

fn _ref(url: str) -> str { return if url.starts_with("#") { url.slice(1, url.len()) } else { url } }

fn _color(holder: _Element?) -> list[float]? {
    if holder is null { return null }
    let color = (holder ?? _Element("", {})).child("color")
    if color is null { return null }
    let values = _numbers((color ?? _Element("", {})).text)
    if values.len() < 3 { return null }
    return [values[0], values[1], values[2], if values.len() >= 4 { values[3] } else { 1.0 }]
}

fn _images(root: _Element) -> dict[str, str] {
    var out: dict[str, str] = {}
    let library = root.child("library_images")
    if library is null { return out }
    for image in (library ?? root).all("image") {
        let init = image.child("init_from")
        if init is null { continue }
        let at = init ?? root
        let nested = at.child("ref")
        let file = if nested is not null { (nested ?? at).text.strip() } else { at.text.strip() }
        out[image.id()] = file
    }
    return out
}

fn _texture_file(profile: _Element, sampler: str, images: dict[str, str]) -> str? {
    if images.has(sampler) { return images[sampler] }
    var params: dict[str, _Element] = {}
    for p in profile.all("newparam") { params[p.attrs.get("sid") ?? ""] = p }
    var key = sampler
    for _hop in 0..4 {
        let p = params.get(key)
        if p is null { return images.get(key) }
        let param = p ?? profile
        let s2d = param.child("sampler2D")
        if s2d is not null {
            let src = (s2d ?? param).child("source")
            if src is not null {
                key = (src ?? param).text.strip()
                continue
            }
            let inst = (s2d ?? param).child("instance_image")
            if inst is not null { return images.get(_ref((inst ?? param).attrs.get("url") ?? "")) }
            return null
        }
        let surface = param.child("surface")
        if surface is not null {
            let init = (surface ?? param).child("init_from")
            if init is null { return null }
            return images.get((init ?? param).text.strip())
        }
        return null
    }
    return null
}

fn _effects(root: _Element, images: dict[str, str], base_dir: str?) -> dict[str, MaterialData] {
    var out: dict[str, MaterialData] = {}
    let library = root.child("library_effects")
    if library is null { return out }
    for effect in (library ?? root).all("effect") {
        let material = MaterialData(effect.attrs.get("name") ?? effect.id())
        let profile = effect.child("profile_COMMON")
        if profile is not null {
            let prof = profile ?? root
            let technique = prof.child("technique")
            if technique is not null {
                for shading in (technique ?? root).children {
                    let diffuse = _color(shading.child("diffuse"))
                    if diffuse is not null { material.base_color = diffuse ?? [] }
                    let emission = _color(shading.child("emission"))
                    if emission is not null {
                        let e = emission ?? []
                        material.emissive = [e[0], e[1], e[2]]
                    }
                    let shine = shading.child("shininess")
                    if shine is not null {
                        let f = (shine ?? root).child("float")
                        if f is not null {
                            let n = max(0.0, float((f ?? root).text.strip()))
                            material.roughness = min(1.0, max(0.05, (2.0 / (n + 2.0)) ** 0.5))
                        }
                    }
                    let holder = shading.child("diffuse")
                    if holder is null or base_dir is null { continue }
                    let tex = (holder ?? root).child("texture")
                    if tex is null { continue }
                    let file = _texture_file(prof, (tex ?? root).attrs.get("texture") ?? "", images)
                    if file is null { continue }
                    let name = (file ?? "").replace("file://", "")
                    let path = if Path(name).is_absolute() {
                        Path(name)
                    } else {
                        Path(base_dir ?? ".").join(name)
                    }
                    if path.is_file() {
                        material.base_color_texture = read_bytes(path.to_str())
                        material.base_color = [1.0, 1.0, 1.0, 1.0]
                    }
                }
            }
        }
        out[effect.id()] = material
    }
    return out
}

fn _materials(root: _Element, effects: dict[str, MaterialData]) -> dict[str, MaterialData] {
    var out: dict[str, MaterialData] = {}
    let library = root.child("library_materials")
    if library is null { return out }
    for material in (library ?? root).all("material") {
        let name = material.attrs.get("name") ?? material.id()
        let instance = material.child("instance_effect")
        var made = MaterialData(name)
        if instance is not null {
            let effect = effects.get(_ref((instance ?? root).attrs.get("url") ?? ""))
            if effect is not null {
                let e = effect ?? made
                made = MaterialData(name, e.base_color, e.metallic, e.roughness, e.emissive)
                made.base_color_texture = e.base_color_texture
            }
        }
        out[material.id()] = made
    }
    return out
}

class _Source {
    pub var values: list[float]
    pub var stride: int

    fn init(self, values: list[float], stride: int) {
        self.values = values
        self.stride = stride
    }
}

fn _source(element: _Element) -> _Source {
    let array = element.child("float_array")
    let values = if array is not null { _numbers((array ?? element).text) } else { [] }
    var stride = 1
    let common = element.child("technique_common")
    if common is not null {
        let accessor = (common ?? element).child("accessor")
        if accessor is not null { stride = int((accessor ?? element).attrs.get("stride") ?? "1") }
    }
    return _Source(values, stride)
}

class _Input {
    pub var semantic: str
    pub var source: _Source
    pub var offset: int

    fn init(self, semantic: str, source: _Source, offset: int) {
        self.semantic = semantic
        self.source = source
        self.offset = offset
    }
}

fn _geometries(root: _Element, meter: float) -> dict[str, list[_Prim]] {
    var out: dict[str, list[_Prim]] = {}
    let library = root.child("library_geometries")
    if library is null { return out }
    for geometry in (library ?? root).all("geometry") {
        let mesh = geometry.child("mesh")
        if mesh is null { continue }
        let m = mesh ?? root
        var sources: dict[str, _Source] = {}
        for s in m.all("source") { sources[s.id()] = _source(s) }
        var vertex_inputs: list[tuple[str, str]] = []
        let vertices = m.child("vertices")
        if vertices is not null {
            for input in (vertices ?? root).all("input") {
                vertex_inputs.push(
                    (input.attrs.get("semantic") ?? "", _ref(input.attrs.get("source") ?? ""))
                )
            }
        }
        var prims: list[_Prim] = []
        for element in m.children {
            if element.tag != "triangles" and
                element.tag != "polylist" and
                element.tag != "polygons" {
                continue
            }
            let prim = _primitive(element, sources, vertex_inputs, meter)
            if prim is not null { prims.push(prim ?? _Prim(MeshData([], []), "")) }
        }
        out[geometry.id()] = prims
    }
    return out
}

fn _primitive(
    element: _Element,
    sources: dict[str, _Source],
    vertex_inputs: list[tuple[str, str]],
    meter: float
) -> _Prim? {
    var inputs: list[_Input] = []
    var stride = 1
    var uv_set = -1
    for input in element.all("input") {
        let semantic = input.attrs.get("semantic") ?? ""
        let offset = int(input.attrs.get("offset") ?? "0")
        if offset + 1 > stride { stride = offset + 1 }
        if semantic == "VERTEX" {
            for (s, id) in vertex_inputs {
                let src = sources.get(id)
                if src is not null { inputs.push(_Input(s, src ?? _Source([], 1), offset)) }
            }
        } else {
            let src = sources.get(_ref(input.attrs.get("source") ?? ""))
            if src is null { continue }
            if semantic == "TEXCOORD" {
                let set = int(input.attrs.get("set") ?? "0")
                if uv_set >= 0 and set >= uv_set { continue }
                inputs = [x for x in inputs if x.semantic != "TEXCOORD"]
                uv_set = set
            }
            inputs.push(_Input(semantic, src ?? _Source([], 1), offset))
        }
    }
    var position: _Input? = null
    var normal: _Input? = null
    var texcoord: _Input? = null
    for input in inputs {
        if input.semantic == "POSITION" and position is null { position = input }
        if input.semantic == "NORMAL" and normal is null { normal = input }
        if input.semantic == "TEXCOORD" and texcoord is null { texcoord = input }
    }
    if position is null { return null }
    var polygons: list[list[int]] = []
    let ps = element.all("p")
    if element.tag == "polylist" {
        let vc = element.child("vcount")
        let counts = if vc is not null { _ints((vc ?? element).text) } else { [] }
        if ps.len() > 0 {
            let p = _ints(ps[0].text)
            var at = 0
            for count in counts {
                polygons.push(p[at:at + count * stride])
                at += count * stride
            }
        }
    } elif element.tag == "polygons" {
        for p in ps { polygons.push(_ints(p.text)) }
    } else {
        for p in ps {
            let values = _ints(p.text)
            var at = 0
            while at + 3 * stride <= values.len() {
                polygons.push(values[at:at + 3 * stride])
                at += 3 * stride
            }
        }
    }
    let pos = position ?? inputs[0]
    var positions: list[float] = []
    var normals: list[float] = []
    var uvs: list[float] = []
    var indices: list[int] = []
    var seen: dict[str, int] = {}
    for poly in polygons {
        var corners: list[int] = []
        var c = 0
        while c + stride <= poly.len() {
            let key = poly[c:c + stride]
            let name = str(key)
            let known = seen.get(name)
            if known is not null {
                corners.push(known ?? 0)
            } else {
                let index = positions.len() // 3
                _take(positions, pos, key, 3, meter)
                if normal is not null { _take(normals, normal ?? pos, key, 3, 1.0) }
                if texcoord is not null { _take(uvs, texcoord ?? pos, key, 2, 1.0) }
                seen[name] = index
                corners.push(index)
            }
            c += stride
        }
        for k in 1..corners.len() - 1 { indices.extend([corners[0], corners[k], corners[k + 1]]) }
    }
    for k in 0..uvs.len() // 2 { uvs[2 * k + 1] = 1.0 - uvs[2 * k + 1] }
    let mesh = MeshData(positions, indices, normals, uvs)
    mesh.ensure_normals()
    return _Prim(mesh, element.attrs.get("material") ?? "")
}

fn _take(out: list[float], input: _Input, key: list[int], width: int, scale: float) -> void {
    let src = input.source
    let at = key[input.offset] * src.stride
    for k in 0..width {
        out.push(if k < src.stride and at + k < src.values.len() {
            src.values[at + k] * scale
        } else {
            0.0
        })
    }
}

fn _visual_scene(root: _Element) -> _Element? {
    let library = root.child("library_visual_scenes")
    if library is null { return null }
    let scenes = (library ?? root).all("visual_scene")
    if scenes.len() == 0 { return null }
    let scene = root.child("scene")
    if scene is not null {
        let instance = (scene ?? root).child("instance_visual_scene")
        if instance is not null {
            let want = _ref((instance ?? root).attrs.get("url") ?? "")
            for s in scenes {
                if s.id() == want { return s }
            }
        }
    }
    return scenes[0]
}

fn _transform(element: _Element) -> list[float]? {
    let v = _numbers(element.text)
    if element.tag == "matrix" and v.len() == 16 { return v }
    if element.tag == "translate" and v.len() == 3 {
        return [1.0, 0.0, 0.0, v[0], 0.0, 1.0, 0.0, v[1], 0.0, 0.0, 1.0, v[2], 0.0, 0.0, 0.0, 1.0]
    }
    if element.tag == "scale" and v.len() == 3 {
        return [v[0], 0.0, 0.0, 0.0, 0.0, v[1], 0.0, 0.0, 0.0, 0.0, v[2], 0.0, 0.0, 0.0, 0.0, 1.0]
    }
    if element.tag == "rotate" and v.len() == 4 {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
        if len == 0.0 { return null }
        let x = v[0] / len
        let y = v[1] / len
        let z = v[2] / len
        let c = cos(radians(v[3]))
        let s = sin(radians(v[3]))
        let t = 1.0 - c
        return [
            t * x * x + c,
            t * x * y - s * z,
            t * x * z + s * y,
            0.0,
            t * x * y + s * z,
            t * y * y + c,
            t * y * z - s * x,
            0.0,
            t * x * z - s * y,
            t * y * z + s * x,
            t * z * z + c,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }
    return null
}

fn _visit(
    node: _Element,
    parent: list[float],
    geometries: dict[str, list[_Prim]],
    materials: dict[str, MaterialData],
    meter: float,
    out: list[ModelPart]
) -> void {
    var world = parent
    for element in node.children {
        let m = _transform(element)
        if m is not null { world = mul16(world, m ?? identity16()) }
    }
    var placed = [world[i] for i in 0..16]
    placed[3] *= meter
    placed[7] *= meter
    placed[11] *= meter
    for instance in node.all("instance_geometry") {
        let prims = geometries.get(_ref(instance.attrs.get("url") ?? ""))
        if prims is null { continue }
        var bound: dict[str, str] = {}
        let bind = instance.child("bind_material")
        if bind is not null {
            let common = (bind ?? node).child("technique_common")
            if common is not null {
                for im in (common ?? node).all("instance_material") {
                    bound[im.attrs.get("symbol") ?? ""] = _ref(im.attrs.get("target") ?? "")
                }
            }
        }
        for prim in prims ?? [] {
            let target = bound.get(prim.symbol) ?? prim.symbol
            let material = materials.get(target) ?? MaterialData(prim.symbol)
            out.push(ModelPart(prim.mesh, material, placed))
        }
    }
    for child in node.all("node") { _visit(child, world, geometries, materials, meter, out) }
}
