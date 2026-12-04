#: glTF 2.0 loader: binary `.glb` and JSON `.gltf` with embedded or external buffers, the default
#: scene's node tree flattened into placed parts with metallic-roughness materials.
from std.algo.codecs import base64_decode
from std.io import Path, read_bytes
from std.json import parse
from std.render.data import MaterialData, MeshData, ModelData, ModelPart, identity16, mul16

let _GLB_MAGIC = 0x46546C67
let _CHUNK_JSON = 0x4E4F534A
let _CHUNK_BIN = 0x004E4942
let _COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
let _SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
let _FORMATS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I"}

#: Load a `.glb` or `.gltf` file; buffers and images referenced by relative URI are read next to it.
pub fn load_gltf(path: str) -> ModelData {
    let data = read_bytes(path)
    let base_dir = Path(path).parent().to_str()
    if _is_glb(data) { return parse_glb(data, base_dir) }
    return parse_gltf(data.decode(), base_dir)
}

#: Parse binary glTF; `base_dir` resolves any external URIs the JSON chunk names.
pub fn parse_glb(data: bytes, base_dir: str = "") -> ModelData {
    if not _is_glb(data) { throw ValueError("parse_glb(): not a binary glTF file") }
    var json_text = ""
    var bin: bytes? = null
    var at = 12
    while at + 8 <= data.len() {
        let head = __prim__.bytes_unpack("II", data, at, 0)
        let length: int = head[0]
        let kind: int = head[1]
        let chunk = data.slice(at + 8, at + 8 + length)
        if kind == _CHUNK_JSON {
            json_text = chunk.decode()
        } elif kind == _CHUNK_BIN and bin is null {
            bin = chunk
        }
        at += 8 + length
    }
    if json_text == "" { throw ValueError("parse_glb(): no JSON chunk") }
    return _build(parse(json_text), bin, base_dir)
}

#: Parse JSON glTF text; `base_dir` resolves external buffer and image URIs.
pub fn parse_gltf(text: str, base_dir: str = "") -> ModelData {
    return _build(parse(text), null, base_dir)
}

fn _is_glb(data: bytes) -> bool {
    if data.len() < 12 { return false }
    let magic: int = __prim__.bytes_unpack("I", data, 0, 0)[0]
    return magic == _GLB_MAGIC
}

class _Doc {
    pub var json: dict[str, any]
    pub var buffers: list[bytes]
    pub var base_dir: str
    pub var materials: list[MaterialData]
    pub var meshes: dict[int, list[ModelPart]]

    fn init(self, json: dict[str, any], buffers: list[bytes], base_dir: str) {
        self.json = json
        self.buffers = buffers
        self.base_dir = base_dir
        self.materials = []
        self.meshes = {}
    }

    #: The top-level JSON array `key`, or an empty list.
    pub fn list_of(self, key: str) -> list[any] { return self.json.get(key) ?? [] }
}

fn _build(json: dict[str, any], bin: bytes?, base_dir: str) -> ModelData {
    var buffers: list[bytes] = []
    for buffer in json.get("buffers") ?? [] {
        let uri = buffer.get("uri")
        if uri is null {
            buffers.push(bin ?? __prim__.bytes_new([]))
        } else {
            buffers.push(_fetch(uri, base_dir))
        }
    }
    let doc = _Doc(json, buffers, base_dir)
    for m in doc.list_of("materials") { doc.materials.push(_material(doc, m)) }
    var parts: list[ModelPart] = []
    let nodes = doc.list_of("nodes")
    var roots: list[int] = []
    let scenes = doc.list_of("scenes")
    if scenes.len() > 0 {
        let scene: int = json.get("scene") ?? 0
        for n in scenes[scene].get("nodes") ?? [] { roots.push(n) }
    } else {
        var child = {}
        for node in nodes {
            for c in node.get("children") ?? [] { child[c] = true }
        }
        for i in 0..nodes.len() {
            if i not in child { roots.push(i) }
        }
    }
    for r in roots { _visit(doc, r, identity16(), parts) }
    return ModelData(parts, true)
}

fn _fetch(uri: str, base_dir: str) -> bytes {
    if uri.starts_with("data:") {
        let comma = uri.find(",")
        return __prim__.bytes_new(base64_decode(uri.slice(comma + 1, uri.len())))
    }
    return read_bytes(Path(base_dir).join(uri.replace("%20", " ")).to_str())
}

fn _floats(values: list[any]) -> list[float] { return [float(v) for v in values] }

fn _material(doc: _Doc, m: dict[str, any]) -> MaterialData {
    let pbr: dict[str, any] = m.get("pbrMetallicRoughness") ?? {}
    let material = MaterialData(
        m.get("name") ?? "",
        _floats(pbr.get("baseColorFactor") ?? [1.0, 1.0, 1.0, 1.0]),
        float(pbr.get("metallicFactor") ?? 1.0),
        float(pbr.get("roughnessFactor") ?? 1.0),
        _floats(m.get("emissiveFactor") ?? [0.0, 0.0, 0.0])
    )
    material.base_color_texture = _texture(doc, pbr.get("baseColorTexture"))
    material.metallic_roughness_texture = _texture(doc, pbr.get("metallicRoughnessTexture"))
    let normal = m.get("normalTexture")
    material.normal_texture = _texture(doc, normal)
    if normal is not null { material.normal_scale = float(normal.get("scale") ?? 1.0) }
    let occlusion = m.get("occlusionTexture")
    material.occlusion_texture = _texture(doc, occlusion)
    if occlusion is not null {
        material.occlusion_strength = float(occlusion.get("strength") ?? 1.0)
    }
    material.emissive_texture = _texture(doc, m.get("emissiveTexture"))
    material.alpha_mode = (m.get("alphaMode") ?? "OPAQUE").lower()
    material.alpha_cutoff = float(m.get("alphaCutoff") ?? 0.5)
    material.double_sided = m.get("doubleSided") ?? false
    let ext: dict[str, any] = m.get("extensions") ?? {}
    let cc = ext.get("KHR_materials_clearcoat")
    if cc is not null {
        material.clearcoat = float(cc.get("clearcoatFactor") ?? 0.0)
        material.clearcoat_roughness = float(cc.get("clearcoatRoughnessFactor") ?? 0.0)
    }
    let tr = ext.get("KHR_materials_transmission")
    if tr is not null { material.transmission = float(tr.get("transmissionFactor") ?? 0.0) }
    let ior = ext.get("KHR_materials_ior")
    if ior is not null { material.ior = float(ior.get("ior") ?? 1.5) }
    let strength = ext.get("KHR_materials_emissive_strength")
    if strength is not null {
        let k = float(strength.get("emissiveStrength") ?? 1.0)
        material.emissive = [
            material.emissive[0] * k,
            material.emissive[1] * k,
            material.emissive[2] * k,
        ]
    }
    return material
}

fn _texture(doc: _Doc, ref: dict[str, any]?) -> bytes? {
    if ref is null { return null }
    let textures = doc.list_of("textures")
    let index: int = ref.get("index") ?? -1
    if index < 0 or index >= textures.len() { return null }
    let source = textures[index].get("source")
    if source is null { return null }
    return _image(doc, source)
}

fn _image(doc: _Doc, index: int) -> bytes? {
    let images = doc.list_of("images")
    if index < 0 or index >= images.len() { return null }
    let image: dict[str, any] = images[index]
    let view = image.get("bufferView")
    if view is not null { return _view_bytes(doc, view) }
    let uri = image.get("uri")
    if uri is not null { return _fetch(uri, doc.base_dir) }
    return null
}

fn _view_bytes(doc: _Doc, index: int) -> bytes {
    let view: dict[str, any] = doc.list_of("bufferViews")[index]
    let start: int = view.get("byteOffset") ?? 0
    let length: int = view["byteLength"]
    return doc.buffers[view["buffer"]].slice(start, start + length)
}

fn _decode(buffer: bytes, component: int, start: int, count: int) -> list[any] {
    if component == 5126 { return __prim__.bytes_f32_le(buffer, start, count) }
    if component == 5121 { return buffer.slice(start, start + count).to_list() }
    return __prim__.bytes_unpack(f"{count}{_FORMATS[component]}", buffer, start, 0)[0]
}

fn _accessor(doc: _Doc, index: int) -> tuple[list[any], int] {
    let accessor: dict[str, any] = doc.list_of("accessors")[index]
    let count: int = accessor["count"]
    let width: int = _COMPONENTS[accessor["type"]]
    let component: int = accessor["componentType"]
    let view_index = accessor.get("bufferView")
    if view_index is null { return ([0.0 for _ in 0..count * width], width) }
    let view: dict[str, any] = doc.list_of("bufferViews")[view_index]
    let buffer = doc.buffers[view["buffer"]]
    let start: int = (view.get("byteOffset") ?? 0) + (accessor.get("byteOffset") ?? 0)
    let element = width * _SIZES[component]
    let stride: int = view.get("byteStride") ?? element
    if count == 0 { return ([], width) }
    if stride == element { return (_decode(buffer, component, start, count * width), width) }
    var out: list[any] = []
    for i in 0..count { out.extend(_decode(buffer, component, start + i * stride, width)) }
    return (out, width)
}

fn _float_attribute(doc: _Doc, index: int, want: int) -> list[float] {
    let accessor: dict[str, any] = doc.list_of("accessors")[index]
    let (values, width) = _accessor(doc, index)
    let component: int = accessor["componentType"]
    let normalized: bool = accessor.get("normalized") ?? false
    var scale = 1.0
    if component != 5126 and normalized {
        scale = match component {
            5120 => 1.0 / 127.0,
            5121 => 1.0 / 255.0,
            5122 => 1.0 / 32767.0,
            5123 => 1.0 / 65535.0,
            _ => 1.0 / 4294967295.0,
        }
    }
    if width == want and component == 5126 { return values }
    var out: list[float] = []
    var i = 0
    while i < values.len() {
        for k in 0..want { out.push(if k < width { float(values[i + k]) * scale } else { 0.0 }) }
        i += width
    }
    return out
}

fn _mesh_parts(doc: _Doc, index: int) -> list[ModelPart] {
    let cached = doc.meshes.get(index)
    if cached is not null { return cached ?? [] }
    var parts: list[ModelPart] = []
    let mesh: dict[str, any] = doc.list_of("meshes")[index]
    for primitive in mesh.get("primitives") ?? [] {
        let mode: int = primitive.get("mode") ?? 4
        if mode != 4 { continue }
        let attributes: dict[str, any] = primitive.get("attributes") ?? {}
        let position = attributes.get("POSITION")
        if position is null { continue }
        let positions = _float_attribute(doc, position, 3)
        let normal = attributes.get("NORMAL")
        let normals = if normal is not null { _float_attribute(doc, normal, 3) } else { [] }
        let uv = attributes.get("TEXCOORD_0")
        let uvs = if uv is not null { _float_attribute(doc, uv, 2) } else { [] }
        let index_ref = primitive.get("indices")
        var indices: list[int] = []
        if index_ref is not null {
            let (values, _) = _accessor(doc, index_ref)
            for v in values { indices.push(int(v)) }
        } else {
            indices = [i for i in 0..positions.len() // 3]
        }
        let data = MeshData(positions, indices, normals, uvs)
        data.ensure_normals()
        let material_ref = primitive.get("material")
        let material = if material_ref is not null {
            doc.materials[material_ref]
        } else {
            MaterialData()
        }
        parts.push(ModelPart(data, material))
    }
    doc.meshes[index] = parts
    return parts
}

fn _visit(doc: _Doc, index: int, parent: list[float], out: list[ModelPart]) -> void {
    let node: dict[str, any] = doc.list_of("nodes")[index]
    let world = mul16(parent, _local(node))
    let mesh = node.get("mesh")
    if mesh is not null {
        for part in _mesh_parts(doc, mesh) { out.push(ModelPart(part.mesh, part.material, world)) }
    }
    for child in node.get("children") ?? [] { _visit(doc, child, world, out) }
}

fn _local(node: dict[str, any]) -> list[float] {
    let given = node.get("matrix")
    if given is not null {
        let m = _floats(given)
        return [m[c * 4 + r] for r in 0..4 for c in 0..4]
    }
    let t = _floats(node.get("translation") ?? [0.0, 0.0, 0.0])
    let q = _floats(node.get("rotation") ?? [0.0, 0.0, 0.0, 1.0])
    let s = _floats(node.get("scale") ?? [1.0, 1.0, 1.0])
    let x = q[0]
    let y = q[1]
    let z = q[2]
    let w = q[3]
    let rot = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
    var m: list[float] = []
    for r in 0..3 {
        for c in 0..3 { m.push(rot[r * 3 + c] * s[c]) }
        m.push(t[r])
    }
    m.extend([0.0, 0.0, 0.0, 1.0])
    return m
}
