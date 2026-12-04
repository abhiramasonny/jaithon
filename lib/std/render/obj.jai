#: Wavefront OBJ loader with MTL materials and texture maps: one part per object, group or material run,
#: each with its own deduplicated vertex stream.
from std.io import Path, read_bytes, read_file
from std.render.data import MaterialData, MeshData, ModelData, ModelPart

#: Load an OBJ file and the `.mtl` libraries its `mtllib` lines name, looked up next to it.
pub fn load_obj(path: str) -> ModelData {
    return _parse(read_file(path), Path(path).parent().to_str())
}

#: Parse OBJ text; materials named by `usemtl` keep their names but get default parameters.
pub fn parse_obj(text: str) -> ModelData { return _parse(text, null) }

class _Run {
    pub var material: MaterialData
    pub var positions: list[float]
    pub var normals: list[float]
    pub var uvs: list[float]
    pub var indices: list[int]
    pub var seen: dict[str, int]
    pub var any_uv: bool
    pub var all_normals: bool

    fn init(self, material: MaterialData) {
        self.material = material
        self.positions = []
        self.normals = []
        self.uvs = []
        self.indices = []
        self.seen = {}
        self.any_uv = false
        self.all_normals = true
    }

    #: The finished part.
    pub fn part(self) -> ModelPart {
        let mesh = MeshData(self.positions, self.indices, if self.all_normals {
            self.normals
        } else {
            []
        }, if self.any_uv {
            self.uvs
        } else {
            []
        })
        mesh.ensure_normals()
        return ModelPart(mesh, self.material)
    }
}

fn _parse(text: str, base_dir: str?) -> ModelData {
    var vs: list[float] = []
    var vts: list[float] = []
    var vns: list[float] = []
    var materials: dict[str, MaterialData] = {}
    var parts: list[ModelPart] = []
    var material = MaterialData()
    var run = _Run(material)
    for raw in text.splitlines() {
        let words = raw.split()
        if words.len() == 0 { continue }
        let head = words[0]
        if head == "v" and words.len() >= 4 {
            vs.extend([float(words[1]), float(words[2]), float(words[3])])
        } elif head == "vt" and words.len() >= 2 {
            let v = if words.len() >= 3 { float(words[2]) } else { 0.0 }
            vts.extend([float(words[1]), 1.0 - v])
        } elif head == "vn" and words.len() >= 4 {
            vns.extend([float(words[1]), float(words[2]), float(words[3])])
        } elif head == "f" and words.len() >= 4 {
            var corners: list[int] = []
            for w in words[1:] { corners.push(_corner(run, w, vs, vts, vns)) }
            for k in 1..corners.len() - 1 {
                run.indices.extend([corners[0], corners[k], corners[k + 1]])
            }
        } elif head == "o" or head == "g" or head == "usemtl" {
            if head == "usemtl" {
                let name = " ".join(words[1:])
                if name not in materials { materials[name] = MaterialData(name) }
                material = materials[name]
            }
            if run.indices.len() > 0 { parts.push(run.part()) }
            run = _Run(material)
        } elif head == "mtllib" and base_dir is not null {
            let file = Path(base_dir ?? "").join(" ".join(words[1:]))
            if file.is_file() {
                _parse_mtl(file.read_text(), materials, Path(base_dir ?? "").to_str())
            }
        }
    }
    if run.indices.len() > 0 { parts.push(run.part()) }
    return ModelData(parts, false)
}

fn _resolve(word: str, count: int) -> int {
    let i = int(word)
    if i < 0 { return count + i }
    return i - 1
}

fn _corner(run: _Run, word: str, vs: list[float], vts: list[float], vns: list[float]) -> int {
    let fields = word.split("/")
    let v = _resolve(fields[0], vs.len() // 3) * 3
    let t = if fields.len() >= 2 and fields[1] != "" {
        _resolve(fields[1], vts.len() // 2) * 2
    } else {
        -1
    }
    let n = if fields.len() >= 3 and fields[2] != "" {
        _resolve(fields[2], vns.len() // 3) * 3
    } else {
        -1
    }
    let key = f"{v}/{t}/{n}"
    let known = run.seen.get(key)
    if known is not null { return known ?? 0 }
    let index = run.positions.len() // 3
    run.positions.extend([vs[v], vs[v + 1], vs[v + 2]])
    if t >= 0 {
        run.uvs.extend([vts[t], vts[t + 1]])
        run.any_uv = true
    } else {
        run.uvs.extend([0.0, 0.0])
    }
    if n >= 0 {
        run.normals.extend([vns[n], vns[n + 1], vns[n + 2]])
    } else {
        run.all_normals = false
    }
    run.seen[key] = index
    return index
}

fn _map(words: list[str], base_dir: str) -> bytes? {
    var i = 1
    while i < words.len() - 1 and words[i].starts_with("-") {
        i += if words[i] == "-bm" or words[i] == "-blendu" or words[i] == "-blendv" or words[i] == "-clamp" or words[i] == "-imfchan" or words[i] == "-texres" or words[i] == "-boost" {
            2
        } elif words[i] == "-o" or words[i] == "-s" or words[i] == "-t" {
            4
        } elif words[i] == "-mm" {
            3
        } else {
            1
        }
    }
    if i >= words.len() { return null }
    let name = " ".join(words[i:]).replace("\\", "/")
    let file = Path(base_dir).join(name)
    if not file.is_file() { return null }
    return read_bytes(file.to_str())
}

fn _parse_mtl(text: str, materials: dict[str, MaterialData], base_dir: str) -> void {
    var current: MaterialData? = null
    var rough_set = false
    for raw in text.splitlines() {
        let words = raw.split()
        if words.len() == 0 { continue }
        let head = words[0]
        if head == "newmtl" {
            let name = " ".join(words[1:])
            if name not in materials { materials[name] = MaterialData(name) }
            current = materials[name]
            rough_set = false
            continue
        }
        if current is null { continue }
        let m = current
        if head == "Kd" and words.len() >= 4 {
            m.base_color = [float(words[1]), float(words[2]), float(words[3]), m.base_color[3]]
        } elif head == "Ke" and words.len() >= 4 {
            m.emissive = [float(words[1]), float(words[2]), float(words[3])]
        } elif head == "Pr" and words.len() >= 2 {
            m.roughness = float(words[1])
            rough_set = true
        } elif head == "Ns" and words.len() >= 2 and not rough_set {
            let ns = float(words[1])
            m.roughness = (2.0 / ((if ns > 0.0 { ns } else { 0.0 }) + 2.0)) ** 0.5
        } elif head == "Pm" and words.len() >= 2 {
            m.metallic = float(words[1])
        } elif head == "d" and words.len() >= 2 {
            m.base_color = [m.base_color[0], m.base_color[1], m.base_color[2], float(words[1])]
        } elif head == "map_Kd" and words.len() >= 2 {
            m.base_color_texture = _map(words, base_dir)
            if m.base_color_texture is not null { m.base_color = [1.0, 1.0, 1.0, m.base_color[3]] }
        } elif (head == "map_Bump" or head == "bump" or head == "norm" or head == "map_Kn") and
            words.len() >= 2 {
            m.normal_texture = _map(words, base_dir)
        } elif head == "map_Ke" and words.len() >= 2 {
            m.emissive_texture = _map(words, base_dir)
            if m.emissive[0] + m.emissive[1] + m.emissive[2] == 0.0 { m.emissive = [1.0, 1.0, 1.0] }
        } elif head == "Pc" and words.len() >= 2 {
            m.clearcoat = float(words[1])
        } elif head == "Pcr" and words.len() >= 2 {
            m.clearcoat_roughness = float(words[1])
        } elif head == "Ni" and words.len() >= 2 {
            m.ior = float(words[1])
        } elif head == "Tr" and words.len() >= 2 {
            m.base_color = [
                m.base_color[0],
                m.base_color[1],
                m.base_color[2],
                1.0 - float(words[1]),
            ]
        }
    }
}
