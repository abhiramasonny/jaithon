#: Resource URIs (`package://`, `file://`, plain paths) resolved to files, and a cache of loaded models
#: so every marker or link that names the same mesh shares one upload.
from jairos.launch.packages import package_index
from std.io import Path
from std.render import Material, Mesh, ModelData, load_model, mul16

#: The local file a resource URI names: `package://pkg/rest` under the package's share directory,
#: `file:///abs` as the absolute path, anything else as a path relative to `base`.
pub fn resolve_resource(uri: str, base: str = "") -> str {
    if uri.starts_with("file://") { return uri.slice(7, uri.len()) }
    if uri.starts_with("package://") {
        let rest = uri.slice(10, uri.len())
        let slash = rest.find("/")
        let name = if slash >= 0 { rest.slice(0, slash) } else { rest }
        let tail = if slash >= 0 { rest.slice(slash + 1, rest.len()) } else { "" }
        let pkg = package_index().find(name)
        if pkg is null { throw ValueError(f"package '{name}' not found for {uri}") }
        return Path(pkg.share).join(tail).text
    }
    if base.len() > 0 and not uri.starts_with("/") { return Path(base).join(uri).text }
    return uri
}

#: A loaded model: its parts uploaded once, each with its matrix in the model frame (Z up).
pub class LoadedModel {
    pub let meshes: list[Mesh]
    pub let materials: list[Material]
    pub let matrices: list[list[float]]

    #: Upload `model`'s parts.
    pub fn init(self, model: ModelData) {
        self.meshes = []
        self.materials = []
        self.matrices = []
        let up = if model.y_up {
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        }
        var sources: list[any] = []
        var uploaded: list[Mesh] = []
        for part in model.parts {
            var at = -1
            for (k, src) in sources.enumerate() {
                if src is part.mesh { at = k }
            }
            if at < 0 {
                sources.push(part.mesh)
                uploaded.push(Mesh(part.mesh))
                at = uploaded.len() - 1
            }
            self.meshes.push(uploaded[at])
            self.materials.push(Material.from_data(part.material))
            self.matrices.push(mul16(up, part.matrix))
        }
    }
}

var _models: dict[str, LoadedModel] = {}

#: The model at resource `uri` (cached).
pub fn model_for(uri: str, base: str = "") -> LoadedModel {
    let path = resolve_resource(uri, base)
    let hit = _models.get(path)
    if hit is not null { return hit }
    let m = LoadedModel(load_model(path))
    _models[path] = m
    return m
}
