#: One entry point for every model format `std.render` reads, picked by file extension.
from std.io import Path
from std.render.dae import load_dae
from std.render.data import ModelData
from std.render.gltf import load_gltf
from std.render.obj import load_obj
from std.render.stl import load_stl
from std.render.usd import load_usd

#: Load `.obj`, `.stl`, `.glb`, `.gltf`, `.dae` or `.usda` by extension, ignoring case; raises `ValueError` for anything else.
pub fn load_model(path: str) -> ModelData {
    let extension = Path(path).extension().lower()
    return match extension {
        "obj" => load_obj(path),
        "stl" => load_stl(path),
        "glb" => load_gltf(path),
        "gltf" => load_gltf(path),
        "dae" => load_dae(path),
        "usda" => load_usd(path).model,
        "usd" => load_usd(path).model,
        _ => throw ValueError(f"load_model(): unsupported model format '{extension}' in {path}"),
    }
}
