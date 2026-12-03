#: Launch files by extension: `.launch.xml`, `.launch.yaml`/`.yml` and `.launch.py` (translated
#: statically) into one `Description`.
from std.io.path import Path
from .model import Description, LaunchError
from .frontend import load_xml, load_yaml

#: Read the launch file at `path` (XML, YAML or Python, by extension).
pub fn load_launch_file(path: str) -> Description {
    if not Path(path).is_file() { throw LaunchError([f"launch file {path} does not exist"]) }
    if path.ends_with(".xml") { return load_xml(path) }
    if path.ends_with(".yaml") or path.ends_with(".yml") { return load_yaml(path) }
    if path.ends_with(".py") {
        let m = __prim__.import_module("jairos.launch.python")
        let load = __prim__.obj_get_field(m, "load_python")
        return load(path)
    }
    throw LaunchError(
        [
            f"{path}: unknown launch file type; use .launch.xml, .launch.yaml or .launch.py (a jaiROS app .jai runs with `jros launch app.jai`)",
        ]
    )
}
