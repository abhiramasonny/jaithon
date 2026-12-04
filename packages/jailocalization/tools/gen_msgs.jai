#: Regenerate src/jailocalization/msg from interfaces/ (robot_localization srvs and geographic_msgs) with
#: jaiROS's IDL compiler: `jaithon run packages/jailocalization/tools/gen_msgs.jai` from the repo root.
from std.io import write_file
from std.io.path import Path
from jairos.idl.model import InterfaceSet
from jairos.idl.msg import load_package, check_references
from jairos.idl.gen import generate_module

let ROOTS = ["packages/jairos/interfaces", "packages/jailocalization/interfaces"]
let OURS = ["geographic_msgs", "robot_localization"]
let OUT = "packages/jailocalization/src/jailocalization/msg"

let set = InterfaceSet()
for root in ROOTS {
    for entry in sorted(Path(root).list().map(|p| p.to_str())) {
        let folder = Path(entry)
        if folder.is_dir() { load_package(entry, folder.name(), set) }
    }
}
check_references(set)
Path(OUT).mkdir(parents: true, exist_ok: true)
for p in OURS {
    var text = generate_module(set, p)
    for q in OURS {
        text = text.replace(f"from jairos.msg.{q} import", f"from jailocalization.msg.{q} import")
    }
    write_file(f"{OUT}/{p}.jai", text)
}
print(f"generated {OURS.len()} modules into {OUT}")
