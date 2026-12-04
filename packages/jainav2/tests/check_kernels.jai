#: Compile every @compile function of the given jainav2 modules with the typed tier and report refusals:
#: ./jaithon run packages/jainav2/tests/check_kernels.jai -- packages/jainav2/src/jainav2/planners/navfn.jai ...
from std.os import argv
from std.io import read_file
from jaithon.tier.mod import compile_fn

fn main() -> void {
    let args = argv()
    var bad = 0
    var good = 0
    for path in args[1:] {
        if not path.ends_with(".jai") or path.ends_with("check_kernels.jai") { continue }
        let lines = read_file(path).split("\n")
        for i in 0..lines.len() - 1 {
            if lines[i].strip() == "@compile" {
                var decl = lines[i + 1].strip()
                if decl.starts_with("pub ") { decl = decl[4:] }
                let name = decl[3:].split("(")[0]
                try {
                    compile_fn(path, name, || 0)
                    good += 1
                } catch e: Error {
                    bad += 1
                    print(f"REFUSED {path}:{name}: {e.message}")
                }
            }
        }
    }
    print(f"{good} compiled, {bad} refused")
}
