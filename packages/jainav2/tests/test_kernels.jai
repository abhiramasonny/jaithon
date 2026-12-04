#: Every @compile kernel in jainav2 compiles with the typed tier (a refusal silently runs it 10x to 50x slower).
from std.io import read_file, Path
from std.test import assert_eq
from jaithon.tier.mod import compile_fn

fn _sources(dir: str, out: list[str]) -> void {
    for p in Path(dir).walk() {
        let s = f"{p}"
        if s.ends_with(".jai") { out.push(s) }
    }
}

fn test_every_kernel_compiles() -> void {
    var files: list[str] = []
    _sources("packages/jainav2/src/jainav2", files)
    var refused: list[str] = []
    var count = 0
    for path in files {
        let lines = read_file(path).split("\n")
        for i in 0..lines.len() - 1 {
            if lines[i].strip() != "@compile" { continue }
            var decl = lines[i + 1].strip()
            if decl.starts_with("pub ") { decl = decl[4:] }
            let name = decl[3:].split("(")[0]
            count += 1
            try {
                compile_fn(path, name, || 0)
            } catch e: Error {
                refused.push(f"{path}:{name}: {e.message}")
            }
        }
    }
    for r in refused { print(r) }
    assert_eq(refused.len(), 0)
    assert_eq(count > 20, true)
}
