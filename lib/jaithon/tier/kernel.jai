#: `@kernel` compilation for `std.gpu.launch`: one kernel function to a CPU driver (arm64,
#: every thread index in a loop) and to MSL for the GPU, both from the same typed SSA.
from jaithon.compile.mod import read_text
from .build import Builder, Unit
from .ir import Func, O_INDEX, O_NOP
from .opt import cleanup, gvn, licm
from .range import check_elim
from .unroll import unroll
from .mem import forward
from .arm64 import lower_unit
from .msl import emit_msl
from .mod import front, optimize, written_code

var _UNITS: dict[str, tuple[int, Unit]] = {}

pub fn kernel_unit(path: str) -> Unit {
    let text = read_text(path)
    let h = hash(text)
    if path in _UNITS {
        let (old, u) = _UNITS[path]
        if old == h { return u }
    }
    let (u, _p) = front(path, text)
    _UNITS[path] = (h, u)
    return u
}

#: The GPU pipeline: the scalar passes only, so the MSL backend sees no vector ops.
pub fn optimize_gpu(f: Func) -> Func {
    f.strict = true
    cleanup(f)
    gvn(f)
    if unroll(f) {
        cleanup(f)
        gvn(f)
    }
    if check_elim(f, true) { cleanup(f) }
    gvn(f)
    forward(f)
    licm(f)
    _same_checks(f)
    cleanup(f)
    return f
}

#: Reuse an index check that an identical, dominating one already made.
fn _same_checks(f: Func) -> void {
    f.analyze()
    var fwd: list[int] = [-1] * f.vals.len()
    var seen: dict[str, list[int]] = {}
    var changed = false
    var home: dict[int, int] = {}
    for b in f.rpo {
        for i in f.blocks[b].insts { home[i] = b }
    }
    for b in f.rpo {
        for i in f.blocks[b].insts {
            let v = f.vals[i]
            if v.op != O_INDEX { continue }
            let key = f"{v.args[0]}:{v.args[1]}"
            var hit = -1
            for prior in seen.get(key, []) {
                if f.dominates(home[prior], b) { hit = prior }
            }
            if hit >= 0 {
                fwd[i] = hit
                v.op = O_NOP
                v.args = []
                changed = true
            } else {
                if key not in seen { seen[key] = [] }
                seen[key].push(i)
            }
        }
    }
    if changed { f.apply_fwd(fwd) }
}

fn _mismatch(...args: any) -> void {
    throw TypeError("launch: an argument does not match the kernel's parameter types")
}

#: Compile kernel `name` from the file at `path`. Returns a dict: `params` (per parameter
#: `[kind, type, storage, width]`, kind `array`, `scalar` or `agg`), `fmt` (one pack code per
#: parameter word, grid size last), `msl` and `entry` for the GPU, `cpu` (a native callable
#: taking the flattened arguments then the grid size) and `written` (per parameter).
pub fn compile_kernel(path: str, name: str) -> dict[str, any] {
    let unit = kernel_unit(path)
    if name not in unit.fns { throw ValueError(f"kernel: no function `{name}` in {path}") }
    let decl = unit.fns[name].decl
    let gb = Builder(unit, name)
    let g = optimize_gpu(gb.build_kernel(decl, false))
    let entry = f"jk_{name}"
    let msl = emit_msl(g, gb.pwords, entry)
    var params: list[list[any]] = []
    var written: list[bool] = []
    for (k, record) in decl.records("params").enumerate() {
        let st = gb.tt(record.get("type", null))
        if st.starts_with("[") {
            let et = st[1:]
            let stg = if et == "f32" or et.starts_with("@") and gb.layout(et).comps[0] == "f32" {
                4
            } else {
                5
            }
            params.push(["array", et, stg, if et.starts_with("@") {
                gb.layout(et).size
            } else {
                1
            }])
        } elif st.starts_with("@") {
            params.push(["agg", st, 0, gb.layout(st).comps.len()])
        } else {
            params.push(["scalar", st, 0, 1])
        }
        written.push(gb.param_pos[k] in g.written)
    }
    var fmt = ""
    for (_v, kind) in gb.pwords {
        if kind != "ptr" { fmt += kind }
    }
    let cb = Builder(unit, name)
    let c = optimize(cb.build_kernel(decl, true), true)
    let code = lower_unit([c], [true])
    let handle = __prim__.tier_load(code.words)
    let cpu = __prim__.tier_entry(handle, code.entries[0], c.sig, "", written_code(c), _mismatch)
    return {
        "params": params,
        "fmt": fmt,
        "msl": msl,
        "entry": entry,
        "cpu": cpu,
        "written": written,
        "sig": c.sig,
    }
}
