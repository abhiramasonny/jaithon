#: The typed tier: compiles fully typed functions to arm64 through typed SSA.
#: `prepare` is the module hook behind `@compile`; `compile_fn` compiles one function on demand.
from jaithon.ast import Node, NodeKind, DeclKind
from jaithon.compile.parser import parse
from jaithon.compile.resolve import resolve
from jaithon.compile.check.checker import check_program
from jaithon.compile.check.universe import Universe
from jaithon.compile.diag import DiagnosticBag
from jaithon.compile.mod import read_text
from .ir import Func, T_I64, T_F64, T_BOOL, O_CALL
from .build import Builder, Unit, ClassInfo, kind_code, load_lib, LIB_LOADER, REWRITE, EDITS
from .build import REWRITE_HOME, CALLEES, callee_key, CONST_LOADER
from jaithon.compile.check.modsig.path import resolve_module_path
from .opt import cleanup, gvn, licm, by_lane, contract
from .range import check_elim
from .unroll import unroll
from .mem import forward, promote, guard_distinct
from .vec import vectorize
from .slp import slp
from .cgen import emit_unit, C_PRELUDE
from .arm64 import lower_unit, Code
from .outline import Outliner, Region, region_source, call_source
from .version import clone_func, has_fallback
from .thread import thread
from .f32 import native_f32
from .ifconv import ifconv
from .deopt import deopt_ok, forward_objects
from .build import REF_CLASSES
from std.os import run_checked, temp_dir, pid

#: Parse and check `text`, then collect its functions, constants and math imports.
pub fn front(path: str, text: str) -> tuple[Unit, Node] {
    let bag = DiagnosticBag(100000)
    let program = parse(text, 0, bag) ?? (throw ValueError(f"tier: {path} does not parse"))
    let resolution = resolve(program, bag)
    let ctx = check_program(Universe(), program, resolution, bag, true, path)
    if bag.has_errors() {
        var first = ""
        for d in bag.items {
            if first == "" and d.code.starts_with("E") { first = f"{d.code} {d.message}" }
        }
        throw ValueError(f"tier: {path} does not check: {first}")
    }
    let unit = Unit(ctx)
    unit.text = text
    unit.path = path
    for stmt in program.child_list("stmts") {
        if stmt.kind == NodeKind.FnDecl {
            unit.add(stmt.text("name"), stmt)
        } elif stmt.kind == NodeKind.ClassDecl {
            if stmt.text("name") in unit.classes { unit.twice.add(stmt.text("name")) }
            unit.classes[stmt.text("name")] = ClassInfo(stmt.text("name"), stmt, unit)
        } elif stmt.kind == NodeKind.VarDecl {
            let kind: DeclKind = stmt.get("varDeclKind")
            let pat = stmt.child("pattern")
            let init = stmt.child("init")
            if kind != DeclKind.Var and pat is not null and init is not null {
                let p = pat ?? (throw ValueError("tier: pattern"))
                if p.kind == NodeKind.PatBind {
                    let cname = p.text("name")
                    unit.consts[cname] = init ?? (throw ValueError("tier: init"))
                    var cte = stmt.type_field("declaredType")
                    if cte is null { cte = p.type_field("type") }
                    if cte is not null {
                        unit.const_types[cname] = cte ?? (throw ValueError("tier: type"))
                    }
                }
            }
        } elif stmt.kind == NodeKind.FromImport {
            let source: str = stmt.get("path")
            let mu = _user_unit(unit, path, source)
            if mu is not null {
                let m: Unit = mu ?? (throw ValueError("tier: unit"))
                for item in stmt.records("items") {
                    let name: str = item["name"]
                    let alias: str? = item.get("alias", null)
                    if name in m.fns { unit.imported[alias ?? name] = (m, name) }
                }
            }
            var wanted: list[str] = []
            for item in stmt.records("items") {
                let name: str = item["name"]
                wanted.push(name)
            }
            let cu = mu ?? _const_unit(unit, path, source, wanted)
            if cu is not null {
                let c: Unit = cu ?? (throw ValueError("tier: unit"))
                for item in stmt.records("items") {
                    let name: str = item["name"]
                    let alias: str? = item.get("alias", null)
                    if name in c.consts {
                        unit.consts[alias ?? name] = c.consts[name]
                        unit.const_home[alias ?? name] = c
                    }
                }
            }
            if source == "std.math" or source == "std.bits" {
                for item in stmt.records("items") {
                    let name: str = item["name"]
                    let alias: str? = item.get("alias", null)
                    unit.math[alias ?? name] = name
                }
            }
            if source == "std.linalg" or source == "std.gpu" {
                for item in stmt.records("items") {
                    let name: str = item["name"]
                    let alias: str? = item.get("alias", null)
                    let local = alias ?? name
                    if name in _GPU_INTRINSICS {
                        unit.gpu[local] = name
                        continue
                    }
                    let lib = load_lib("std.linalg")
                    if name in lib.classes {
                        unit.classes[local] = lib.classes[name]
                    } elif name in lib.fns {
                        unit.imported[local] = (lib, name)
                    }
                }
            }
        } elif stmt.kind == NodeKind.Import {
            let source: str = stmt.get("path")
            let mu = _user_unit(unit, path, source)
            if mu is not null and stmt.has("alias") {
                let alias: str? = stmt.get("alias")
                if alias is not null { unit.user_mods[alias ?? ""] = mu }
            }
            var local = ""
            if stmt.has("alias") {
                let alias: str? = stmt.get("alias")
                local = alias ?? ""
            }
            if local == "" {
                let parts = source.split(".")
                local = parts[parts.len() - 1]
            }
            if local != "" {
                unit.const_mods[local] = source
            }
            if source == "std.math" or source == "std.bits" {
                let alias: str? = if stmt.has("alias") { stmt.get("alias") } else { null }
                unit.math_mods.add(alias ?? source[4:])
            }
        }
    }
    _mark_recursion(unit)
    return (unit, program)
}

var _USER_UNITS: dict[str, Unit] = {}

fn _dir_of(path: str) -> str {
    var k = path.len() - 1
    while k >= 0 and path[k] != "/" { k -= 1 }
    return if k <= 0 { "" } else { path[:k] }
}
var _LOADING: set[str] = set()

#: True when `text` has a line starting with `@compile` or `@ieee`, so its module goes through
#: the tier hook and its interpreted code has the semantics compiled code has.
pub fn has_tier_marks(text: str) -> bool {
    for line in text.split("\n") {
        let t = line.rstrip()
        if t == "@compile" or t == "@ieee" or t.starts_with("@compile ") or t.starts_with("@ieee ") {
            return true
        }
    }
    return false
}

#: The unit of user module `source` imported from the file at `path`, recording it and its own
#: dependencies in `unit.deps`; null for library modules, modules without tier marks and cycles.
fn _user_unit(unit: Unit, path: str, source: str) -> Unit? {
    if source.starts_with("std.") or source.starts_with("jaithon.") { return null }
    var search: list[str] = []
    for entry in __prim__.module_path() { search.push(entry) }
    let found = resolve_module_path(source, _dir_of(path), search)
    if found is null { return null }
    let p = found ?? ""
    if p in _LOADING { return null }
    if p not in _USER_UNITS {
        let text = read_text(p)
        if not has_tier_marks(text) or not _is_ascii(text) { return null }
        _LOADING.add(p)
        var made: Unit? = null
        try {
            let (u, _prog) = front(p, text)
            made = u
        } catch _e {
            made = null
        }
        _LOADING.remove(p)
        if made is null { return null }
        _USER_UNITS[p] = made ?? (throw ValueError("tier: unit"))
    }
    let m = _USER_UNITS[p]
    if p not in unit.deps { unit.deps.push(p) }
    for d in m.deps {
        if d not in unit.deps { unit.deps.push(d) }
    }
    return m
}

var _CONST_UNITS: dict[str, Unit?] = {}

#: The unit of user module `source` for its constants, when it declares one of `names` (any, when
#: `names` is empty) as a constant: modules without tier marks too. Recorded in `unit.deps`.
fn _const_unit(unit: Unit, path: str, source: str, names: list[str]) -> Unit? {
    if source.starts_with("std.") or source.starts_with("jaithon.") { return null }
    var search: list[str] = []
    for entry in __prim__.module_path() { search.push(entry) }
    let found = resolve_module_path(source, _dir_of(path), search)
    if found is null { return null }
    let p = found ?? ""
    if p in _LOADING { return null }
    if p not in _CONST_UNITS {
        let text = read_text(p)
        var any = false
        if names.len() == 0 {
            any = "const " in text or "let " in text
        } else {
            for n in names {
                if f"const {n}" in text or f"let {n}" in text { any = true }
            }
        }
        if not any or not _is_ascii(text) { return null }
        _LOADING.add(p)
        var made: Unit? = null
        try {
            let (u, _prog) = front(p, text)
            made = u
        } catch _e {
            made = null
        }
        _LOADING.remove(p)
        _CONST_UNITS[p] = made
    }
    let m = _CONST_UNITS[p]
    if m is null { return null }
    let mu = m ?? (throw ValueError("tier: unit"))
    if p not in unit.deps { unit.deps.push(p) }
    for d in mu.deps {
        if d not in unit.deps { unit.deps.push(d) }
    }
    return mu
}

let _GPU_INTRINSICS: list[str] = [
    "tid",
    "tid2",
    "tid3",
    "atomic_add",
    "atomic_min",
    "atomic_max",
    "atomic_cas",
]

fn _load_lib(name: str) -> Unit {
    var search: list[str] = []
    let given = __prim__.module_path()
    for entry in given { search.push(entry) }
    let path = resolve_module_path(name, "", search) ?? (throw ValueError(f"tier: cannot find {name}"))
    let (unit, _p) = front(path, read_text(path))
    unit.lib = name
    return unit
}

LIB_LOADER.push(_load_lib)

fn _load_const(unit: Unit, source: str, name: str) -> Unit? {
    let mu = _user_unit(unit, unit.path, source)
    if mu is not null { return mu }
    return _const_unit(unit, unit.path, source, [name])
}

CONST_LOADER.push(_load_const)

fn _calls_of(node: Node, out: set[str]) -> void {
    if node.kind == NodeKind.Call {
        let callee = node.require("callee")
        if callee.kind == NodeKind.Ident { out.add(callee.text("name")) }
    }
    for c in node.children() { _calls_of(c, out) }
}

fn _mark_recursion(unit: Unit) -> void {
    var edges: dict[str, set[str]] = {}
    for name in unit.order {
        var out: set[str] = set()
        _calls_of(unit.fns[name].decl, out)
        edges[name] = out
    }
    for name in unit.order {
        var seen: set[str] = set()
        var work: list[str] = []
        for c in edges[name] { work.push(c) }
        while work.len() > 0 {
            let c = work.pop()
            if c == name {
                unit.fns[name].recursive = true
                break
            }
            if c in seen or c not in edges { continue }
            seen.add(c)
            for d in edges[c] { work.push(d) }
        }
    }
}

#: Run the tier's passes over `f`. A `strict` function is called directly from other
#: compiled code, so it may not fall back to the interpreter and gets no entry guards.
pub fn optimize(f: Func, strict: bool = true) -> Func {
    f.strict = strict
    native_f32(f)
    cleanup(f)
    if thread(f) { cleanup(f) }
    gvn(f)
    if unroll(f) {
        cleanup(f)
        gvn(f)
    }
    if check_elim(f, strict) {
        cleanup(f)
        if thread(f) { cleanup(f) }
    }
    gvn(f)
    forward(f)
    if forward_objects(f) { cleanup(f) }
    licm(f)
    if promote(f) {
        cleanup(f)
        forward(f)
        gvn(f)
        licm(f)
    }
    if slp(f) { cleanup(f) }
    if vectorize(f) {
        cleanup(f)
        gvn(f)
        licm(f)
    }
    guard_distinct(f)
    cleanup(f)
    if ifconv(f) { cleanup(f) }
    by_lane(f)
    contract(f)
    if not deopt_ok(f) {
        throw ValueError(f"tier: {f.name}: an object check moved after a side effect")
    }
    return f
}

fn _raw(unit: Unit, name: str) -> Func {
    var f = Builder(unit, name).build(unit.fns[name].decl)
    cleanup(f)
    if deopt_ok(f) { return f }
    let b = Builder(unit, name)
    b.dict_scan = true
    f = b.build(unit.fns[name].decl)
    cleanup(f)
    if not deopt_ok(f) {
        throw ValueError("tier: an object check after a side effect (a store or a call)")
    }
    return f
}

fn _build(unit: Unit, name: str) -> Func { return optimize(_raw(unit, name), false) }

#: A compiled unit: the functions in order and which of them have external entries.
pub class Compiled {
    pub var fns: list[Func]
    pub var names: list[str]
    pub var exported: list[bool]
    pub var code: Code
    #: Per function: the index of its strict twin, -1 for none, -2 for a twin itself.
    pub var slow: list[int]

    pub fn init(self) {
        self.fns = []
        self.names = []
        self.exported = []
        self.code = Code()
        self.slow = []
    }
}

#: Build `roots`, take `regions` as built, add every unit function they call directly,
#: and order them for lowering with calls renumbered to positions in the unit. With `strict`,
#: roots get no entry guards either, for callers with no interpreter to fall back to.
pub fn gather(
    unit: Unit,
    roots: list[str],
    regions: list[Region],
    strict: bool = false
) -> Compiled {
    let out = Compiled()
    var names: list[str] = []
    var fns: list[Func] = []
    var exported: list[bool] = []
    var index_of: dict[int, int] = {}
    var work: list[str] = []
    for name in roots {
        names.push(name)
        fns.push(_raw(unit, name))
        exported.push(true)
        index_of[callee_key(unit, name)] = names.len() - 1
    }
    for r in regions {
        names.push(r.name)
        cleanup(r.func)
        fns.push(r.func)
        exported.push(true)
    }
    var k = 0
    while k < fns.len() {
        let f = fns[k]
        for blk in f.blocks {
            if blk.dead { continue }
            for i in blk.insts {
                let v = f.vals[i]
                if v.op != O_CALL { continue }
                if v.imm not in index_of {
                    let (cu, callee) = CALLEES[v.imm]
                    let owner: Unit = cu
                    names.push(callee)
                    fns.push(_raw(owner, callee))
                    exported.push(false)
                    index_of[v.imm] = names.len() - 1
                }
            }
        }
        k += 1
    }
    var called: set[int] = set()
    for f in fns {
        for blk in f.blocks {
            for i in blk.insts {
                let v = f.vals[i]
                if v.op == O_CALL {
                    v.imm = index_of[v.imm]
                    called.add(v.imm)
                }
            }
        }
    }
    let n = fns.len()
    var slow: list[int] = [-1] * n
    for j in 0..n {
        let f = fns[j]
        let tight = strict or j in called or not exported[j]
        let twin = if tight { null } else { clone_func(f) }
        optimize(f, tight)
        if twin is not null and has_fallback(f) {
            slow[j] = fns.len()
            fns.push(optimize(twin ?? (throw ValueError("tier: twin")), true))
            names.push(names[j])
            exported.push(true)
            slow.push(-2)
        }
    }
    out.slow = slow
    out.fns = fns
    out.names = names
    out.exported = exported
    return out
}

#: `gather`, then lower to one blob of arm64 code.
pub fn compile_unit(unit: Unit, roots: list[str], regions: list[Region] = []) -> Compiled {
    let c = gather(unit, roots, regions)
    c.code = lower_unit(c.fns, c.exported)
    return c
}

#: The result kinds of `f` as the entry stub spells them.
pub fn ret_code(f: Func) -> str {
    var s = ""
    for t in f.rets {
        s += if t == T_F64 { "F" } elif t == T_BOOL { "B" } else { "I" }
    }
    return s
}

#: One `1` or `0` per parameter: whether the function may store into that list.
pub fn written_code(f: Func) -> str {
    var s = ""
    for k in 0..f.sig.len() { s += if k in f.written { "1" } else { "0" } }
    return s
}

#: Typed SSA for function `name` in the file at `path`, after the tier's passes.
pub fn lower_fn(path: str, name: str) -> Func {
    let (unit, _p) = front(path, read_text(path))
    if name not in unit.fns { throw ValueError(f"tier: no function `{name}` in {path}") }
    return _build(unit, name)
}

#: The C text of function `name` and its callees, with the prelude; function 0 is `name`.
pub fn c_source(path: str, name: str) -> str {
    let (unit, _p) = front(path, read_text(path))
    let c = gather(unit, [name], [])
    return C_PRELUDE + emit_unit(c.fns, "tier_fn_")
}

#: Compile function `name` from the file at `path` and return a native callable that runs
#: `fallback` whenever an argument does not match the compiled signature.
#:
#: ```
#: let fast = compile_fn("tests/bench/cparity/matmul4/matmul4.jai", "mul4", mul4)
#: ```
pub fn compile_fn(path: str, name: str, fallback: any) -> any {
    let (unit, _p) = front(path, read_text(path))
    if name not in unit.fns { throw ValueError(f"tier: no function `{name}` in {path}") }
    let c = compile_unit(unit, [name])
    let handle = __prim__.tier_load(c.code.words, c.code.relocs)
    let f = c.fns[0]
    return __prim__.tier_entry(
        handle,
        c.code.entries[0],
        f.sig,
        ret_code(f),
        written_code(f),
        fallback
    )
}

#: What the module hook installs: rewritten source, one code blob, and its entries.
pub class Prepared {
    pub var text: str
    pub var words: list[int]
    pub var names: list[str]
    pub var offsets: list[int]
    pub var sigs: list[str]
    pub var rets: list[str]
    pub var written: list[str]
    pub var report: list[str]
    #: Per-entry code handles when the C backend built the unit (not cacheable).
    pub var handles: list[int]
    #: Per entry: the strict twin's offset (or handle under the C backend), -1 for none.
    pub var slow: list[int]
    #: Helper slots in `words` to patch at load: `(word index, helper)` pairs, flattened.
    pub var relocs: list[int]
    #: Source paths of the other modules the compiled code was built from; the cache checks them.
    pub var deps: list[str]

    pub fn init(self, text: str) {
        self.text = text
        self.words = []
        self.names = []
        self.offsets = []
        self.sigs = []
        self.rets = []
        self.written = []
        self.report = []
        self.handles = []
        self.slow = []
        self.relocs = []
        self.deps = []
    }
}

fn _is_ascii(text: str) -> bool {
    for ch in text {
        if ord(ch) > 127 { return false }
    }
    return true
}

fn _has_compile(decl: Node) -> bool {
    if not decl.has("decorators") { return false }
    let ds: list[str]? = decl.get("decorators")
    if ds is null { return false }
    for d in ds ?? [] {
        if d == "compile" { return true }
    }
    return false
}

let _HELPERS: dict[str, str] = {
    "__jai_fabs": "fn __jai_fabs(x: float) -> float {\n    if x != x { return x }\n    if x < 0.0 { return -x }\n    return x + 0.0\n}",
    "__jai_ieee_lt": "fn __jai_ieee_lt(a: float, b: float) -> bool { return a == a and b == b and a < b }",
    "__jai_ieee_le": "fn __jai_ieee_le(a: float, b: float) -> bool { return a == a and b == b and a <= b }",
    "__jai_ieee_gt": "fn __jai_ieee_gt(a: float, b: float) -> bool { return a == a and b == b and a > b }",
    "__jai_ieee_ge": "fn __jai_ieee_ge(a: float, b: float) -> bool { return a == a and b == b and a >= b }",
    "__jai_ieee_min": "fn __jai_ieee_min(a: float, b: float) -> float {\n    if a == a and b == b and b < a { return b }\n    return a\n}",
    "__jai_ieee_max": "fn __jai_ieee_max(a: float, b: float) -> float {\n    if a == a and b == b and b > a { return b }\n    return a\n}",
    "__jai_ieee_sqrt": "fn __jai_ieee_sqrt(x: float) -> float {\n    if x == x and x >= 0.0 { return __prim__.f64_sqrt(x) }\n    return 1e308 * 10.0 - 1e308 * 10.0\n}",
    "__jai_ieee_div": "fn __jai_ieee_div(a: float, b: float) -> float {\n    if b != 0.0 { return a / b }\n    if a != a or a == 0.0 { return 1e308 * 10.0 - 1e308 * 10.0 }\n    return __jai_copysign(1e308 * 10.0, a) * __jai_copysign(1.0, b)\n}\nfrom std.math import copysign as __jai_copysign",
}

#: `text` with `edits` applied: openings outermost first, closings innermost first.
pub fn apply_edits(text: str, edits: list[tuple[int, int, int, str]]) -> str {
    var seen: set[str] = set()
    var events: list[tuple[int, int, int, str, int, int]] = []
    for (s, e, k, t) in edits {
        let key = f"{s}:{e}:{k}:{t}"
        if key in seen { continue }
        seen.add(key)
        let n = events.len()
        if k == 0 {
            events.push((s, 1, s - e, t, s, -n))
        } elif k == 1 {
            events.push((s, 2, 0, t, e, n))
        } else {
            events.push((e, 0, e - s, t, e, n))
        }
    }
    events.sort(|ev| ev[5])
    events.sort(|ev| ev[0] * 4000000000 + ev[1] * 1000000000 + ev[2] + 500000000)
    var out: list[str] = []
    var at = 0
    for (pos, rank, _k, t, stop, _n) in events {
        if pos < at { continue }
        out.push(text[at:pos])
        out.push(t)
        at = if rank == 2 { stop } else { pos }
    }
    out.push(text[at:])
    return "".join(out)
}

#: The source the module at `path` runs as: float32 arithmetic in compilable functions rounded
#: per operation and `@ieee` operations routed through IEEE helpers, exactly where compiled
#: code does the same, so interpreted and compiled runs agree.
pub fn semantic_text(path: str, text: str) -> str {
    let (unit, program) = front(path, text)
    REWRITE[0] = true
    REWRITE_HOME[0] = unit
    EDITS.clear()
    for stmt in program.child_list("stmts") {
        if stmt.kind != NodeKind.FnDecl { continue }
        let name = stmt.text("name")
        if name.starts_with("__jai_") { continue }
        var whole = false
        try {
            Builder(unit, name).build(stmt)
            whole = true
        } catch _e {
            whole = false
        }
        if not whole and _has_compile(stmt) {
            try {
                Outliner(unit, text, name).run(stmt)
            } catch _e2 {
                whole = false
            }
        }
    }
    REWRITE[0] = false
    REWRITE_HOME[0] = null
    if EDITS.len() == 0 { return text }
    var out = apply_edits(text, EDITS)
    var used: list[str] = []
    for (_s, _e, _k, t) in EDITS {
        for (name, _src) in _HELPERS.items() {
            if (t.starts_with(name) or f"{name}(" in t) and name not in used { used.push(name) }
        }
    }
    EDITS.clear()
    used.sort()
    if used.len() > 0 and not out.ends_with("\n") { out += "\n" }
    for name in used { out += "\n" + _HELPERS[name] + "\n" }
    try {
        front(path, out)
    } catch e {
        throw ValueError(f"the semantic rewrite does not check: {e}")
    }
    return out
}

#: Compile the `@compile` functions of the module at `path` whose source is `text`: whole
#: functions when the tier accepts them, otherwise their typed loops as outlined regions.
#: Returns the source to run (rewritten when loops were outlined) and the code to install.
pub fn prepare(path: str, text: str) -> Prepared {
    let out = Prepared(text)
    if not _is_ascii(text) {
        out.report.push("skipped: the source is not ASCII")
        return out
    }
    var source = text
    try {
        source = semantic_text(path, text)
    } catch e: ValueError {
        out.report.push(f"skipped: {e.message}")
        return out
    }
    out.text = source
    if (__prim__.os_env("JAITHON_TIER") ?? "") == "0" { return out }
    REF_CLASSES.clear()
    let (unit, program) = front(path, source)
    out.deps = unit.deps
    var roots: list[str] = []
    var regions: list[Region] = []
    for stmt in program.child_list("stmts") {
        if stmt.kind != NodeKind.FnDecl or not _has_compile(stmt) { continue }
        let name = stmt.text("name")
        var whole = false
        try {
            _raw(unit, name)
            whole = true
        } catch e: ValueError {
            out.report.push(f"{name}: {e}")
        }
        if whole {
            roots.push(name)
            out.report.push(f"compiled {name}")
            continue
        }
        let ol = Outliner(unit, source, name)
        var found: list[Region] = []
        try {
            found = ol.run(stmt)
        } catch e {
            out.report.push(f"{name}: outlining failed: {e}")
        }
        for r in found {
            regions.push(r)
            out.report.push(f"outlined {r.name} from {name}")
        }
    }
    if roots.len() == 0 and regions.len() == 0 { return out }
    var rewritten = source
    var order = regions.copy()
    order.sort(|r| -r.start)
    for (k, r) in order.enumerate() {
        rewritten = rewritten[:r.start] + call_source(r, k) + rewritten[r.end:]
    }
    for r in regions { rewritten += region_source(r) }
    if regions.len() > 0 { front(path, rewritten) }
    let with_c = (__prim__.os_env("JAITHON_TIER_BACKEND") ?? "") == "c"
    let c = if with_c { gather(unit, roots, regions) } else { compile_unit(unit, roots, regions) }
    out.text = rewritten
    out.words = c.code.words
    out.relocs = c.code.relocs
    var lib = ""
    if with_c { lib = _build_c(path, c) }
    for (k, name) in c.names.enumerate() {
        if not c.exported[k] or c.slow[k] == -2 { continue }
        let f = c.fns[k]
        out.names.push(name)
        out.offsets.push(if with_c { 0 } else { c.code.entries[k] })
        let twin = c.slow[k]
        if twin < 0 {
            out.slow.push(-1)
        } elif with_c {
            out.slow.push(__prim__.tier_dlsym(lib, f"tier_fn_{twin}"))
        } else {
            out.slow.push(c.code.entries[twin])
        }
        out.sigs.push(f.sig)
        out.rets.push(ret_code(f))
        out.written.push(written_code(f))
        if with_c { out.handles.push(__prim__.tier_dlsym(lib, f"tier_fn_{k}")) }
    }
    for (key, ri) in REF_CLASSES.items() {
        for (local, ci) in unit.classes.items() {
            if ci.name != ri.ci.name or ci.decl.span.start != ri.ci.decl.span.start { continue }
            let cu: Unit = ci.owner
            let ru: Unit = ri.ci.owner
            if cu.path != ru.path { continue }
            out.names.push(f"#class:{local}")
            out.offsets.push(key)
            out.slow.push(-1)
            out.sigs.push(ri.spec)
            out.rets.push("")
            out.written.push("")
            if with_c { out.handles.push(-1) }
        }
    }
    return out
}

fn _build_c(path: str, c: Compiled) -> str {
    let source = C_PRELUDE + emit_unit(c.fns, "tier_fn_")
    let lib = f"{temp_dir()}/jaitier_{pid()}_{__prim__.tier_stats()[2]}_{source.len()}.dylib"
    run_checked(
        ["clang", "-O0", "-ffp-contract=off", "-shared", "-x", "c", "-", "-o", lib],
        stdin_text: source
    )
    return lib
}
