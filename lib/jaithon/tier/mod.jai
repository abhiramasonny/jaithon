#: The typed tier spike: compiles one fully typed function to arm64 through typed SSA.
#: `compile_fn` returns a native callable; `c_source` returns the same IR as C text.
from jaithon.ast import Node, NodeKind, DeclKind
from jaithon.compile.parser import parse
from jaithon.compile.resolve import resolve
from jaithon.compile.check.checker import check_program
from jaithon.compile.check.ctx import Ctx
from jaithon.compile.check.universe import Universe
from jaithon.compile.diag import DiagnosticBag
from jaithon.compile.mod import read_text
from .ir import Func
from .build import Builder
from .opt import simplify_params, dce, bounds
from .cgen import emit_c, C_PRELUDE
from .slp import slp
from .arm64 import lower_arm64

#: Switches for the passes, so a measurement can turn one off.
pub class TierOptions {
    #: Keep list elements indexed only by constants in SSA variables.
    pub var promote: bool
    #: Pair adjacent f64 lanes into NEON operations.
    pub var vectorize: bool

    pub fn init(self, promote: bool = true, vectorize: bool = true) {
        self.promote = promote
        self.vectorize = vectorize
    }
}

#: Front-end results for one source file.
class _Unit {
    pub let ctx: Ctx
    pub let fns: dict[str, Node]
    pub let consts: dict[str, Node]

    pub fn init(self, ctx: Ctx, fns: dict[str, Node], consts: dict[str, Node]) {
        self.ctx = ctx
        self.fns = fns
        self.consts = consts
    }
}

fn _front(path: str) -> _Unit {
    let text = read_text(path)
    let bag = DiagnosticBag()
    let program = parse(text, 0, bag) ?? (throw ValueError(f"tier: {path} does not parse"))
    let resolution = resolve(program, bag)
    let ctx = check_program(Universe(), program, resolution, bag, true, path)
    if bag.has_errors() { throw ValueError(f"tier: {path} does not check") }
    var fns: dict[str, Node] = {}
    var consts: dict[str, Node] = {}
    for stmt in program.child_list("stmts") {
        if stmt.kind == NodeKind.FnDecl {
            fns[stmt.text("name")] = stmt
        } elif stmt.kind == NodeKind.VarDecl {
            let kind: DeclKind = stmt.get("varDeclKind")
            let pat = stmt.child("pattern")
            let init = stmt.child("init")
            if kind == DeclKind.Const and
                pat is not null and
                init is not null and
                pat.kind == NodeKind.PatBind {
                consts[pat.text("name")] = init
            }
        }
    }
    return _Unit(ctx, fns, consts)
}

#: Typed SSA for function `name` in the file at `path`, after the tier's passes.
#:
#: Raises `ValueError` when the function uses anything the spike cannot compile.
pub fn lower_fn(path: str, name: str, options: TierOptions? = null) -> Func {
    let opts = options ?? TierOptions()
    let unit = _front(path)
    if name not in unit.fns { throw ValueError(f"tier: no function `{name}` in {path}") }
    let decl = unit.fns[name]
    let probe = Builder(unit.ctx, unit.fns, unit.consts, name)
    probe.build(decl)
    let b = Builder(unit.ctx, unit.fns, unit.consts, name)
    if opts.promote {
        for ptr in probe.lists_in_order {
            if ptr not in probe.dynamic { b.promote.add(ptr) }
        }
        for (key, kind) in probe.first.items() {
            let ptr = int(key.split(":")[0])
            if kind == "r" and ptr in b.promote { b.preload.push(key) }
        }
    }
    let f = b.build(decl)
    simplify_params(f)
    dce(f)
    bounds(f, b)
    dce(f)
    if opts.vectorize {
        slp(f, b.param_elem)
        dce(f)
    }
    return f
}

#: The C text of function `name` after the tier's passes, with its prelude.
pub fn c_source(path: str, name: str, options: TierOptions? = null) -> str {
    return C_PRELUDE + emit_c(lower_fn(path, name, options))
}

#: Compile function `name` from the file at `path` to arm64 and return a native callable.
#:
#: `fallback` is the same function as an ordinary value; it runs whenever an entry guard
#: fails (an index out of range, aliased lists, a list without float storage).
#:
#: ```
#: let fast = compile_fn("tests/bench/cparity/matmul4/matmul4.jai", "mul4", mul4)
#: ```
pub fn compile_fn(path: str, name: str, fallback: any, options: TierOptions? = null) -> any {
    let f = lower_fn(path, name, options)
    let words = lower_arm64(f)
    let rets = ["V", "I", "F", "B"]
    return __prim__.tier_install(words, f"{f.sig}>{rets[f.ret_ty]}", fallback)
}
