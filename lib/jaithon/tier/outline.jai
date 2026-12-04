#: Loop outlining for `@compile` functions the tier cannot compile whole: each maximal typed
#: loop becomes a region function, and the source is rewritten to call it.
from jaithon.ast import Node, NodeKind
from jaithon.compile.check.ctx import param_type
from .ir import Func
from .build import Builder, Unit, kind_code

#: One outlined loop: where it was, what it reads and writes, and its compiled IR.
pub class Region {
    pub var name: str
    pub var start: int
    pub var end: int
    pub var params: list[tuple[str, str]]
    pub var outs: list[str]
    pub var text: str
    pub var func: Func

    pub fn init(
        self,
        name: str,
        start: int,
        end: int,
        params: list[tuple[str, str]],
        outs: list[str],
        text: str,
        func: Func
    ) {
        self.name = name
        self.start = start
        self.end = end
        self.params = params
        self.outs = outs
        self.text = text
        self.func = func
    }
}

let _SPELL: dict[str, str] = {
    "I": "int",
    "F": "float",
    "B": "bool",
    "f": "list[float]",
    "g": "list[float]",
    "i": "list[int]",
    "b": "list[bool]",
    "y": "bytes",
}

class _Decl {
    pub var name: str
    pub var code: str
    pub var start: int
    pub var end: int
    pub var scope_end: int

    pub fn init(self, name: str, code: str, start: int, end: int, scope_end: int) {
        self.name = name
        self.code = code
        self.start = start
        self.end = end
        self.scope_end = scope_end
    }
}

#: Finds and builds the regions of one function.
pub class Outliner {
    pub var unit: Unit
    pub var source: str
    pub var fname: str
    pub var decls: list[_Decl]
    pub var regions: list[Region]
    pub var guarded: int

    pub fn init(self, unit: Unit, source: str, fname: str) {
        self.unit = unit
        self.source = source
        self.fname = fname
        self.decls = []
        self.regions = []
        self.guarded = 0
    }

    fn _probe(self) -> Builder { return Builder(self.unit, self.fname) }

    #: True when declaration `node` of `pat` holds a float32 list: annotated so, or initialised
    #: by a call whose declared result is one (`zeros32(n)`); the checker erases the alias.
    fn _float32_list(self, node: Node, pat: Node) -> bool {
        let probe = self._probe()
        var te = node.type_field("declaredType")
        if te is null { te = pat.type_field("type") }
        if te is not null { return probe.tt(te) == "[f32" }
        let init = node.child("init")
        if init is null { return false }
        let call = init ?? (throw ValueError("tier: init"))
        if call.kind != NodeKind.Call or call.require("callee").kind != NodeKind.Ident {
            return false
        }
        let callee = call.require("callee").text("name")
        if callee in self.unit.fns {
            return probe.tt(self.unit.fns[callee].decl.type_field("returnType")) == "[f32"
        }
        if callee in self.unit.imported {
            let (owner, real) = self.unit.imported[callee]
            let ou: Unit = owner
            return probe.tt(ou.fns[real].decl.type_field("returnType"), ou) == "[f32"
        }
        return false
    }

    #: Collect the function's locals, then outline its loops.
    pub fn run(self, decl: Node) -> list[Region] {
        for record in decl.records("params") {
            let name: str = record["name"]
            var code = kind_code(self.unit.ctx.resolved_type(param_type(record)))
            if code == "f" and self._probe().tt(param_type(record)) == "[f32" { code = "g" }
            self.decls.push(_Decl(name, code, -1, -1, 1 << 60))
        }
        let body = decl.require("body")
        self._collect(body, body.span.end)
        self._walk(decl.require("body"))
        return self.regions
    }

    fn _collect(self, node: Node, scope_end: int) -> void {
        if node.kind == NodeKind.VarDecl {
            let pat = node.child("pattern")
            if pat is not null {
                let p = pat ?? (throw ValueError("tier: pattern"))
                if p.kind == NodeKind.PatBind {
                    var code = kind_code(self.unit.ctx.type_of(p))
                    if code == "f" and self._float32_list(node, p) { code = "g" }
                    self.decls.push(
                        _Decl(p.text("name"), code, node.span.start, node.span.end, scope_end)
                    )
                }
            }
        } elif node.kind == NodeKind.For {
            let pat = node.require("pattern")
            if pat.kind == NodeKind.PatBind {
                var code = kind_code(self.unit.ctx.type_of(pat))
                if code == "" { code = "I" }
                self.decls.push(
                    _Decl(pat.text("name"), code, node.span.start, node.span.end, node.span.end)
                )
            }
        }
        let inner_end = if node.kind == NodeKind.Block { node.span.end } else { scope_end }
        for c in node.children() { self._collect(c, inner_end) }
    }

    fn _walk(self, node: Node) -> void {
        let kind = node.kind
        if kind == NodeKind.For or kind == NodeKind.While or kind == NodeKind.Loop {
            if self._try(node) { return }
        }
        if kind == NodeKind.FnDecl or kind == NodeKind.Lambda or kind == NodeKind.AnonFn { return }
        let protects = kind == NodeKind.Try or kind == NodeKind.Defer
        if protects { self.guarded += 1 }
        for c in node.children() { self._walk(c) }
        if protects { self.guarded -= 1 }
    }

    fn _try(self, loop_node: Node) -> bool {
        let s0 = loop_node.span.start
        let s1 = loop_node.span.end
        var used: list[str] = []
        var seen: set[str] = set()
        var assigned: set[str] = set()
        var bad: list[bool] = [false]
        fn scan(n: Node) -> void {
            let k = n.kind
            if k == NodeKind.Return or
                k == NodeKind.Yield or
                k == NodeKind.Throw or
                k == NodeKind.Try {
                bad[0] = true
            }
            if (k == NodeKind.Break or k == NodeKind.Continue) and (n.opt_text("label") ?? "") != "" {
                bad[0] = true
            }
            if k == NodeKind.Ident {
                let name = n.text("name")
                if name not in seen {
                    seen.add(name)
                    used.push(name)
                }
            }
            if k == NodeKind.Assign {
                let t = n.require("target")
                if t.kind == NodeKind.Ident { assigned.add(t.text("name")) }
            }
            for c in n.children() { scan(c) }
        }
        scan(loop_node)
        if bad[0] { return false }
        for name in _idents(_slice(self.source, s0, s1)) {
            if name not in seen {
                seen.add(name)
                used.push(name)
            }
        }
        var inner: set[str] = set()
        for d in self.decls {
            if d.start >= s0 and d.end <= s1 { inner.add(d.name) }
        }
        var params: list[tuple[str, str]] = []
        var outs: list[str] = []
        for name in used {
            var visible: _Decl? = null
            for d in self.decls {
                if d.name != name or d.start >= s0 and d.end <= s1 { continue }
                let encloses = d.start < s0 and d.scope_end >= s1
                if encloses { visible = d }
            }
            if visible is null { continue }
            if name in inner { return false }
            let code = (visible ?? (throw ValueError("tier: decl"))).code
            if code == "" { return false }
            params.push((name, code))
            if name in assigned {
                if code == "f" or code == "g" or code == "i" or code == "b" or code == "y" {
                    return false
                }
                outs.push(name)
            }
        }
        if outs.len() > 0 and self.guarded > 0 { return false }
        var n_int = 0
        var n_float = 0
        for o in outs {
            for (pn, pc) in params {
                if pn == o {
                    if pc == "F" { n_float += 1 } else { n_int += 1 }
                }
            }
        }
        if n_int > 6 or n_float > 8 { return false }
        let rname = f"__tier_{self.fname}_{self.regions.len()}"
        var func: Func? = null
        try {
            func = Builder(self.unit, self.fname).build_region(loop_node, params, outs)
        } catch e: ValueError {
            return false
        }
        let text = _slice(self.source, s0, s1)
        self.regions.push(
            Region(rname, s0, s1, params, outs, text, func ?? (throw ValueError("tier: region")))
        )
        return true
    }
}

fn _slice(source: str, start: int, end: int) -> str { return source[start:end] }

fn _word(c: int) -> bool {
    return c >= 97 and c <= 122 or c >= 65 and c <= 90 or c == 95 or c >= 48 and c <= 57
}

fn _idents(text: str) -> list[str] {
    var out: list[str] = []
    var i = 0
    let n = text.len()
    while i < n {
        let c = ord(text[i])
        if _word(c) and not (c >= 48 and c <= 57) {
            let start = i
            while i < n and _word(ord(text[i])) { i += 1 }
            out.push(text[start:i])
        } elif c >= 48 and c <= 57 {
            while i < n and _word(ord(text[i])) { i += 1 }
        } else {
            i += 1
        }
    }
    return out
}

#: The source of region `r` as a function the interpreter can run as the fallback.
pub fn region_source(r: Region) -> str {
    var ps: list[str] = []
    var pre = ""
    for (name, code) in r.params {
        if name in r.outs {
            ps.push(f"__in_{name}: {_SPELL[code]}")
            pre += f"    var {name}: {_SPELL[code]} = __in_{name}\n"
        } else {
            ps.push(f"{name}: {_SPELL[code]}")
        }
    }
    var ret_ty = "void"
    var ret = ""
    if r.outs.len() == 1 {
        ret_ty = _spell_of(r, r.outs[0])
        ret = f"    return {r.outs[0]}\n"
    } elif r.outs.len() > 1 {
        var tys: list[str] = []
        for o in r.outs { tys.push(_spell_of(r, o)) }
        ret_ty = f"tuple[{', '.join(tys)}]"
        ret = f"    return ({', '.join(r.outs)})\n"
    }
    return f"\nfn {r.name}({', '.join(ps)}) -> {ret_ty} {{\n{pre}    {r.text}\n{ret}}}\n"
}

fn _spell_of(r: Region, name: str) -> str {
    for (n, code) in r.params {
        if n == name { return _SPELL[code] }
    }
    return "int"
}

#: The statement text that replaces region `r` at its call site, padded to the same lines.
pub fn call_source(r: Region, index: int) -> str {
    var args: list[str] = []
    for (name, _c) in r.params { args.push(name) }
    let call = f"{r.name}({', '.join(args)})"
    var text = ""
    if r.outs.len() == 0 {
        text = call
    } elif r.outs.len() == 1 {
        text = f"{r.outs[0]} = {call}"
    } else {
        let tmp = f"__tier_r{index}"
        text = f"let {tmp} = {call}"
        for (k, o) in r.outs.enumerate() { text += f"\n{o} = {tmp}[{k}]" }
    }
    var lines = 0
    for ch in r.text {
        if ch == "\n" { lines += 1 }
    }
    var used = 0
    for ch in text {
        if ch == "\n" { used += 1 }
    }
    while used < lines {
        text += "\n"
        used += 1
    }
    return text
}
