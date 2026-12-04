#: Recognises matrix-multiply loop nests in the checked AST for the SME path: three counted
#: loops over `0..n` whose body accumulates `A[..] * B[..]` into `C[..]` with affine indices.
from jaithon.ast import Node, NodeKind, OpKind
from jaithon.compile.check.ctx import arg_value
from .sme import G_SET, G_ACC, G_ACCS, G_ADD, G_SUB

#: One term of an affine index: `sign * product(factors)`, times loop variable `iv` or not.
pub class Term {
    pub var sign: int
    pub var iv: str
    pub var factors: list[Node]

    pub fn init(self, sign: int, iv: str, factors: list[Node]) {
        self.sign = sign
        self.iv = iv
        self.factors = factors
    }
}

#: A list access in the nest: the list's name and its index as affine terms.
pub class Access {
    pub var list: str
    pub var terms: list[Term]

    pub fn init(self, list: str, terms: list[Term]) {
        self.list = list
        self.terms = terms
    }

    #: The terms multiplying loop variable `iv` (empty for the base).
    pub fn coef(self, iv: str) -> list[Term] {
        var out: list[Term] = []
        for t in self.terms {
            if t.iv == iv { out.push(Term(t.sign, "", t.factors)) }
        }
        return out
    }

    #: True when loop variable `iv` appears in the index.
    pub fn uses(self, iv: str) -> bool {
        for t in self.terms {
            if t.iv == iv { return true }
        }
        return false
    }
}

#: A recognised nest: C (op)= A * B with A indexed by (i, k), B by (k, j), C by (i, j),
#: C contiguous along j. `stops` are the trip counts of i, j and k.
pub class Gemm {
    pub var i: str
    pub var j: str
    pub var k: str
    pub var a: Access
    pub var b: Access
    pub var c: Access
    pub var stops: dict[str, list[Term]]
    pub var mode: int
    #: The accumulator's declaration in the dot-product form.
    pub var acc: Node?

    pub fn init(self, a: Access, b: Access, c: Access) {
        self.i = ""
        self.j = ""
        self.k = ""
        self.a = a
        self.b = b
        self.c = c
        self.stops = {}
        self.mode = G_SET
        self.acc = null
    }
}

#: True when the terms are exactly `+1`.
pub fn is_unit(terms: list[Term]) -> bool {
    if terms.len() != 1 { return false }
    let t = terms[0]
    if t.sign != 1 { return false }
    for f in t.factors {
        if f.kind != NodeKind.IntLit or f.number("intLit") != 1 { return false }
    }
    return true
}

class _Ctx {
    pub var ivs: list[str]
    pub var locals: set[str]
    pub var lets: dict[str, Access]

    pub fn init(self) {
        self.ivs = []
        self.locals = set()
        self.lets = {}
    }
}

fn _aff(node: Node, cx: _Ctx) -> list[Term]? {
    let kind = node.kind
    if kind == NodeKind.IntLit { return [Term(1, "", [node])] }
    if kind == NodeKind.Ident {
        let name = node.text("name")
        if name in cx.ivs { return [Term(1, name, [])] }
        if name in cx.locals { return null }
        return [Term(1, "", [node])]
    }
    if kind == NodeKind.Unary and node.op() == OpKind.Neg {
        let x = _aff(node.require("operand"), cx)
        if x is null { return null }
        var out: list[Term] = []
        for t in x ?? [] { out.push(Term(-t.sign, t.iv, t.factors)) }
        return out
    }
    if kind != NodeKind.Binary { return null }
    let op = node.op()
    let l = _aff(node.require("left"), cx)
    let r = _aff(node.require("right"), cx)
    if l is null or r is null { return null }
    let lt = l ?? []
    let rt = r ?? []
    var out: list[Term] = []
    if op == OpKind.Add or op == OpKind.Sub {
        for t in lt { out.push(t) }
        for t in rt {
            out.push(Term(if op == OpKind.Sub { -t.sign } else { t.sign }, t.iv, t.factors))
        }
        return if out.len() > 16 { null } else { out }
    }
    if op != OpKind.Mul { return null }
    for x in lt {
        for y in rt {
            if x.iv != "" and y.iv != "" { return null }
            var fs: list[Node] = []
            for f in x.factors { fs.push(f) }
            for f in y.factors { fs.push(f) }
            if fs.len() > 2 { return null }
            out.push(Term(x.sign * y.sign, if x.iv != "" { x.iv } else { y.iv }, fs))
        }
    }
    return if out.len() > 16 { null } else { out }
}

fn _invariant(terms: list[Term]) -> bool {
    for t in terms {
        if t.iv != "" { return false }
    }
    return true
}

#: The loop variable and trip count of `for v in 0..stop` / `range(stop)` / `range(0, stop)`.
fn _header(node: Node, cx: _Ctx) -> tuple[str, list[Term]]? {
    if node.kind != NodeKind.For { return null }
    let pat = node.require("pattern")
    if pat.kind != NodeKind.PatBind { return null }
    let it = node.require("iterable")
    var start: Node? = null
    var stop: Node? = null
    if it.kind == NodeKind.Range {
        if it.flag("inclusive") { return null }
        start = it.require("start")
        stop = it.require("stop")
    } elif it.kind == NodeKind.Call and
        it.require("callee").kind == NodeKind.Ident and
        it.require("callee").text("name") == "range" {
        let args = it.records("args")
        if args.len() == 1 {
            stop = arg_value(args[0])
        } elif args.len() == 2 {
            start = arg_value(args[0])
            stop = arg_value(args[1])
        } else {
            return null
        }
    } else {
        return null
    }
    if start is not null {
        let s = start ?? (throw ValueError("tier: start"))
        if s.kind != NodeKind.IntLit or s.number("intLit") != 0 { return null }
    }
    let st = stop ?? (throw ValueError("tier: stop"))
    let terms = _aff(st, cx)
    if terms is null { return null }
    let tt = terms ?? []
    if not _invariant(tt) { return null }
    return (pat.text("name"), tt)
}

fn _stmts(body: Node) -> list[Node] {
    if body.kind == NodeKind.Block { return body.child_list("stmts") }
    return [body]
}

#: `name[index]` with an affine index, or a hoisted local holding one.
fn _access(node: Node, cx: _Ctx, lists: set[str]) -> Access? {
    if node.kind == NodeKind.Ident {
        let name = node.text("name")
        if name in cx.lets { return cx.lets[name] }
        return null
    }
    if node.kind != NodeKind.Index { return null }
    let obj = node.require("object")
    if obj.kind != NodeKind.Ident { return null }
    let name = obj.text("name")
    if name not in lists or name in cx.locals or name in cx.ivs { return null }
    let terms = _aff(node.require("index"), cx)
    if terms is null { return null }
    return Access(name, terms ?? [])
}

fn _product(node: Node, cx: _Ctx, lists: set[str]) -> tuple[Access, Access]? {
    if node.kind != NodeKind.Binary or node.op() != OpKind.Mul { return null }
    let x = _access(node.require("left"), cx, lists)
    let y = _access(node.require("right"), cx, lists)
    if x is null or y is null { return null }
    return (x ?? (throw ValueError("tier: x")), y ?? (throw ValueError("tier: y")))
}

#: Statements before the inner loop: `let t = X[..]` loads, kept for substitution.
fn _hoisted(stmt: Node, cx: _Ctx, lists: set[str]) -> bool {
    if stmt.kind != NodeKind.VarDecl { return false }
    let pat = stmt.require("pattern")
    let init = stmt.child("init")
    if pat.kind != NodeKind.PatBind or init is null { return false }
    let name = pat.text("name")
    if name in cx.ivs or name in cx.locals { return false }
    let acc = _access(init ?? (throw ValueError("tier: init")), cx, lists)
    if acc is null { return false }
    cx.lets[name] = acc ?? (throw ValueError("tier: acc"))
    cx.locals.add(name)
    return true
}

fn _assign_to(stmt: Node, cx: _Ctx, lists: set[str]) -> Access? {
    if stmt.kind != NodeKind.Assign { return null }
    let target = stmt.require("target")
    if target.kind != NodeKind.Index { return null }
    return _access(target, cx, lists)
}

fn _is_zero(node: Node) -> bool {
    if node.kind == NodeKind.FloatLit {
        let v: float = node.get("floatLit")
        return v == 0.0
    }
    return node.kind == NodeKind.IntLit and node.number("intLit") == 0
}

#: `s += X * Y` or `s = s + X * Y`.
fn _accumulate(stmt: Node, s: str, cx: _Ctx, lists: set[str]) -> tuple[Access, Access]? {
    if stmt.kind != NodeKind.Assign { return null }
    let target = stmt.require("target")
    if target.kind != NodeKind.Ident or target.text("name") != s { return null }
    let value = stmt.require("value")
    if stmt.flag("isCompound") {
        if stmt.op() != OpKind.Add { return null }
        return _product(value, cx, lists)
    }
    if value.kind != NodeKind.Binary or value.op() != OpKind.Add { return null }
    let left = value.require("left")
    if left.kind != NodeKind.Ident or left.text("name") != s { return null }
    return _product(value.require("right"), cx, lists)
}

#: The nest rooted at the `for` statement `node`, or null. `lists` are the list names in scope.
pub fn match_gemm(node: Node, lists: set[str]) -> Gemm? {
    let cx = _Ctx()
    var stops: dict[str, list[Term]] = {}
    var loops: list[Node] = []
    var cur = node
    var dot: tuple[str, Node]? = null
    var store: Node? = null
    while loops.len() < 3 {
        let h = _header(cur, cx)
        if h is null { return null }
        let (v, stop) = h ?? (throw ValueError("tier: header"))
        if v in cx.ivs or v in cx.locals { return null }
        cx.ivs.push(v)
        stops[v] = stop
        loops.push(cur)
        let body = _stmts(cur.require("body"))
        if loops.len() == 3 {
            if body.len() != 1 { return null }
            break
        }
        var inner: Node? = null
        var after: list[Node] = []
        for st in body {
            if inner is not null {
                after.push(st)
                continue
            }
            if st.kind == NodeKind.For {
                inner = st
                continue
            }
            if loops.len() == 2 and dot is null and st.kind == NodeKind.VarDecl {
                let init = st.child("init")
                let pat = st.require("pattern")
                if init is not null and
                    _is_zero(init ?? (throw ValueError("tier: init"))) and
                    pat.kind == NodeKind.PatBind {
                    let name = pat.text("name")
                    if name in cx.ivs or name in cx.locals { return null }
                    cx.locals.add(name)
                    dot = (name, st)
                    continue
                }
            }
            if not _hoisted(st, cx, lists) { return null }
        }
        if inner is null { return null }
        if dot is not null {
            if loops.len() != 2 or after.len() != 1 { return null }
            store = after[0]
        } elif after.len() != 0 {
            return null
        }
        cur = inner ?? (throw ValueError("tier: inner"))
    }
    let last = _stmts(loops[2].require("body"))[0]
    var c: Access? = null
    var pair: tuple[Access, Access]? = null
    var mode = G_SET
    var acc: Node? = null
    if dot is not null {
        let (s, decl) = dot ?? (throw ValueError("tier: dot"))
        acc = decl
        pair = _accumulate(last, s, cx, lists)
        let st = store ?? (throw ValueError("tier: store"))
        c = _assign_to(st, cx, lists)
        if st.kind != NodeKind.Assign { return null }
        let value = st.require("value")
        if value.kind != NodeKind.Ident or value.text("name") != s { return null }
        if st.flag("isCompound") {
            if st.op() == OpKind.Add {
                mode = G_ADD
            } elif st.op() == OpKind.Sub {
                mode = G_SUB
            } else {
                return null
            }
        }
    } else {
        if last.kind != NodeKind.Assign or not last.flag("isCompound") { return null }
        if last.op() == OpKind.Add {
            mode = G_ACC
        } elif last.op() == OpKind.Sub {
            mode = G_ACCS
        } else {
            return null
        }
        c = _assign_to(last, cx, lists)
        pair = _product(last.require("value"), cx, lists)
    }
    if c is null or pair is null { return null }
    let ca = c ?? (throw ValueError("tier: c"))
    let (x, y) = pair ?? (throw ValueError("tier: pair"))
    if ca.list == x.list or ca.list == y.list { return null }
    var k = ""
    if dot is not null {
        k = cx.ivs[2]
    } else {
        for v in cx.ivs {
            if not ca.uses(v) { k = v }
        }
    }
    var ij: list[str] = []
    for v in cx.ivs {
        if v != k { ij.push(v) }
    }
    if k == "" or ij.len() != 2 or ca.uses(k) or not ca.uses(ij[0]) or not ca.uses(ij[1]) {
        return null
    }
    var i = ij[0]
    var j = ij[1]
    if not is_unit(ca.coef(j)) {
        i = ij[1]
        j = ij[0]
    }
    if not is_unit(ca.coef(j)) { return null }
    var a = x
    var b = y
    if not (x.uses(i) and x.uses(k) and not x.uses(j)) {
        a = y
        b = x
    }
    if not (a.uses(i) and a.uses(k) and not a.uses(j)) { return null }
    if not (b.uses(k) and b.uses(j) and not b.uses(i)) { return null }
    if not is_unit(a.coef(i)) and not is_unit(a.coef(k)) { return null }
    if not is_unit(b.coef(j)) and not is_unit(b.coef(k)) { return null }
    let g = Gemm(a, b, ca)
    g.i = i
    g.j = j
    g.k = k
    g.stops = stops
    g.mode = mode
    g.acc = acc
    return g
}

#: The trip count of `for x in 0..stop { c[x] = 0.0 }` clearing list `c`, or null.
pub fn match_zero(node: Node, c: str) -> list[Term]? {
    let cx = _Ctx()
    let h = _header(node, cx)
    if h is null { return null }
    let (v, stop) = h ?? (throw ValueError("tier: header"))
    let body = _stmts(node.require("body"))
    if body.len() != 1 or body[0].kind != NodeKind.Assign or body[0].flag("isCompound") {
        return null
    }
    let target = body[0].require("target")
    if target.kind != NodeKind.Index { return null }
    let obj = target.require("object")
    let idx = target.require("index")
    if obj.kind != NodeKind.Ident or obj.text("name") != c { return null }
    if idx.kind != NodeKind.Ident or idx.text("name") != v { return null }
    if not _is_zero(body[0].require("value")) { return null }
    return stop
}
