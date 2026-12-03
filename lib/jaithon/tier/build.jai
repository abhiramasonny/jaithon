#: Checked AST to typed SSA: structured control flow to a CFG with block parameters,
#: checked arithmetic and list accesses as trapping ops, and inlining of small typed callees.
from jaithon.ast import Node, NodeKind, OpKind
from jaithon.compile.check.ctx import Ctx, arg_value, param_type
from jaithon.compile.check.kinds import TyKind
from jaithon.compile.check.ty import Type
from jaithon.compile.jaic.bits import float_bits
from .ir import Func, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, E_I64, E_F64, E_U8
from .ir import O_ARG, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR, O_IXOR
from .ir import O_ISHL, O_ISHR, O_INEG, O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FNEG, O_FABS
from .ir import O_FSQRT, O_FFLOOR, O_FCEIL, O_FTRUNC, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL
from .ir import O_LOAD, O_STORE, O_CALL, O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO
from .ir import O_INDEX, O_F2I, O_ABSO, O_UCHK, O_IMIN, O_IMAX, O_FMIN, O_FMAX
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET
from .ir import S_FDIV0, S_SQRT, S_DIV0, S_SHIFT, S_F2I, S_NANCMP, C_UO

#: Callees at most this many AST nodes are inlined at every call site.
pub const INLINE_NODES: int = 400

#: One function the unit compiles, with what the builder needs to call it.
pub class FnInfo {
    pub var name: str
    pub var decl: Node
    pub var index: int
    pub var nodes: int
    pub var recursive: bool

    pub fn init(self, name: str, decl: Node, index: int) {
        self.name = name
        self.decl = decl
        self.index = index
        self.nodes = 0
        self.recursive = false
    }
}

#: The functions, constants and intrinsic names of one source file.
pub class Unit {
    pub var ctx: Ctx
    pub var fns: dict[str, FnInfo]
    pub var order: list[str]
    pub var consts: dict[str, Node]
    #: Local names bound to `std.math` functions, to the function's own name.
    pub var math: dict[str, str]
    #: Local names bound to the `std.math` module.
    pub var math_mods: set[str]

    pub fn init(self, ctx: Ctx) {
        self.ctx = ctx
        self.fns = {}
        self.order = []
        self.consts = {}
        self.math = {}
        self.math_mods = set()
    }

    #: Register `decl` as a compilable function and return its index.
    pub fn add(self, name: str, decl: Node) -> int {
        if name in self.fns { return self.fns[name].index }
        let info = FnInfo(name, decl, self.order.len())
        info.nodes = _count_nodes(decl)
        self.fns[name] = info
        self.order.push(name)
        return info.index
    }
}

fn _count_nodes(node: Node) -> int {
    var n = 1
    for c in node.children() { n += _count_nodes(c) }
    return n
}

class _Join {
    pub var block: int
    pub var keys: list[str]
    pub var edges: list[tuple[int, int, dict[str, int]]]

    pub fn init(self, block: int, keys: list[str]) {
        self.block = block
        self.keys = keys
        self.edges = []
    }
}

class _LoopCtx {
    pub var brk: _Join
    pub var cont: _Join
    pub var label: str

    pub fn init(self, brk: _Join, cont: _Join, label: str) {
        self.brk = brk
        self.cont = cont
        self.label = label
    }
}

class _View {
    pub var ptr: int
    pub var len: int
    pub var elem: int
    pub var param: int

    pub fn init(self, ptr: int, len: int, elem: int, param: int) {
        self.ptr = ptr
        self.len = len
        self.elem = elem
        self.param = param
    }
}

#: The kind code of a type the tier accepts, or "" when it cannot.
pub fn kind_code(t: Type?) -> str {
    if t is null { return "" }
    if t.kind == TyKind.Int { return "I" }
    if t.kind == TyKind.Float { return "F" }
    if t.kind == TyKind.Bool { return "B" }
    if t.kind == TyKind.List and t.args.len() == 1 {
        let e = t.args[0].kind
        if e == TyKind.Float { return "f" }
        if e == TyKind.Int { return "i" }
        if e == TyKind.Bool { return "b" }
    }
    return ""
}

fn _ty_of_code(c: str) -> int {
    if c == "I" { return T_I64 }
    if c == "F" { return T_F64 }
    if c == "B" { return T_BOOL }
    return T_PTR
}

fn _elem_of_code(c: str) -> int {
    if c == "f" { return E_F64 }
    if c == "i" { return E_I64 }
    return E_U8
}

fn _elem_ty(elem: int) -> int {
    if elem == E_F64 { return T_F64 }
    if elem == E_I64 { return T_I64 }
    return T_BOOL
}

fn _unsupported(what: str) -> void { throw ValueError(f"tier: {what}") }

fn _inline_limit() -> int {
    let s = __prim__.os_env("JAITHON_TIER_INLINE") ?? ""
    if s == "" { return INLINE_NODES }
    return int(s)
}

#: Builds one function's SSA from its checked declaration.
pub class Builder {
    pub var f: Func
    pub var unit: Unit
    pub var ctx: Ctx
    pub var cur: int
    pub var env: dict[str, int]
    pub var names: dict[str, str]
    pub var views: list[_View]
    pub var lnames: dict[str, int]
    pub var scopes: list[list[tuple[str, str, int]]]
    pub var loops: list[_LoopCtx]
    pub var ret_join: _Join?
    pub var ret_tys: list[int]
    pub var counter: int
    pub var inlining: list[str]
    pub var self_index: int
    #: Every user name bound to the value at a block's entry, for the outliner.
    pub var nparams: int
    pub var int_args: int
    pub var float_args: int

    pub fn init(self, unit: Unit, name: str) {
        self.f = Func(name)
        self.unit = unit
        self.ctx = unit.ctx
        self.cur = 0
        self.env = {}
        self.names = {}
        self.views = []
        self.lnames = {}
        self.scopes = []
        self.loops = []
        self.ret_join = null
        self.ret_tys = []
        self.counter = 0
        self.inlining = [name]
        self.self_index = if name in unit.fns { unit.fns[name].index } else { -1 }
        self.nparams = 0
        self.int_args = 0
        self.float_args = 0
    }

    #: Lower the function declaration `decl` into `self.f`.
    pub fn build(self, decl: Node) -> Func {
        let entry = self.f.new_block()
        self.cur = entry
        var sig = ""
        self._push_scope()
        for record in decl.records("params") {
            let name: str = record["name"]
            if name == "self" { _unsupported("a method") }
            if record.get("isVariadic", false) or record.get("isKwRest", false) {
                _unsupported("a variadic parameter")
            }
            let code = kind_code(self.ctx.resolved_type(param_type(record)))
            if code == "" { _unsupported(f"parameter `{name}` has a type the tier does not compile") }
            sig += code
            let ty = _ty_of_code(code)
            if ty == T_PTR {
                let ptr = self.f.emit(entry, O_ARG, T_PTR, [], self.int_args)
                let length = self.f.emit(entry, O_ARG, T_I64, [], self.int_args + 1)
                self.int_args += 2
                self._declare_list(name, _View(ptr, length, _elem_of_code(code), self.nparams))
            } elif ty == T_F64 {
                self._declare(name, self.f.emit(entry, O_ARG, T_F64, [], 1000 + self.float_args))
                self.float_args += 1
            } else {
                self._declare(name, self.f.emit(entry, O_ARG, ty, [], self.int_args))
                self.int_args += 1
            }
            self.nparams += 1
        }
        self.f.sig = sig
        self.ret_tys = self._ret_tys(decl)
        self.f.rets = self.ret_tys
        let body = decl.require("body")
        if decl.flag("isExprBody") or body.kind != NodeKind.Block {
            self._return_values(body)
        } else {
            self._block(body)
        }
        if self.cur >= 0 {
            if self.ret_tys.len() > 0 { _unsupported("a path that falls off the end without a return") }
            self._ret([])
        }
        self._pop_scope()
        return self.f
    }

    #: Lower the loop statement `stmt` as a function of `params` (name, kind code) that
    #: returns the final values of `outs`, the scalars it assigns.
    pub fn build_region(self, stmt: Node, params: list[tuple[str, str]], outs: list[str]) -> Func {
        let entry = self.f.new_block()
        self.cur = entry
        var sig = ""
        self._push_scope()
        for (name, code) in params {
            sig += code
            let ty = _ty_of_code(code)
            if ty == T_PTR {
                let ptr = self.f.emit(entry, O_ARG, T_PTR, [], self.int_args)
                let length = self.f.emit(entry, O_ARG, T_I64, [], self.int_args + 1)
                self.int_args += 2
                self._declare_list(name, _View(ptr, length, _elem_of_code(code), self.nparams))
            } elif ty == T_F64 {
                self._declare(name, self.f.emit(entry, O_ARG, T_F64, [], 1000 + self.float_args))
                self.float_args += 1
            } else {
                self._declare(name, self.f.emit(entry, O_ARG, ty, [], self.int_args))
                self.int_args += 1
            }
            self.nparams += 1
        }
        self.f.sig = sig
        var tys: list[int] = []
        for o in outs {
            let key = self.names.get(o, "")
            if key == "" { _unsupported(f"region output `{o}` is not a scalar parameter") }
            tys.push(self._vty(self.env[key]))
        }
        self.ret_tys = tys
        self.f.rets = tys
        self._stmt(stmt)
        if self.cur >= 0 {
            var vals: list[int] = []
            for o in outs { vals.push(self.env[self.names[o]]) }
            self._ret(vals)
        }
        self._pop_scope()
        return self.f
    }

    fn _ret_tys(self, decl: Node) -> list[int] {
        let te = decl.type_field("returnType")
        if te is null { return [] }
        let t = self.ctx.resolved_type(te)
        if t is null { return [] }
        if t.kind == TyKind.Null { return [] }
        if t.kind == TyKind.Class and t.name == "void" { return [] }
        if t.kind == TyKind.Tuple {
            var out: list[int] = []
            for a in t.args {
                let c = kind_code(a)
                if c == "" or c == "f" or c == "i" or c == "b" { _unsupported("a tuple result with a non-scalar part") }
                out.push(_ty_of_code(c))
            }
            return out
        }
        let c = kind_code(t)
        if c == "" or c == "f" or c == "i" or c == "b" { _unsupported("a result type the tier does not compile") }
        return [_ty_of_code(c)]
    }

    fn _ty(self, node: Node) -> int {
        let c = kind_code(self.ctx.type_of(node))
        if c == "" { return T_VOID }
        return _ty_of_code(c)
    }

    fn _vty(self, v: int) -> int { return self.f.vals[v].ty }

    fn _emit(self, op: int, ty: int, args: list[int], imm: int = 0) -> int {
        return self.f.emit(self.cur, op, ty, args, imm)
    }

    fn ci(self, value: int) -> int { return self.f.ci(value) }

    fn cb(self, value: bool) -> int { return self.f.ci(if value { 1 } else { 0 }, T_BOOL) }

    fn cf(self, value: float) -> int { return self.f.cf(value, float_bits(value)) }

    fn _push_scope(self) -> void { self.scopes.push([]) }

    fn _pop_scope(self) -> void {
        let declared = self.scopes.pop()
        var k = declared.len() - 1
        while k >= 0 {
            let (name, old, old_list) = declared[k]
            let key = self.names.get(name, "")
            if key != "" and key != old and key in self.env { self.env.remove(key) }
            if old == "" {
                if name in self.names { self.names.remove(name) }
            } else {
                self.names[name] = old
            }
            if old_list < 0 {
                if name in self.lnames { self.lnames.remove(name) }
            } else {
                self.lnames[name] = old_list
            }
            k -= 1
        }
    }

    fn _record(self, name: str) -> void {
        let top = self.scopes[self.scopes.len() - 1]
        top.push((name, self.names.get(name, ""), self.lnames.get(name, -1)))
    }

    fn _declare(self, name: str, value: int) -> void {
        self._record(name)
        self.counter += 1
        let key = f"{name}#{self.counter}"
        self.names[name] = key
        if name in self.lnames { self.lnames.remove(name) }
        self.env[key] = value
    }

    fn _declare_list(self, name: str, view: _View) -> void {
        self._record(name)
        if name in self.names { self.names.remove(name) }
        self.lnames[name] = self.views.len()
        self.views.push(view)
    }

    fn _visible(self) -> list[str] {
        var out: list[str] = []
        for key in self.names.values() { out.push(key) }
        return out
    }

    fn _new_join(self) -> _Join { return _Join(self.f.new_block(), self._visible()) }

    fn _edge(self, j: _Join) -> void {
        if self.cur < 0 { return }
        let b = self.f.blocks[self.cur]
        b.kind = K_JMP
        b.succ = [j.block]
        b.succ_args = [[]]
        j.edges.push((self.cur, 0, self.env.copy()))
        self.cur = -1
    }

    #: Seal `j`: give its block one parameter per key whose incoming values differ.
    fn _seal(self, j: _Join) -> void {
        if j.edges.len() == 0 {
            self.cur = -1
            return
        }
        var env: dict[str, int] = self.env.copy()
        for key in j.keys {
            var first = -1
            var same = true
            var present = true
            for (_from, _s, e) in j.edges {
                let v = e.get(key, -1)
                if v < 0 {
                    present = false
                    break
                }
                if first < 0 {
                    first = v
                } elif v != first {
                    same = false
                }
            }
            if not present { continue }
            if same {
                env[key] = first
                continue
            }
            let p = self.f.add_param(j.block, self._vty(first))
            for (src, s, e) in j.edges {
                var v = e[key]
                self.f.blocks[src].succ_args[s].push(v)
            }
            env[key] = p
        }
        self.env = env
        self.cur = j.block
    }

    fn _branch(self, cond: int, t: int, e: int) -> void {
        let b = self.f.blocks[self.cur]
        b.kind = K_BR
        b.cond = cond
        b.succ = [t, e]
        b.succ_args = [[], []]
        self.cur = -1
    }

    fn _ret(self, values: list[int]) -> void {
        let b = self.f.blocks[self.cur]
        b.kind = K_RET
        b.rets = values
        self.cur = -1
    }

    fn _block(self, node: Node) -> void {
        self._push_scope()
        for stmt in node.child_list("stmts") {
            if self.cur < 0 { break }
            self._stmt(stmt)
        }
        self._pop_scope()
    }

    fn _body(self, node: Node?) -> void {
        if node is null { return }
        if node.kind == NodeKind.Block {
            self._block(node)
        } else {
            self._push_scope()
            self._stmt(node)
            self._pop_scope()
        }
    }

    fn _stmt(self, node: Node) -> void {
        let kind = node.kind
        if kind == NodeKind.VarDecl {
            self._var_decl(node)
        } elif kind == NodeKind.Assign {
            self._assign(node)
        } elif kind == NodeKind.ExprStmt {
            self._effect(node.require("expr"))
        } elif kind == NodeKind.If {
            self._if(node)
        } elif kind == NodeKind.While or kind == NodeKind.Loop {
            self._while(node)
        } elif kind == NodeKind.For {
            self._for(node)
        } elif kind == NodeKind.Block {
            self._block(node)
        } elif kind == NodeKind.Break or kind == NodeKind.Continue {
            self._jump_out(node)
        } elif kind == NodeKind.Return {
            let value = node.child("value")
            if value is null {
                if self.ret_tys.len() > 0 { _unsupported("a bare return in a function with a result") }
                self._return([])
            } else {
                self._return_values(value)
            }
        } else {
            _unsupported(f"statement {kind}")
        }
    }

    fn _return_values(self, value: Node) -> void {
        if self.ret_tys.len() > 1 {
            if value.kind != NodeKind.TupleLit { _unsupported("a tuple result that is not a tuple literal") }
            let items = value.child_list("items")
            if items.len() != self.ret_tys.len() { _unsupported("a tuple of the wrong size") }
            var out: list[int] = []
            for (k, item) in items.enumerate() { out.push(self._coerce(self._expr(item), self.ret_tys[k])) }
            self._return(out)
            return
        }
        if self.ret_tys.len() == 0 {
            self._effect(value)
            if self.cur >= 0 { self._return([]) }
            return
        }
        self._return([self._coerce(self._expr(value), self.ret_tys[0])])
    }

    fn _return(self, values: list[int]) -> void {
        if self.cur < 0 { return }
        if self.ret_join is not null {
            for (k, v) in values.enumerate() { self.env[f"#ret{k}"] = v }
            self._edge(self.ret_join ?? (throw ValueError("tier: lost the inline join")))
            return
        }
        self._ret(values)
    }

    fn _coerce(self, v: int, ty: int) -> int {
        let have = self._vty(v)
        if have == ty or ty == T_VOID { return v }
        if ty == T_F64 and have == T_I64 { return self._i2f(v) }
        if ty == T_I64 and have == T_BOOL { return v }
        _unsupported(f"a value of type {have} where {ty} is expected")
        return v
    }

    fn _i2f(self, v: int) -> int {
        let x = self.f.vals[v]
        if x.op == O_CI { return self.cf(float(x.imm)) }
        return self._emit(O_I2F, T_F64, [v])
    }

    fn _var_decl(self, node: Node) -> void {
        let pat = node.require("pattern")
        if pat.kind != NodeKind.PatBind { _unsupported("a destructuring declaration") }
        let name = pat.text("name")
        let init = node.child("init")
        if init is null { _unsupported("a declaration without a value") }
        let init_node = init ?? (throw ValueError("tier: no init"))
        let code = kind_code(self.ctx.type_of(pat))
        if code == "f" or code == "i" or code == "b" {
            if init_node.kind != NodeKind.Ident or init_node.text("name") not in self.lnames {
                _unsupported("a list value other than a parameter")
            }
            let view = self.views[self.lnames[init_node.text("name")]]
            self._declare_list(name, view)
            return
        }
        if code == "" { _unsupported(f"local `{name}` has a type the tier does not compile") }
        let value = self._coerce(self._expr(init_node), _ty_of_code(code))
        if self.cur < 0 { return }
        self._declare(name, value)
    }

    fn _assign(self, node: Node) -> void {
        let target = node.require("target")
        let compound = node.flag("isCompound")
        if target.kind == NodeKind.Ident {
            let name = target.text("name")
            let key = self.names.get(name, "")
            if key == "" { _unsupported(f"assignment to `{name}`, which is not a local scalar") }
            let ty = self._vty(self.env[key])
            var value = -1
            if compound {
                value = self._binop(node.op(), self.env[key], self._expr(node.require("value")), ty)
            } else {
                value = self._expr(node.require("value"))
            }
            if self.cur < 0 { return }
            self.env[key] = self._coerce(value, ty)
            return
        }
        if target.kind != NodeKind.Index { _unsupported("an assignment target other than a name or an element") }
        let view = self._view(target.require("object"))
        let raw = self._expr(target.require("index"))
        if self._vty(raw) != T_I64 { _unsupported("a non-int index") }
        let ety = _elem_ty(view.elem)
        if compound {
            let index = self._index(view, raw)
            let old = self._emit(O_LOAD, ety, [view.ptr, index], view.elem)
            let rhs = self._expr(node.require("value"))
            let value = self._coerce(self._binop(node.op(), old, rhs, ety), ety)
            self._emit(O_STORE, T_VOID, [view.ptr, index, value], view.elem)
        } else {
            let value = self._coerce(self._expr(node.require("value")), ety)
            let index = self._index(view, raw)
            self._emit(O_STORE, T_VOID, [view.ptr, index, value], view.elem)
        }
        self.f.written.add(view.param)
    }

    fn _index(self, view: _View, raw: int) -> int {
        return self._emit(O_INDEX, T_I64, [raw, view.len])
    }

    fn _view(self, node: Node) -> _View {
        if node.kind != NodeKind.Ident { _unsupported("a list expression other than a name") }
        let name = node.text("name")
        let at = self.lnames.get(name, -1)
        if at < 0 { _unsupported(f"`{name}` is not a list the tier can see") }
        return self.views[at]
    }

    fn _if(self, node: Node) -> void {
        let join = self._new_join()
        let t = self.f.new_block()
        let e = self.f.new_block()
        self._cond(node.require("cond"), t, e)
        let saved = self.env.copy()
        let saved_names = self.names.copy()
        self.cur = t
        self._body(node.child("thenBranch"))
        self._edge(join)
        self.env = saved.copy()
        self.names = saved_names
        self.cur = e
        let other = node.child("elseBranch")
        if other is not null {
            let o = other ?? (throw ValueError("tier: else"))
            if o.kind == NodeKind.If {
                self._push_scope()
                self._if(o)
                self._pop_scope()
            } else {
                self._body(o)
            }
        }
        self._edge(join)
        self.env = saved
        self._seal(join)
    }

    #: Branch to `t` when `node` is true and to `e` otherwise, short-circuiting `and`/`or`.
    fn _cond(self, node: Node, t: int, e: int) -> void {
        if self.cur < 0 { return }
        if node.kind == NodeKind.Logical {
            let mid = self.f.new_block()
            if node.op() == OpKind.And {
                self._cond(node.require("left"), mid, e)
            } else {
                self._cond(node.require("left"), t, mid)
            }
            self.cur = mid
            self._cond(node.require("right"), t, e)
            return
        }
        if node.kind == NodeKind.Unary and node.op() == OpKind.Not {
            self._cond(node.require("operand"), e, t)
            return
        }
        let c = self._expr(node)
        if self.cur < 0 { return }
        if self._vty(c) != T_BOOL { _unsupported("a condition that is not a bool") }
        let cv = self.f.vals[c]
        if cv.op == O_CI {
            let b = self.f.blocks[self.cur]
            b.kind = K_JMP
            b.succ = [if cv.imm != 0 { t } else { e }]
            b.succ_args = [[]]
            self.cur = -1
            return
        }
        self._branch(c, t, e)
    }

    fn _label(self, node: Node) -> str { return node.opt_text("label") ?? "" }

    fn _while(self, node: Node) -> void {
        let cond_node = node.child("cond")
        var always = cond_node is null
        if cond_node is not null {
            let c = cond_node ?? (throw ValueError("tier: cond"))
            if c.kind == NodeKind.BoolLit and c.flag("boolLit") { always = true }
        }
        let exit = self._new_join()
        let pre = self.f.new_block()
        if always {
            let b = self.f.blocks[self.cur]
            b.kind = K_JMP
            b.succ = [pre]
            b.succ_args = [[]]
            self.cur = pre
        } else {
            self._cond(cond_node ?? (throw ValueError("tier: cond")), pre, exit.block)
            if exit.block in self.f.blocks[self.f.blocks.len() - 1].succ {
            }
            self._note_branch_edge(exit, pre)
            self.cur = pre
        }
        self._loop_body(node.require("body"), exit, cond_node, always, -1, -1, "", false)
    }

    #: Record the env for every edge that `_cond` made into `j.block` from blocks without one.
    fn _note_branch_edge(self, j: _Join, skip: int) -> void {
        for b in self.f.blocks {
            if b.kind != K_BR and b.kind != K_JMP { continue }
            for (s, target) in b.succ.enumerate() {
                if target != j.block { continue }
                var known = false
                for (src, si, _e) in j.edges {
                    if src == b.id and si == s { known = true }
                }
                if not known { j.edges.push((b.id, s, self.env.copy())) }
            }
        }
    }

    #: The rotated loop: `pre` jumps to a header with one parameter per visible scalar,
    #: the body falls into a latch join that re-tests and branches back.
    fn _loop_body(
        self,
        body: Node,
        exit: _Join,
        cond_node: Node?,
        always: bool,
        iv_start: int,
        stop: int,
        iv_name: str,
        inclusive: bool
    ) -> void {
        let f = self.f
        let header = f.new_block()
        let keys = self._visible()
        var entry_args: list[int] = []
        var params: list[int] = []
        var iv = -1
        if iv_start >= 0 {
            iv = f.add_param(header, T_I64)
            entry_args.push(iv_start)
        }
        for key in keys {
            let v = self.env[key]
            let p = f.add_param(header, self._vty(v))
            params.push(p)
            entry_args.push(v)
        }
        let pb = f.blocks[self.cur]
        pb.kind = K_JMP
        pb.succ = [header]
        pb.succ_args = [entry_args]
        for (k, key) in keys.enumerate() { self.env[key] = params[k] }
        self.cur = header
        let latch = self._new_join()
        self.loops.push(_LoopCtx(exit, latch, self._label_of(body)))
        self._push_scope()
        if iv >= 0 { self._declare(iv_name, iv) }
        self._block_or_stmt(body)
        self._pop_scope()
        self._edge(latch)
        self.loops.pop()
        self._seal(latch)
        if self.cur >= 0 {
            var back: list[int] = []
            var cont = -1
            if iv >= 0 {
                let next = self._emit(O_IADD, T_I64, [iv, self.ci(1)])
                let c = if inclusive {
                    self._emit(O_ICMP, T_BOOL, [iv, stop], C_LT)
                } else {
                    self._emit(O_ICMP, T_BOOL, [next, stop], C_LT)
                }
                back.push(next)
                cont = c
            }
            for key in keys { back.push(self.env[key]) }
            if iv >= 0 {
                let lb = f.blocks[self.cur]
                lb.kind = K_BR
                lb.cond = cont
                lb.succ = [header, exit.block]
                lb.succ_args = [back, []]
                lb.hint = 1
                exit.edges.push((self.cur, 1, self.env.copy()))
                self.cur = -1
            } elif always {
                let lb = f.blocks[self.cur]
                lb.kind = K_JMP
                lb.succ = [header]
                lb.succ_args = [back]
                self.cur = -1
            } else {
                let again = f.new_block()
                let before = f.blocks.len()
                self._cond(cond_node ?? (throw ValueError("tier: cond")), again, exit.block)
                self._note_branch_edge(exit, -1)
                let ab = f.blocks[again]
                ab.kind = K_JMP
                ab.succ = [header]
                ab.succ_args = [back]
                for b in f.blocks[before - 1:] {
                    if b.kind == K_BR and b.succ.len() == 2 and b.succ[0] == again { b.hint = 1 }
                }
            }
        }
        self._seal(exit)
    }

    fn _label_of(self, body: Node) -> str { return "" }

    fn _block_or_stmt(self, node: Node) -> void {
        if node.kind == NodeKind.Block {
            for stmt in node.child_list("stmts") {
                if self.cur < 0 { break }
                self._stmt(stmt)
            }
        } else {
            self._stmt(node)
        }
    }

    fn _for(self, node: Node) -> void {
        let pat = node.require("pattern")
        if pat.kind != NodeKind.PatBind { _unsupported("a for pattern") }
        let name = pat.text("name")
        let iterable = node.require("iterable")
        var start = -1
        var stop = -1
        var inclusive = false
        if iterable.kind == NodeKind.Range {
            start = self._expr(iterable.require("start"))
            stop = self._expr(iterable.require("stop"))
            inclusive = iterable.flag("inclusive")
        } elif iterable.kind == NodeKind.Call and
            iterable.require("callee").kind == NodeKind.Ident and
            iterable.require("callee").text("name") == "range" and
            "range" not in self.unit.fns {
            let args = iterable.records("args")
            if args.len() == 1 {
                start = self.ci(0)
                stop = self._expr(arg_value(args[0]) ?? (throw ValueError("tier: range")))
            } elif args.len() == 2 {
                start = self._expr(arg_value(args[0]) ?? (throw ValueError("tier: range")))
                stop = self._expr(arg_value(args[1]) ?? (throw ValueError("tier: range")))
            } else {
                _unsupported("range with a step")
            }
        } else {
            _unsupported("a for loop over something other than a range")
        }
        if self.cur < 0 { return }
        if self._vty(start) != T_I64 or self._vty(stop) != T_I64 { _unsupported("a range over non-ints") }
        let exit = self._new_join()
        let pre = self.f.new_block()
        let guard = self._emit(O_ICMP, T_BOOL, [start, stop], if inclusive { C_LE } else { C_LT })
        let gb = self.f.blocks[self.cur]
        let gv = self.f.vals[guard]
        if self.f.is_ci(start) and self.f.is_ci(stop) {
            let lo = self.f.vals[start].imm
            let hi = self.f.vals[stop].imm
            let runs = if inclusive { lo <= hi } else { lo < hi }
            gb.kind = K_JMP
            gb.succ = [if runs { pre } else { exit.block }]
            gb.succ_args = [[]]
            if not runs { exit.edges.push((gb.id, 0, self.env.copy())) }
        } else {
            gb.kind = K_BR
            gb.cond = guard
            gb.succ = [pre, exit.block]
            gb.succ_args = [[], []]
            gb.hint = 1
            exit.edges.push((gb.id, 1, self.env.copy()))
        }
        self.cur = pre
        if self.f.blocks[pre].preds.len() == 0 and gb.succ[0] != pre {
            self.cur = -1
            self._seal(exit)
            return
        }
        self._loop_body(node.require("body"), exit, null, false, start, stop, name, inclusive)
    }

    fn _jump_out(self, node: Node) -> void {
        if self.loops.len() == 0 { _unsupported("break or continue outside a loop") }
        let label = self._label(node)
        var lp = self.loops[self.loops.len() - 1]
        if label != "" { _unsupported("a labelled break or continue") }
        if node.kind == NodeKind.Break {
            self._edge(lp.brk)
        } else {
            self._edge(lp.cont)
        }
    }

    fn _effect(self, node: Node) -> void {
        if node.kind == NodeKind.Call {
            self._call(node, true)
            return
        }
        self._expr(node)
    }

    fn _expr(self, node: Node) -> int {
        let kind = node.kind
        if kind == NodeKind.IntLit { return self.ci(node.number("intLit")) }
        if kind == NodeKind.FloatLit {
            let value: float = node.get("floatLit")
            return self.cf(value)
        }
        if kind == NodeKind.BoolLit { return self.cb(node.flag("boolLit")) }
        if kind == NodeKind.Ident { return self._ident(node.text("name")) }
        if kind == NodeKind.Cast {
            let inner = self._expr(node.require("operand"))
            let ty = self._ty(node)
            if ty == T_F64 and self._vty(inner) == T_I64 { return self._i2f(inner) }
            if ty == self._vty(inner) { return inner }
            _unsupported("a cast the tier does not compile")
        }
        if kind == NodeKind.Unary { return self._unary(node) }
        if kind == NodeKind.Binary {
            let left = self._expr(node.require("left"))
            let right = self._expr(node.require("right"))
            return self._binop(node.op(), left, right, self._ty(node))
        }
        if kind == NodeKind.Logical or kind == NodeKind.Ternary or kind == NodeKind.IfExpr {
            return self._select_expr(node)
        }
        if kind == NodeKind.CompareChain { return self._chain(node) }
        if kind == NodeKind.Index {
            let view = self._view(node.require("object"))
            let raw = self._expr(node.require("index"))
            if self._vty(raw) != T_I64 { _unsupported("a non-int index") }
            let index = self._index(view, raw)
            return self._emit(O_LOAD, _elem_ty(view.elem), [view.ptr, index], view.elem)
        }
        if kind == NodeKind.Call {
            let r = self._call(node, false)
            if r < 0 { _unsupported("a void call used as a value") }
            return r
        }
        _unsupported(f"expression {kind}")
        return -1
    }

    fn _ident(self, name: str) -> int {
        let key = self.names.get(name, "")
        if key != "" { return self.env[key] }
        if name in self.unit.consts {
            let saved_env = self.env
            let saved_names = self.names
            self.env = {}
            self.names = {}
            let v = self._expr(self.unit.consts[name])
            self.env = saved_env
            self.names = saved_names
            let x = self.f.vals[v]
            if x.op != O_CI and x.op != O_CF { _unsupported(f"constant `{name}` is not a literal") }
            return v
        }
        _unsupported(f"unknown name `{name}`")
        return -1
    }

    fn _unary(self, node: Node) -> int {
        let op = node.op()
        let operand = self._expr(node.require("operand"))
        let ty = self._vty(operand)
        if op == OpKind.Pos { return operand }
        if op == OpKind.Neg {
            if ty == T_F64 { return self._emit(O_FNEG, T_F64, [operand]) }
            if ty != T_I64 { _unsupported("negation of a non-number") }
            return self._emit(O_NEGO, T_I64, [operand])
        }
        if op == OpKind.Not {
            if ty != T_BOOL { _unsupported("`not` on a non-bool") }
            return self._emit(O_NOT, T_BOOL, [operand])
        }
        if op == OpKind.Bnot {
            if ty != T_I64 { _unsupported("`~` on a non-int") }
            return self._emit(O_IXOR, T_I64, [operand, self.ci(-1)])
        }
        _unsupported(f"unary {op}")
        return -1
    }

    #: Value-producing `and`, `or`, and conditional expressions, through a join.
    fn _select_expr(self, node: Node) -> int {
        let kind = node.kind
        let join = self._new_join()
        let t = self.f.new_block()
        let e = self.f.new_block()
        let key = f"#sel{self.counter}"
        self.counter += 1
        let want = self._ty(node)
        if kind == NodeKind.Logical {
            let left = node.require("left")
            let is_and = node.op() == OpKind.And
            let lv = self._expr(left)
            if self.cur < 0 { return -1 }
            if self._vty(lv) != T_BOOL { _unsupported("`and`/`or` on non-bools") }
            self._branch(lv, t, e)
            self.cur = if is_and { e } else { t }
            self.env[key] = lv
            self._edge(join)
            self.cur = if is_and { t } else { e }
            let rv = self._expr(node.require("right"))
            if self.cur >= 0 {
                self.env[key] = rv
                self._edge(join)
            }
        } else {
            let cond = node.require("cond")
            var then_node: Node? = null
            var else_node: Node? = null
            if kind == NodeKind.Ternary {
                then_node = node.child("thenExpr")
                else_node = node.child("elseExpr")
            } else {
                then_node = node.child("thenBranch")
                else_node = node.child("elseBranch")
            }
            self._cond(cond, t, e)
            self.cur = t
            let tv = self._coerce(self._branch_value(then_node ?? (throw ValueError("tier: then"))), want)
            if self.cur >= 0 {
                self.env[key] = tv
                self._edge(join)
            }
            self.cur = e
            let ev = self._coerce(self._branch_value(else_node ?? (throw ValueError("tier: else"))), want)
            if self.cur >= 0 {
                self.env[key] = ev
                self._edge(join)
            }
        }
        join.keys.push(key)
        self._seal(join)
        if self.cur < 0 { return -1 }
        let out = self.env[key]
        self.env.remove(key)
        return out
    }

    fn _branch_value(self, node: Node) -> int {
        if node.kind != NodeKind.Block { return self._expr(node) }
        let stmts = node.child_list("stmts")
        if stmts.len() != 1 or stmts[0].kind != NodeKind.ExprStmt { _unsupported("an if-expression branch with statements") }
        return self._expr(stmts[0].require("expr"))
    }

    fn _chain(self, node: Node) -> int {
        let operands = node.child_list("operands")
        let ops: list[OpKind] = node.get("ops")
        var prev = self._expr(operands[0])
        var acc = -1
        for (k, op) in ops.enumerate() {
            let nxt = self._expr(operands[k + 1])
            let c = self._binop(op, prev, nxt, T_BOOL)
            acc = if acc < 0 { c } else { self._emit(O_IAND, T_BOOL, [acc, c]) }
            prev = nxt
        }
        return acc
    }

    fn _binop(self, op: OpKind, left: int, right: int, want: int) -> int {
        let lt = self._vty(left)
        let rt = self._vty(right)
        let is_cmp = op == OpKind.Lt or
            op == OpKind.Le or
            op == OpKind.Gt or
            op == OpKind.Ge or
            op == OpKind.Eq or
            op == OpKind.Ne
        if is_cmp {
            if lt == T_F64 or rt == T_F64 {
                if (lt != T_F64 and lt != T_I64) or (rt != T_F64 and rt != T_I64) { _unsupported("a mixed comparison") }
                let fa = self._as_f(left)
                let fb = self._as_f(right)
                let c = _cond(op)
                if c != C_EQ and c != C_NE { self._nan_check(fa, fb, c) }
                return self._emit(O_FCMP, T_BOOL, [fa, fb], c)
            }
            if lt != rt { _unsupported("a comparison of different types") }
            return self._emit(O_ICMP, T_BOOL, [left, right], _cond(op))
        }
        if lt == T_BOOL and rt == T_BOOL {
            if op == OpKind.Band { return self._emit(O_IAND, T_BOOL, [left, right]) }
            if op == OpKind.Bor { return self._emit(O_IOR, T_BOOL, [left, right]) }
            if op == OpKind.Bxor { return self._emit(O_IXOR, T_BOOL, [left, right]) }
            _unsupported(f"bool operator {op}")
        }
        if op == OpKind.Div {
            if lt == T_I64 and rt == T_I64 {
                let z = self._emit(O_ICMP, T_BOOL, [right, self.ci(0)], C_EQ)
                self._emit(O_UCHK, T_VOID, [z], S_DIV0)
                return self._emit(O_FDIV, T_F64, [self._i2f(left), self._i2f(right)])
            }
            return self._fdiv(self._as_f(left), self._as_f(right))
        }
        if lt == T_F64 or rt == T_F64 or want == T_F64 {
            let a = self._as_f(left)
            let b = self._as_f(right)
            if op == OpKind.Add { return self._emit(O_FADD, T_F64, [a, b]) }
            if op == OpKind.Sub { return self._emit(O_FSUB, T_F64, [a, b]) }
            if op == OpKind.Mul { return self._emit(O_FMUL, T_F64, [a, b]) }
            if op == OpKind.Pow { return self._fpow(a, right) }
            _unsupported(f"float operator {op}")
        }
        if lt != T_I64 or rt != T_I64 { _unsupported(f"operator {op} on non-numbers") }
        if op == OpKind.Add { return self._emit(O_ADDO, T_I64, [left, right]) }
        if op == OpKind.Sub { return self._emit(O_SUBO, T_I64, [left, right]) }
        if op == OpKind.Mul { return self._emit(O_MULO, T_I64, [left, right]) }
        if op == OpKind.AddWrap { return self._emit(O_IADD, T_I64, [left, right]) }
        if op == OpKind.SubWrap { return self._emit(O_ISUB, T_I64, [left, right]) }
        if op == OpKind.MulWrap { return self._emit(O_IMUL, T_I64, [left, right]) }
        if op == OpKind.FloorDiv { return self._emit(O_DIVO, T_I64, [left, right]) }
        if op == OpKind.Mod { return self._emit(O_MODO, T_I64, [left, right]) }
        if op == OpKind.Band { return self._emit(O_IAND, T_I64, [left, right]) }
        if op == OpKind.Bor { return self._emit(O_IOR, T_I64, [left, right]) }
        if op == OpKind.Bxor { return self._emit(O_IXOR, T_I64, [left, right]) }
        if op == OpKind.Shl or op == OpKind.Shr { return self._shift(op == OpKind.Shl, left, right) }
        if op == OpKind.Pow { return self._ipow(left, right) }
        _unsupported(f"int operator {op}")
        return -1
    }

    fn _nan_check(self, a: int, b: int, code: int) -> void {
        let u = self._emit(O_FCMP, T_BOOL, [a, b], C_UO)
        self._emit(O_UCHK, T_VOID, [u, self.ci(code)], S_NANCMP)
    }

    fn _as_f(self, v: int) -> int {
        let ty = self._vty(v)
        if ty == T_F64 { return v }
        if ty == T_I64 { return self._i2f(v) }
        _unsupported("a non-number in float arithmetic")
        return v
    }

    fn _fdiv(self, a: int, b: int) -> int {
        let z = self._emit(O_FCMP, T_BOOL, [b, self.cf(0.0)], C_EQ)
        self._emit(O_UCHK, T_VOID, [z], S_FDIV0)
        return self._emit(O_FDIV, T_F64, [a, b])
    }

    fn _fpow(self, a: int, e: int) -> int {
        let ev = self.f.vals[e]
        if ev.op == O_CI and ev.imm == 2 { return self._emit(O_FMUL, T_F64, [a, a]) }
        if ev.op == O_CF and ev.fimm == 2.0 { return self._emit(O_FMUL, T_F64, [a, a]) }
        _unsupported("float `**` other than squaring")
        return -1
    }

    fn _ipow(self, a: int, e: int) -> int {
        let ev = self.f.vals[e]
        if ev.op != O_CI or ev.imm < 0 or ev.imm > 8 { _unsupported("int `**` with a non-constant exponent") }
        if ev.imm == 0 { return self.ci(1) }
        var acc = a
        for _k in 1..ev.imm { acc = self._emit(O_MULO, T_I64, [acc, a], 5) }
        return acc
    }

    fn _shift(self, left_shift: bool, x: int, y: int) -> int {
        let yv = self.f.vals[y]
        if yv.op == O_CI {
            if yv.imm < 0 { _unsupported("a negative constant shift") }
            if yv.imm >= 64 {
                if left_shift { return self.ci(0) }
                return self._emit(O_ISHR, T_I64, [x, self.ci(63)])
            }
            return self._emit(if left_shift { O_ISHL } else { O_ISHR }, T_I64, [x, y])
        }
        let neg = self._emit(O_ICMP, T_BOOL, [y, self.ci(0)], C_LT)
        self._emit(O_UCHK, T_VOID, [neg], S_SHIFT)
        let big = self._emit(O_ICMP, T_BOOL, [y, self.ci(64)], C_GE)
        if left_shift {
            let s = self._emit(O_ISHL, T_I64, [x, y])
            return self._emit(O_SEL, T_I64, [big, self.ci(0), s])
        }
        let capped = self._emit(O_SEL, T_I64, [big, self.ci(63), y])
        return self._emit(O_ISHR, T_I64, [x, capped])
    }

    fn _call(self, node: Node, as_stmt: bool) -> int {
        let callee = node.require("callee")
        let args = node.records("args")
        var name = ""
        var math_name = ""
        if callee.kind == NodeKind.Ident {
            name = callee.text("name")
            if name in self.unit.math { math_name = self.unit.math[name] }
        } elif callee.kind == NodeKind.Member {
            let obj = callee.require("object")
            if obj.kind == NodeKind.Ident and obj.text("name") in self.unit.math_mods {
                math_name = callee.text("name")
            } else {
                _unsupported("a method call")
            }
        } else {
            _unsupported("an indirect call")
        }
        for a in args {
            if a.get("name", null) is not null or a.get("spread", false) { _unsupported("a keyword or spread argument") }
        }
        if math_name != "" { return self._math(math_name, args) }
        if name in self.names or name in self.lnames { _unsupported("a call through a local") }
        if name not in self.unit.fns { return self._builtin(name, args) }
        return self._user_call(name, args)
    }

    fn _arg(self, args: list[dict[str, any]], k: int) -> int {
        return self._expr(arg_value(args[k]) ?? (throw ValueError("tier: argument")))
    }

    fn _math(self, name: str, args: list[dict[str, any]]) -> int {
        if args.len() != 1 { _unsupported(f"math.{name} with {args.len()} arguments") }
        if name == "abs" {
            let x = self._arg(args, 0)
            if self._vty(x) != T_I64 { _unsupported("math.abs of a non-int") }
            return self._emit(O_ABSO, T_I64, [x])
        }
        let x = self._as_f(self._arg(args, 0))
        if name == "sqrt" {
            let neg = self._emit(O_FCMP, T_BOOL, [x, self.cf(0.0)], C_LT)
            self._emit(O_UCHK, T_VOID, [neg, x], S_SQRT)
            return self._emit(O_FSQRT, T_F64, [x])
        }
        if name == "fabs" { return self._emit(O_FABS, T_F64, [x]) }
        if name == "floor" { return self._emit(O_FFLOOR, T_F64, [x]) }
        if name == "ceil" { return self._emit(O_FCEIL, T_F64, [x]) }
        if name == "trunc" { return self._emit(O_FTRUNC, T_F64, [x]) }
        _unsupported(f"math.{name}")
        return -1
    }

    fn _builtin(self, name: str, args: list[dict[str, any]]) -> int {
        if name == "float" and args.len() == 1 { return self._as_f(self._arg(args, 0)) }
        if name == "int" and args.len() == 1 {
            let x = self._arg(args, 0)
            let ty = self._vty(x)
            if ty == T_I64 { return x }
            if ty == T_BOOL { return x }
            if ty != T_F64 { _unsupported("int() of a non-number") }
            return self._emit(O_F2I, T_I64, [x], S_F2I)
        }
        if name == "len" and args.len() == 1 {
            let a = arg_value(args[0]) ?? (throw ValueError("tier: len"))
            return self._view(a).len
        }
        if name == "abs" and args.len() == 1 {
            let x = self._arg(args, 0)
            if self._vty(x) == T_F64 { return self._emit(O_FABS, T_F64, [x]) }
            if self._vty(x) != T_I64 { _unsupported("abs of a non-number") }
            return self._emit(O_ABSO, T_I64, [x], 1)
        }
        if (name == "min" or name == "max") and args.len() == 2 {
            let a = self._arg(args, 0)
            let b = self._arg(args, 1)
            let ta = self._vty(a)
            if ta != self._vty(b) { _unsupported(f"{name} of mixed types") }
            if ta == T_F64 {
                self._nan_check(a, b, if name == "min" { 100 } else { 101 })
                return self._emit(if name == "min" { O_FMIN } else { O_FMAX }, T_F64, [a, b])
            }
            if ta == T_I64 { return self._emit(if name == "min" { O_IMIN } else { O_IMAX }, T_I64, [a, b]) }
            _unsupported(f"{name} of non-numbers")
        }
        _unsupported(f"call to `{name}`")
        return -1
    }

    fn _user_call(self, name: str, args: list[dict[str, any]]) -> int {
        let info = self.unit.fns[name]
        let decl = info.decl
        let params = decl.records("params")
        if params.len() != args.len() { _unsupported(f"`{name}` called with {args.len()} arguments") }
        var scalars: list[tuple[str, int]] = []
        var lists: list[tuple[str, _View]] = []
        for (k, record) in params.enumerate() {
            let pname: str = record["name"]
            let code = kind_code(self.ctx.resolved_type(param_type(record)))
            if code == "" { _unsupported(f"`{name}` has a parameter the tier does not compile") }
            if code == "f" or code == "i" or code == "b" {
                let view = self._view(arg_value(args[k]) ?? (throw ValueError("tier: argument")))
                if view.elem != _elem_of_code(code) { _unsupported("a list of the wrong element type") }
                lists.push((pname, view))
            } else {
                let v = self._coerce(self._arg(args, k), _ty_of_code(code))
                scalars.push((pname, v))
            }
        }
        if self.cur < 0 { return -1 }
        let inline = name not in self.inlining and info.nodes <= _inline_limit() and not info.recursive
        if inline { return self._inline(info, scalars, lists) }
        var flat: list[int] = []
        var k_s = 0
        var k_l = 0
        for record in params {
            let code = kind_code(self.ctx.resolved_type(param_type(record)))
            if code == "f" or code == "i" or code == "b" {
                let (_n, view) = lists[k_l]
                flat.push(view.ptr)
                flat.push(view.len)
                k_l += 1
            } else {
                let (_n, v) = scalars[k_s]
                flat.push(v)
                k_s += 1
            }
        }
        let rets = Builder(self.unit, name)._ret_tys(decl)
        if rets.len() > 1 { _unsupported("a direct call to a function with a tuple result") }
        let ty = if rets.len() == 0 { T_VOID } else { rets[0] }
        self.f.calls = true
        for (_n, view) in lists { self.f.written.add(view.param) }
        let r = self._emit(O_CALL, ty, flat, info.index)
        return if ty == T_VOID { -1 } else { r }
    }

    fn _inline(self, info: FnInfo, scalars: list[tuple[str, int]], lists: list[tuple[str, _View]]) -> int {
        let saved_env = self.env
        let saved_names = self.names
        let saved_lnames = self.lnames
        let saved_scopes = self.scopes
        let saved_loops = self.loops
        let saved_join = self.ret_join
        let saved_tys = self.ret_tys
        self.env = {}
        self.names = {}
        self.lnames = {}
        self.scopes = []
        self.loops = []
        self._push_scope()
        for (pname, v) in scalars { self._declare(pname, v) }
        for (pname, view) in lists { self._declare_list(pname, view) }
        self.ret_tys = self._ret_tys(info.decl)
        let join = _Join(self.f.new_block(), [])
        for k in 0..self.ret_tys.len() { join.keys.push(f"#ret{k}") }
        self.ret_join = join
        self.inlining.push(info.name)
        let body = info.decl.require("body")
        if info.decl.flag("isExprBody") or body.kind != NodeKind.Block {
            self._return_values(body)
        } else {
            self._block(body)
        }
        if self.cur >= 0 {
            if self.ret_tys.len() > 0 { _unsupported("a path that falls off the end without a return") }
            self._return([])
        }
        self.inlining.pop()
        self._pop_scope()
        self.env = {}
        self._seal(join)
        var result = -1
        if self.cur >= 0 and self.ret_tys.len() == 1 { result = self.env.get("#ret0", -1) }
        self.env = saved_env
        self.names = saved_names
        self.lnames = saved_lnames
        self.scopes = saved_scopes
        self.loops = saved_loops
        self.ret_join = saved_join
        self.ret_tys = saved_tys
        return result
    }
}

fn _cond(op: OpKind) -> int {
    if op == OpKind.Lt { return C_LT }
    if op == OpKind.Le { return C_LE }
    if op == OpKind.Gt { return C_GT }
    if op == OpKind.Ge { return C_GE }
    if op == OpKind.Eq { return C_EQ }
    return C_NE
}
