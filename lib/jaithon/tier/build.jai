#: Checked AST to typed SSA: constant folding, CSE, full unrolling of short constant loops,
#: inlining of typed callees, list load/store forwarding and scalar promotion of list elements.
from jaithon.ast import Node, NodeKind, OpKind
from jaithon.compile.check.ctx import Ctx, arg_value, param_type
from jaithon.compile.check.kinds import TyKind
from jaithon.compile.check.ty import Type
from jaithon.compile.jaic.bits import float_bits
from .ir import Func, T_VOID, T_I64, T_F64, T_BOOL, T_PTR
from .ir import O_ARG, O_PARAM, O_CONST_I, O_CONST_F, O_IADD, O_ISUB, O_IMUL, O_IAND
from .ir import O_IOR, O_IXOR, O_INEG, O_FADD, O_FSUB, O_FMUL, O_FDIV
from .ir import O_FNEG, O_I2F, O_ICMP, O_FCMP, O_LOAD, O_STORE
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET

#: Longest constant trip count the builder unrolls completely.
pub const UNROLL_LIMIT: int = 16

class _Loop {
    pub var header: int
    pub var induction: int
    pub var start: int
    pub var stop: int

    pub fn init(self, header: int, induction: int, start: int, stop: int) {
        self.header = header
        self.induction = induction
        self.start = start
        self.stop = stop
    }
}

#: Builds one function's SSA from its checked declaration.
pub class Builder {
    pub var f: Func
    pub var ctx: Ctx
    pub var fns: dict[str, Node]
    pub var consts: dict[str, Node]
    pub var cur: int
    pub var env: dict[str, int]
    pub var mutable: set[str]
    pub var lists: dict[str, int]
    pub var lens: dict[int, int]
    pub var lists_in_order: list[int]
    pub var cse: dict[str, int]
    pub var interned: dict[str, int]
    pub var mem: dict[int, dict[int, int]]
    #: Element pointers whose every index is constant, so elements live in SSA variables.
    pub var promote: set[int]
    #: Elements whose first access in program order is a read, so they load at entry.
    pub var preload: list[str]
    #: First access per element key `ptr:index`, `r` or `w`, gathered by the discovery build.
    pub var first: dict[str, str]
    #: Pointers indexed by a non-constant at least once.
    pub var dynamic: set[int]
    #: Pointers stored through at least once.
    pub var stored: set[int]
    pub var written: set[str]
    pub var loops: list[_Loop]
    pub var safe_adds: set[int]
    #: Loop-carried parameters that hold a promoted element, as `(pointer, index)`.
    pub var param_elem: dict[int, tuple[int, int]]
    pub var ret_val: int
    pub var depth: int
    pub var scopes: list[list[tuple[str, int]]]

    pub fn init(self, ctx: Ctx, fns: dict[str, Node], consts: dict[str, Node], name: str) {
        self.f = Func(name)
        self.ctx = ctx
        self.fns = fns
        self.consts = consts
        self.cur = 0
        self.env = {}
        self.mutable = set()
        self.lists = {}
        self.lens = {}
        self.lists_in_order = []
        self.cse = {}
        self.interned = {}
        self.mem = {}
        self.promote = set()
        self.preload = []
        self.first = {}
        self.dynamic = set()
        self.stored = set()
        self.written = set()
        self.loops = []
        self.safe_adds = set()
        self.param_elem = {}
        self.ret_val = -1
        self.depth = 0
        self.scopes = []
    }

    #: Lower the function declaration `decl` into `self.f`.
    pub fn build(self, decl: Node) -> Func {
        let entry = self.f.new_block()
        self.cur = entry
        var sig = ""
        var int_slot = 0
        var float_slot = 0
        for record in decl.records("params") {
            let name: str = record["name"]
            let ty = self._param_ty(record)
            if ty == T_PTR {
                let ptr = self._place(self.f.make(O_ARG, T_PTR, [], int_slot, 0.0, entry))
                let length = self._place(self.f.make(O_ARG, T_I64, [], int_slot + 1, 0.0, entry))
                int_slot += 2
                self.lists[name] = ptr
                self.lens[ptr] = length
                self.lists_in_order.push(ptr)
                self.mem[ptr] = {}
                sig += "L"
            } elif ty == T_I64 {
                self.env[name] = self._place(self.f.make(O_ARG, T_I64, [], int_slot, 0.0, entry))
                int_slot += 1
                sig += "I"
            } else {
                self.env[name] = self._place(
                    self.f.make(O_ARG, T_F64, [], 100 + float_slot, 0.0, entry)
                )
                float_slot += 1
                sig += "F"
            }
        }
        self.f.sig = sig
        self.f.ret_ty = self._ret_ty(decl)
        for key in self.preload {
            let parts = key.split(":")
            let ptr = int(parts[0])
            let index = int(parts[1])
            self.env[f"#{key}"] = self._load_raw(ptr, self.const_i(index))
        }
        self._block(decl.require("body"))
        if self.f.blocks[self.cur].kind == 0 { self._finish(-1) }
        return self.f
    }

    fn _param_ty(self, record: dict[str, any]) -> int {
        let t = self.ctx.resolved_type(param_type(record))
        return self._ty_of(t)
    }

    fn _ret_ty(self, decl: Node) -> int {
        let te = decl.type_field("returnType")
        if te is null { return T_VOID }
        let t = self.ctx.resolved_type(te)
        if t is null { return T_VOID }
        if t.kind == TyKind.Null { return T_VOID }
        if t.kind == TyKind.Class and t.name == "void" { return T_VOID }
        if t.kind == TyKind.Int or t.kind == TyKind.Float or t.kind == TyKind.Bool {
            return self._ty_of(t)
        }
        return T_VOID
    }

    fn _ty_of(self, t: Type?) -> int {
        if t is null { throw ValueError("tier: an untyped value") }
        if t.kind == TyKind.Int { return T_I64 }
        if t.kind == TyKind.Float { return T_F64 }
        if t.kind == TyKind.Bool { return T_BOOL }
        if t.kind == TyKind.List and t.args.len() == 1 and t.args[0].kind == TyKind.Float {
            return T_PTR
        }
        throw ValueError(f"tier: unsupported type kind {t.kind}")
    }

    fn _place(self, id: int) -> int {
        self.f.blocks[self.cur].insts.push(id)
        return id
    }

    #: An integer constant, shared per value.
    pub fn const_i(self, value: int) -> int {
        let key = f"ci{value}"
        if key in self.interned { return self.interned[key] }
        let id = self.f.make(O_CONST_I, T_I64, [], value, 0.0, 0)
        self.f.blocks[0].insts.insert(0, id)
        self.interned[key] = id
        return id
    }

    #: A float constant, shared per bit pattern.
    pub fn const_f(self, value: float) -> int {
        let key = f"cf{float_bits(value)}"
        if key in self.interned { return self.interned[key] }
        let id = self.f.make(O_CONST_F, T_F64, [], 0, value, 0)
        self.f.blocks[0].insts.insert(0, id)
        self.interned[key] = id
        return id
    }

    fn _ci(self, id: int) -> int { return self.f.vals[id].imm }

    fn _pure(self, op: int, ty: int, args: list[int], imm: int) -> int {
        let folded = self._fold(op, args, imm)
        if folded >= 0 { return folded }
        var key = f"{op}/{imm}"
        for a in args { key += f",{a}" }
        if key in self.cse { return self.cse[key] }
        let id = self._place(self.f.make(op, ty, args, imm, 0.0, self.cur))
        self.cse[key] = id
        return id
    }

    fn _fold(self, op: int, args: list[int], imm: int) -> int {
        let f = self.f
        if op == O_I2F and f.is_ci(args[0]) { return self.const_f(float(self._ci(args[0]))) }
        if op != O_IADD and op != O_ISUB and op != O_IMUL and op != O_IAND { return -1 }
        let a = args[0]
        let b = args[1]
        let big = 1 << 40
        if f.is_ci(a) and f.is_ci(b) {
            let x = self._ci(a)
            let y = self._ci(b)
            if x > big or x < -big or y > big or y < -big { return -1 }
            if op == O_IADD { return self.const_i(x + y) }
            if op == O_ISUB { return self.const_i(x - y) }
            if op == O_IMUL { return self.const_i(x * y) }
            return self.const_i(x & y)
        }
        if op == O_IADD and f.is_ci(a) { return self._pure(O_IADD, T_I64, [b, a], 0) }
        if op == O_IMUL and f.is_ci(a) { return self._pure(O_IMUL, T_I64, [b, a], 0) }
        if not f.is_ci(b) { return -1 }
        let c = self._ci(b)
        if (op == O_IADD or op == O_ISUB) and c == 0 { return a }
        if op == O_IMUL and c == 1 { return a }
        if op == O_IMUL and c == 0 { return self.const_i(0) }
        if op == O_ISUB and c > 0 and c < big {
            return self._pure(O_IADD, T_I64, [a, self.const_i(-c)], 0)
        }
        let inner = f.vals[a]
        if op == O_IADD and inner.op == O_IADD and f.is_ci(inner.args[1]) {
            let c0 = self._ci(inner.args[1])
            if c0 >= 0 and c >= 0 and c0 < big and c < big {
                return self._pure(O_IADD, T_I64, [inner.args[0], self.const_i(c0 + c)], 0)
            }
        }
        return -1
    }

    fn _type(self, node: Node) -> int {
        return self._ty_of(self.ctx.type_of(node))
    }

    fn _push_scope(self) -> void { self.scopes.push([]) }

    fn _pop_scope(self) -> void {
        let declared = self.scopes.pop()
        var k = declared.len() - 1
        while k >= 0 {
            let (name, old) = declared[k]
            if old < 0 {
                if name in self.env { self.env.remove(name) }
            } else {
                self.env[name] = old
            }
            k -= 1
        }
    }

    fn _declare(self, name: str, value: int) -> void {
        let old = self.env.get(name, -1)
        if self.scopes.len() > 0 { self.scopes[self.scopes.len() - 1].push((name, old)) }
        self.env[name] = value
    }

    fn _block(self, node: Node) -> void {
        self._push_scope()
        for stmt in node.child_list("stmts") { self._stmt(stmt) }
        self._pop_scope()
    }

    fn _stmt(self, node: Node) -> void {
        let kind = node.kind
        if kind == NodeKind.VarDecl {
            let pat = node.require("pattern")
            if pat.kind != NodeKind.PatBind { throw ValueError("tier: destructuring") }
            let name = pat.text("name")
            let init = node.require("init")
            let declared = self.ctx.type_of(pat)
            var value = self._expr(init)
            if declared is not null and
                declared.kind == TyKind.Float and
                self.f.vals[value].ty == T_I64 {
                value = self._pure(O_I2F, T_F64, [value], 0)
            }
            self._declare(name, value)
            self.mutable.add(name)
        } elif kind == NodeKind.Assign {
            self._assign(node)
        } elif kind == NodeKind.ExprStmt {
            self._expr_or_void(node.require("expr"))
        } elif kind == NodeKind.For {
            self._for(node)
        } elif kind == NodeKind.Block {
            self._block(node)
        } elif kind == NodeKind.Return {
            let value = node.child("value")
            let r = if value is null { -1 } else { self._expr(value) }
            if self.depth > 0 {
                self.ret_val = r
            } else {
                self._finish(r)
            }
        } else {
            throw ValueError(f"tier: statement {kind}")
        }
    }

    fn _assign(self, node: Node) -> void {
        let target = node.require("target")
        let compound = node.flag("isCompound")
        if target.kind == NodeKind.Ident {
            let name = target.text("name")
            if name not in self.env { throw ValueError(f"tier: assignment to unknown `{name}`") }
            var value = self._expr(node.require("value"))
            let ty = self.f.vals[self.env[name]].ty
            if ty == T_F64 and self.f.vals[value].ty == T_I64 {
                value = self._pure(O_I2F, T_F64, [value], 0)
            }
            if compound { value = self._binop(node.op(), ty, self.env[name], value) }
            self.env[name] = value
            return
        }
        if target.kind != NodeKind.Index { throw ValueError("tier: assignment target") }
        let ptr = self._list(target.require("object"))
        let index = self._expr(target.require("index"))
        var value = self._expr(node.require("value"))
        if self.f.vals[value].ty == T_I64 { value = self._pure(O_I2F, T_F64, [value], 0) }
        if compound { value = self._binop(node.op(), T_F64, self._load(ptr, index), value) }
        self._store(ptr, index, value)
    }

    fn _list(self, node: Node) -> int {
        if node.kind != NodeKind.Ident { throw ValueError("tier: list expression") }
        let name = node.text("name")
        if name not in self.lists {
            throw ValueError(f"tier: `{name}` is not a list[float] parameter")
        }
        return self.lists[name]
    }

    fn _elem_key(self, ptr: int, index: int) -> str {
        return f"{ptr}:{self._ci(index)}"
    }

    fn _note(self, ptr: int, index: int, kind: str) -> void {
        if not self.f.is_ci(index) {
            self.dynamic.add(ptr)
            return
        }
        let key = self._elem_key(ptr, index)
        if key not in self.first { self.first[key] = kind }
    }

    fn _load(self, ptr: int, index: int) -> int {
        self._note(ptr, index, "r")
        if ptr in self.promote {
            let name = f"#{self._elem_key(ptr, index)}"
            if name in self.env { return self.env[name] }
            let loaded = self._load_raw(ptr, index)
            self.env[name] = loaded
            return loaded
        }
        let table = self.mem[ptr]
        if index in table { return table[index] }
        let loaded = self._load_raw(ptr, index)
        table[index] = loaded
        return loaded
    }

    fn _load_raw(self, ptr: int, index: int) -> int {
        return self._place(self.f.make(O_LOAD, T_F64, [ptr, index], 0, 0.0, self.cur))
    }

    fn _store(self, ptr: int, index: int, value: int) -> void {
        self._note(ptr, index, "w")
        self.stored.add(ptr)
        if ptr in self.promote {
            let name = f"#{self._elem_key(ptr, index)}"
            self.env[name] = value
            self.written.add(name)
            return
        }
        let table = self.mem[ptr]
        var kept: dict[int, int] = {}
        for (other, v) in table.items() {
            if self._distinct(other, index) { kept[other] = v }
        }
        kept[index] = value
        self.mem[ptr] = kept
        self._place(self.f.make(O_STORE, T_VOID, [ptr, index, value], 0, 0.0, self.cur))
    }

    fn _distinct(self, a: int, b: int) -> bool {
        let (base_a, off_a) = self._split(a)
        let (base_b, off_b) = self._split(b)
        return base_a == base_b and off_a != off_b
    }

    fn _split(self, id: int) -> tuple[int, int] {
        let v = self.f.vals[id]
        if v.op == O_CONST_I { return (-1, v.imm) }
        if v.op == O_IADD and self.f.is_ci(v.args[1]) { return (v.args[0], self._ci(v.args[1])) }
        return (id, 0)
    }

    fn _expr_or_void(self, node: Node) -> void {
        if node.kind == NodeKind.Call {
            self._call(node)
            return
        }
        self._expr(node)
    }

    fn _expr(self, node: Node) -> int {
        let kind = node.kind
        if kind == NodeKind.IntLit { return self.const_i(node.number("intLit")) }
        if kind == NodeKind.FloatLit {
            let value: float = node.get("floatLit")
            return self.const_f(value)
        }
        if kind == NodeKind.Ident { return self._ident(node.text("name")) }
        if kind == NodeKind.Cast {
            let inner = self._expr(node.require("operand"))
            if self._type(node) == T_F64 and self.f.vals[inner].ty == T_I64 {
                return self._pure(O_I2F, T_F64, [inner], 0)
            }
            return inner
        }
        if kind == NodeKind.Unary {
            let operand = self._expr(node.require("operand"))
            let op = node.op()
            if op == OpKind.Pos { return operand }
            if op != OpKind.Neg { throw ValueError(f"tier: unary {op}") }
            if self.f.vals[operand].ty == T_F64 { return self._pure(O_FNEG, T_F64, [operand], 0) }
            if self.f.is_ci(operand) { return self.const_i(-self._ci(operand)) }
            return self._pure(O_INEG, T_I64, [operand], 0)
        }
        if kind == NodeKind.Binary {
            let left = self._expr(node.require("left"))
            let right = self._expr(node.require("right"))
            let checked = self.ctx.type_of(node)
            var ty = T_I64
            if checked is not null and
                (checked.kind == TyKind.Int or checked.kind == TyKind.Float or checked.kind == TyKind.Bool) {
                ty = self._ty_of(checked)
            } elif self.f.vals[left].ty == T_F64 or self.f.vals[right].ty == T_F64 {
                ty = T_F64
            }
            return self._binop(node.op(), ty, left, right)
        }
        if kind == NodeKind.Index {
            let ptr = self._list(node.require("object"))
            let index = self._expr(node.require("index"))
            return self._load(ptr, index)
        }
        if kind == NodeKind.Call {
            let r = self._call(node)
            if r < 0 { throw ValueError("tier: a void call used as a value") }
            return r
        }
        throw ValueError(f"tier: expression {kind}")
    }

    fn _ident(self, name: str) -> int {
        if name in self.env { return self.env[name] }
        if name in self.consts {
            let init = self.consts[name]
            if init.kind == NodeKind.IntLit { return self.const_i(init.number("intLit")) }
            if init.kind == NodeKind.FloatLit {
                let value: float = init.get("floatLit")
                return self.const_f(value)
            }
        }
        throw ValueError(f"tier: unknown name `{name}`")
    }

    fn _binop(self, op: OpKind, ty: int, left: int, right: int) -> int {
        let lt = self.f.vals[left].ty
        let rt = self.f.vals[right].ty
        let is_cmp = op == OpKind.Lt or
            op == OpKind.Le or
            op == OpKind.Gt or
            op == OpKind.Ge or
            op == OpKind.Eq or
            op == OpKind.Ne
        if ty == T_F64 or op == OpKind.Div or is_cmp and (lt == T_F64 or rt == T_F64) {
            var a = left
            var b = right
            if lt == T_I64 { a = self._pure(O_I2F, T_F64, [a], 0) }
            if rt == T_I64 { b = self._pure(O_I2F, T_F64, [b], 0) }
            if is_cmp { return self._pure(O_FCMP, T_BOOL, [a, b], _cond(op)) }
            if op == OpKind.Add { return self._pure(O_FADD, T_F64, [a, b], 0) }
            if op == OpKind.Sub { return self._pure(O_FSUB, T_F64, [a, b], 0) }
            if op == OpKind.Mul { return self._pure(O_FMUL, T_F64, [a, b], 0) }
            if op == OpKind.Div { return self._pure(O_FDIV, T_F64, [a, b], 0) }
            throw ValueError(f"tier: float operator {op}")
        }
        if is_cmp { return self._pure(O_ICMP, T_BOOL, [left, right], _cond(op)) }
        if op == OpKind.Add { return self._pure(O_IADD, T_I64, [left, right], 0) }
        if op == OpKind.Sub { return self._pure(O_ISUB, T_I64, [left, right], 0) }
        if op == OpKind.Mul { return self._pure(O_IMUL, T_I64, [left, right], 0) }
        if op == OpKind.Band { return self._pure(O_IAND, T_I64, [left, right], 0) }
        if op == OpKind.Bor { return self._pure(O_IOR, T_I64, [left, right], 0) }
        if op == OpKind.Bxor { return self._pure(O_IXOR, T_I64, [left, right], 0) }
        throw ValueError(f"tier: int operator {op}")
    }

    fn _call(self, node: Node) -> int {
        let callee = node.require("callee")
        if callee.kind != NodeKind.Ident { throw ValueError("tier: indirect call") }
        let name = callee.text("name")
        let args = node.records("args")
        if name == "float" and args.len() == 1 {
            let inner = self._expr(arg_value(args[0]) ?? (throw ValueError("tier: float()")))
            if self.f.vals[inner].ty == T_F64 { return inner }
            return self._pure(O_I2F, T_F64, [inner], 0)
        }
        if name not in self.fns { throw ValueError(f"tier: call to `{name}`") }
        let decl = self.fns[name]
        let params = decl.records("params")
        if params.len() != args.len() { throw ValueError(f"tier: `{name}` arity") }
        var bound_scalars: list[tuple[str, int]] = []
        var bound_lists: list[tuple[str, int]] = []
        for (k, record) in params.enumerate() {
            let pname: str = record["name"]
            let arg = arg_value(args[k]) ?? (throw ValueError("tier: argument"))
            if self._param_ty(record) == T_PTR {
                bound_lists.push((pname, self._list(arg)))
            } else {
                var value = self._expr(arg)
                if self._param_ty(record) == T_F64 and self.f.vals[value].ty == T_I64 {
                    value = self._pure(O_I2F, T_F64, [value], 0)
                }
                bound_scalars.push((pname, value))
            }
        }
        let saved_env = self.env
        let saved_lists = self.lists
        let saved_scopes = self.scopes
        var inner_env: dict[str, int] = {}
        for (key, v) in saved_env.items() {
            if key.starts_with("#") { inner_env[key] = v }
        }
        var inner_lists: dict[str, int] = {}
        for (pname, ptr) in bound_lists { inner_lists[pname] = ptr }
        for (pname, v) in bound_scalars { inner_env[pname] = v }
        self.env = inner_env
        self.lists = inner_lists
        self.scopes = []
        self.depth += 1
        self.ret_val = -1
        self._block(decl.require("body"))
        self.depth -= 1
        let result = self.ret_val
        let after = self.env
        self.env = saved_env
        self.lists = saved_lists
        self.scopes = saved_scopes
        for (key, v) in after.items() {
            if key.starts_with("#") { self.env[key] = v }
        }
        return result
    }

    fn _for(self, node: Node) -> void {
        let pat = node.require("pattern")
        if pat.kind != NodeKind.PatBind { throw ValueError("tier: for pattern") }
        let name = pat.text("name")
        let iterable = node.require("iterable")
        if iterable.kind != NodeKind.Range { throw ValueError("tier: for over a non-range") }
        let start = self._expr(iterable.require("start"))
        var stop = self._expr(iterable.require("stop"))
        let inclusive = iterable.flag("inclusive")
        let f = self.f
        if f.is_ci(start) and f.is_ci(stop) {
            let lo = self._ci(start)
            let hi = self._ci(stop) + (if inclusive { 1 } else { 0 })
            if hi - lo <= UNROLL_LIMIT {
                var v = lo
                while v < hi {
                    self._push_scope()
                    self._declare(name, self.const_i(v))
                    self._block(node.require("body"))
                    self._pop_scope()
                    v += 1
                }
                return
            }
        }
        if inclusive { throw ValueError("tier: inclusive range with a dynamic bound") }
        self._loop(name, start, stop, node.require("body"))
    }

    fn _loop(self, name: str, start: int, stop: int, body: Node) -> void {
        let f = self.f
        var carried: list[str] = []
        for key in self.env.keys() {
            if key in self.mutable or key.starts_with("#") { carried.push(key) }
        }
        let header = f.new_block()
        let body_id = f.new_block()
        let exit = f.new_block()
        let induction = f.make(O_PARAM, T_I64, [], header, 0.0, header)
        f.blocks[header].params.push(induction)
        var entry_args: list[int] = [start]
        var params: list[int] = []
        for key in carried {
            let v = self.env[key]
            let p = f.make(O_PARAM, f.vals[v].ty, [], header, 0.0, header)
            f.blocks[header].params.push(p)
            params.push(p)
            if key.starts_with("#") {
                let parts = key[1:].split(":")
                self.param_elem[p] = (int(parts[0]), int(parts[1]))
            }
            entry_args.push(v)
            self.env[key] = p
        }
        self._jump(header, entry_args)
        self.loops.push(_Loop(header, induction, start, stop))
        self.cur = header
        let saved_cse = self.cse.copy()
        for ptr in self.mem.keys() { self.mem[ptr] = {} }
        let cond = self._pure(O_ICMP, T_BOOL, [induction, stop], C_LT)
        let hb = f.blocks[header]
        hb.kind = K_BR
        hb.cond = cond
        hb.succ = [body_id, exit]
        hb.succ_args = [[], []]
        self.cur = body_id
        let defined_before = set(self.env.keys())
        self._push_scope()
        self._declare(name, induction)
        self._block(body)
        self._pop_scope()
        for key in self.env.keys() {
            if key.starts_with("#") and key not in defined_before {
                let parts = key[1:].split(":")
                let ptr = int(parts[0])
                self._place(
                    f.make(
                        O_STORE,
                        T_VOID,
                        [ptr, self.const_i(int(parts[1])), self.env[key]],
                        0,
                        0.0,
                        self.cur
                    )
                )
            }
        }
        let next = self._place(
            f.make(O_IADD, T_I64, [induction, self.const_i(1)], 0, 0.0, self.cur)
        )
        self.safe_adds.add(next)
        var back: list[int] = [next]
        for key in carried { back.push(self.env[key]) }
        self._jump(header, back)
        var stale: list[str] = []
        for key in self.env.keys() {
            if key.starts_with("#") and key not in defined_before { stale.push(key) }
        }
        for key in stale { self.env.remove(key) }
        for (k, key) in carried.enumerate() { self.env[key] = params[k] }
        self.cse = saved_cse
        for ptr in self.mem.keys() { self.mem[ptr] = {} }
        self.cur = exit
    }

    fn _jump(self, target: int, args: list[int]) -> void {
        let b = self.f.blocks[self.cur]
        b.kind = K_JMP
        b.succ = [target]
        b.succ_args = [args]
    }

    fn _finish(self, value: int) -> void {
        for name in self.written {
            if name in self.env {
                let parts = name[1:].split(":")
                let ptr = int(parts[0])
                self._place(
                    self.f.make(
                        O_STORE,
                        T_VOID,
                        [ptr, self.const_i(int(parts[1])), self.env[name]],
                        0,
                        0.0,
                        self.cur
                    )
                )
            }
        }
        let b = self.f.blocks[self.cur]
        b.kind = K_RET
        b.ret = value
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
