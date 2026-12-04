#: Checked AST to typed SSA: structured control flow to a CFG with block parameters,
#: checked arithmetic and list accesses as trapping ops, and inlining of small typed callees.
from jaithon.ast import Node, NodeKind, OpKind, CompKind
from jaithon.ast.types import TypeExpr, TypeKind
from jaithon.compile.check.ctx import Ctx, arg_value, param_type
from jaithon.compile.check.kinds import TyKind
from jaithon.compile.check.ty import Type
from jaithon.compile.jaic.bits import float_bits
from .ir import Func, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, E_I64, E_F64, E_U8, E_B8
from .ir import E_F32, E_I32, E_U32, O_FRND, O_EXT, O_F2IS, O_COPY, O_ISHRU, O_IDIVF, O_ATOM
from .ir import O_ARG, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR, O_IXOR
from .ir import O_ISHL, O_ISHR, O_INEG, O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FNEG, O_FABS
from .ir import O_FSQRT, O_FFLOOR, O_FCEIL, O_FTRUNC, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL
from .ir import O_LOAD, O_STORE, O_CALL, O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO
from .ir import O_INDEX, O_F2I, O_ABSO, O_UCHK, O_IMIN, O_IMAX, O_FMIN, O_FMAX
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET
from .ir import S_FDIV0, S_SQRT, S_DIV0, S_SHIFT, S_F2I, S_NANCMP, C_UO, O_GEMM
from .sme import G_ACC, G_SET, G_NEON, G_NEON_PACK
from .gemm import Gemm, Term, match_gemm, match_zero
from .ir import C_ULT, C_ULE, C_UGT
from .ir import O_CCALL, S_MATH, O_POPCNT, O_CLZ, O_CTZ, O_ROR, O_SALLOC
from .libm import unary_helper, binary_helper, D_FINITE, D_POSITIVE, D_UNIT, M_SQRT
from .ir import O_OLOAD, O_OSTORE, S_DEOPT

#: Callees at most this many AST nodes are inlined at every call site.
pub const INLINE_NODES: int = 400
#: Stack bytes one compiled function may give its local lists, and the most items in one.
#: Bigger lists stay interpreted: inlining the loops over them makes functions the register
#: allocator spills badly (it does not split live ranges yet).
pub const LOCAL_LIST_BYTES: int = 16384
pub const LOCAL_LIST_ITEMS: int = 64

#: One function the unit compiles, with what the builder needs to call it.
pub class FnInfo {
    pub var name: str
    pub var decl: Node
    pub var index: int
    pub var nodes: int
    pub var recursive: bool
    #: The unit that declares the function; other units only inline it.
    pub var owner: any
    #: Whether the function builds on its own, for direct calls: -1 not yet known.
    pub var builds: int

    pub fn init(self, name: str, decl: Node, index: int) {
        self.name = name
        self.decl = decl
        self.index = index
        self.builds = -1
        self.nodes = 0
        self.recursive = false
        self.owner = null
    }
}

#: A class whose fields are all tier value types, kept as one SSA value per scalar field.
pub class ClassInfo {
    pub var name: str
    pub var decl: Node
    pub var owner: any
    pub var fields: list[tuple[str, TypeExpr?]]
    pub var methods: dict[str, Node]

    pub fn init(self, name: str, decl: Node, owner: any) {
        self.name = name
        self.decl = decl
        self.owner = owner
        self.fields = []
        self.methods = {}
        for record in decl.records("fields") {
            if record.get("isStatic", false) { continue }
            let fname: str = record["name"]
            let te: TypeExpr? = record.get("type", null)
            self.fields.push((fname, te))
        }
        for m in decl.child_list("methods") { self.methods[m.text("name")] = m }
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
    #: Value classes visible by local name, declared here or imported from `std.linalg`.
    pub var classes: dict[str, ClassInfo]
    #: Local names of functions imported from another unit, to that unit and the name there.
    pub var imported: dict[str, tuple[any, str]]
    #: Local names of the `std.gpu` kernel intrinsics, to their own names.
    pub var gpu: dict[str, str]
    #: The module name for library units (`std.linalg`), empty for user code.
    pub var lib: str
    #: The source text, for edits that need the characters around a node.
    pub var text: str
    #: Local names bound to other compiled user modules (`import a.b as m`), to their units.
    pub var user_mods: dict[str, any]
    #: Source paths of the user modules this unit's compiled code may reach, transitively.
    pub var deps: list[str]
    #: The source path, part of the key compiled code knows a class by.
    pub var path: str
    #: Class names declared more than once; compiled code does not reach their instances.
    pub var twice: set[str]
    #: Constants imported from other user modules: local name to the declaring unit.
    pub var const_home: dict[str, any]
    #: Local names bound to other user modules (`import a.b as m`), to the module source; their
    #: units are loaded when code first reads one of their constants.
    pub var const_mods: dict[str, str]
    #: The declared types of module constants that have one.
    pub var const_types: dict[str, TypeExpr]

    pub fn init(self, ctx: Ctx) {
        self.lib = ""
        self.path = ""
        self.twice = set()
        self.const_home = {}
        self.const_mods = {}
        self.const_types = {}
        self.text = ""
        self.user_mods = {}
        self.deps = []
        self.ctx = ctx
        self.fns = {}
        self.order = []
        self.consts = {}
        self.math = {}
        self.math_mods = set()
        self.classes = {}
        self.imported = {}
        self.gpu = {}
    }

    #: Register `decl` as a compilable function and return its index.
    pub fn add(self, name: str, decl: Node) -> int {
        if name in self.fns { return self.fns[name].index }
        let info = FnInfo(name, decl, self.order.len())
        info.owner = self
        info.nodes = _count_nodes(decl)
        self.fns[name] = info
        self.order.push(name)
        return info.index
    }
}

#: The argument of a `__prim__.f32_round(float(x))` rounding the semantic rewrite added, or null.
pub fn rounded_arg(at: Node) -> Node? {
    let node = if at.kind == NodeKind.Cast { at.require("operand") } else { at }
    if node.kind != NodeKind.Call { return null }
    let callee = node.require("callee")
    if callee.kind != NodeKind.Member or callee.text("name") != "f32_round" { return null }
    let obj = callee.require("object")
    if obj.kind != NodeKind.Ident or obj.text("name") != "__prim__" { return null }
    let args = node.records("args")
    if args.len() != 1 { return null }
    let a = arg_value(args[0]) ?? (throw ValueError("tier: argument"))
    if a.kind != NodeKind.Call { return null }
    let fc = a.require("callee")
    if fc.kind != NodeKind.Ident or fc.text("name") != "float" { return null }
    let fargs = a.records("args")
    if fargs.len() != 1 { return null }
    return arg_value(fargs[0])
}

#: The size of `node` for inlining, counting the semantic rewrite's wrappers as the code they wrap.
fn _count_nodes(node: Node) -> int {
    let inner = rounded_arg(node)
    if inner is not null { return _count_nodes(inner ?? (throw ValueError("tier: inner"))) }
    if node.kind == NodeKind.Call {
        let callee = node.require("callee")
        if callee.kind == NodeKind.Ident and callee.text("name") in IEEE_OPS {
            var n = 1
            for a in node.records("args") {
                n += _count_nodes(arg_value(a) ?? (throw ValueError("tier: argument")))
            }
            return n
        }
    }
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
    #: The element's tier type; scalar views of `elem` leave it empty.
    pub var et: str
    #: Storage slots per element and the element count `len` covers.
    pub var stride: int
    pub var count: int

    pub fn init(
        self,
        ptr: int,
        len: int,
        elem: int,
        param: int,
        et: str = "",
        stride: int = 1,
        count: int = -1
    ) {
        self.ptr = ptr
        self.len = len
        self.elem = elem
        self.param = param
        self.et = et
        self.stride = stride
        self.count = if count < 0 { len } else { count }
    }
}

class _DictRef {
    pub var ptr: int
    pub var st: str

    pub fn init(self, ptr: int, st: str) {
        self.ptr = ptr
        self.st = st
    }
}

class _Agg {
    pub var cls: str
    pub var comps: list[int]

    pub fn init(self, cls: str, comps: list[int]) {
        self.cls = cls
        self.comps = comps
    }
}

let _FLOATS: list[str] = ["f32", "f64", "flit"]
let _WIDTH: dict[str, int] = {
    "i8": 8,
    "i16": 16,
    "i32": 32,
    "u8": 8,
    "u16": 16,
    "u32": 32,
    "u64": 64,
    "i64": 64,
}
let _SCALAR_NAMES: dict[str, str] = {
    "float32": "f32",
    "f32": "f32",
    "i8": "i8",
    "i16": "i16",
    "i32": "i32",
    "u8": "u8",
    "u16": "u16",
    "u32": "u32",
    "u64": "u64",
    "bool": "bool",
}

fn _is_float(st: str) -> bool { return st in _FLOATS }

fn _is_sized(st: str) -> bool { return st in _WIDTH and st != "i64" }

fn _is_agg(st: str) -> bool { return st.starts_with("@") }

#: Where an aggregate's scalar fields live: their types, their offsets in 4-byte slots when
#: stored in an array (vec3, vec4 and quat align to 16 bytes like MSL), and its fields.
pub class Layout {
    pub var comps: list[str]
    pub var offs: list[int]
    pub var fields: list[tuple[str, int, str]]
    pub var size: int
    pub var align: int

    pub fn init(self) {
        self.comps = []
        self.offs = []
        self.fields = []
        self.size = 0
        self.align = 1
    }
}

var _CLASS_KEYS: dict[str, ClassInfo] = {}
var _LAYOUTS: dict[str, Layout] = {}

#: The process-wide key of class `ci`: its name, suffixed when another class took it first.
pub fn class_key(ci: ClassInfo) -> str {
    var key = ci.name
    var n = 0
    while key in _CLASS_KEYS {
        if _CLASS_KEYS[key] is ci { return key }
        let other = _CLASS_KEYS[key]
        if other.decl is ci.decl { return key }
        n += 1
        key = f"{ci.name}_{n}"
    }
    _CLASS_KEYS[key] = ci
    return key
}

#: How compiled code sees a class whose instances it reaches by reference: every VM field slot
#: in order (inherited ones first), the kind the VM enforces there, and the key the install
#: step tags the class object with once it has checked that layout (`jaiTierTagClass`).
pub class RefInfo {
    pub var ci: ClassInfo
    pub var key: int
    pub var spec: str
    pub var names: list[str]
    #: Per slot: `I` int, `F` float, `B` bool, `O` instance or null, `-` not reachable.
    pub var kinds: list[str]
    pub var lets: list[bool]
    pub var types: list[TypeExpr?]
    pub var homes: list[any]
    pub var sup: RefInfo?
    pub var has_eq: bool

    pub fn init(self, ci: ClassInfo) {
        self.ci = ci
        self.key = 0
        self.spec = ""
        self.names = []
        self.kinds = []
        self.lets = []
        self.types = []
        self.homes = []
        self.sup = null
        self.has_eq = false
    }

    #: The slot of field `name`, or -1.
    pub fn slot(self, name: str) -> int {
        var k = self.names.len() - 1
        while k >= 0 {
            if self.names[k] == name { return k }
            k -= 1
        }
        return -1
    }

    #: True when this class is `other` or inherits from it.
    pub fn within(self, other: RefInfo) -> bool {
        var at: RefInfo? = self
        while at is not null {
            let r = at ?? (throw ValueError("tier: class"))
            if r.key == other.key { return true }
            at = r.sup
        }
        return false
    }

    #: The declaration of method `name` this class runs and the class declaring it.
    pub fn method(self, name: str) -> tuple[Node, ClassInfo]? {
        var at: RefInfo? = self
        while at is not null {
            let r = at ?? (throw ValueError("tier: class"))
            if name in r.ci.methods { return (r.ci.methods[name], r.ci) }
            at = r.sup
        }
        return null
    }
}

var _REFS: dict[str, RefInfo] = {}
var _REF_KEYS: dict[int, str] = {}
#: Classes compiled code reached by reference in the current `prepare`, by key; tagged at install.
pub var REF_CLASSES: dict[int, RefInfo] = {}

fn _fnv32(text: str) -> int {
    var h = 2166136261
    for ch in text { h = (h ^ ord(ch)) * 16777619 & 0xFFFFFFFF }
    return if h == 0 { 1 } else { h }
}

fn _field_kind(te: TypeExpr?, u: Unit) -> str {
    if te is null { return "-" }
    var t = te ?? (throw ValueError("tier: type"))
    if t.kind == TypeKind.Optional {
        let inner = t.inner ?? (throw ValueError("tier: type"))
        if inner.kind != TypeKind.Name { return "-" }
        let n = inner.name ?? ""
        return if n in u.classes and ref_info(u.classes[n]) is not null { "O" } else { "-" }
    }
    if t.kind != TypeKind.Name { return "-" }
    let n = t.name ?? ""
    if n == "int" { return "I" }
    if n == "float" { return "F" }
    if n == "bool" { return "B" }
    if n in u.classes and ref_info(u.classes[n]) is not null { return "O" }
    return "-"
}

#: The reference view of user class `ci`, or null when compiled code cannot reach its instances
#: (library value classes, accessors, a superclass the tier cannot see).
pub fn ref_info(ci: ClassInfo) -> RefInfo? {
    let ck = class_key(ci)
    if ck in _REFS { return _REFS[ck] }
    let owner: Unit = ci.owner
    if owner.lib != "" or ci.name in owner.twice { return null }
    if ci.decl.child_list("getters").len() > 0 or ci.decl.child_list("setters").len() > 0 {
        return null
    }
    if ci.decl.flag("isAbstract") { return null }
    let ri = RefInfo(ci)
    _REFS[ck] = ri
    let ste = ci.decl.type_field("superclass")
    var sup_key = 0
    if ste is not null {
        let st = ste ?? (throw ValueError("tier: type"))
        let sn = st.name ?? ""
        var sup: RefInfo? = null
        if st.kind == TypeKind.Name and sn in owner.classes { sup = ref_info(owner.classes[sn]) }
        if sup is null {
            _REFS.remove(ck)
            return null
        }
        let sr = sup ?? (throw ValueError("tier: class"))
        ri.sup = sr
        sup_key = sr.key
        for k in 0..sr.names.len() {
            ri.names.push(sr.names[k])
            ri.kinds.push(sr.kinds[k])
            ri.lets.push(sr.lets[k])
            ri.types.push(sr.types[k])
            ri.homes.push(sr.homes[k])
        }
        ri.has_eq = sr.has_eq
    }
    for record in ci.decl.records("fields") {
        let fname: str = record["name"]
        let te: TypeExpr? = record.get("type", null)
        let kind = if record.get("isStatic", false) { "-" } else { _field_kind(te, owner) }
        ri.names.push(fname)
        ri.kinds.push(kind)
        ri.lets.push(record.get("isLet", false))
        ri.types.push(te)
        ri.homes.push(owner)
    }
    if "__eq__" in ci.methods { ri.has_eq = true }
    var parts: list[str] = []
    for k in 0..ri.names.len() {
        parts.push(f"{ri.names[k]}:{ri.kinds[k]}" + (if ri.lets[k] and ri.kinds[k] != "-" {
            "!"
        } else {
            ""
        }))
    }
    ri.spec = ",".join(parts)
    let ident = f"{owner.path}|{ci.name}|{ri.spec}|{sup_key}"
    var key = _fnv32(ident)
    while key in _REF_KEYS and _REF_KEYS[key] != ident {
        key = if key == 0xFFFFFFFF { 1 } else { key + 1 }
    }
    ri.key = key
    _REF_KEYS[key] = ident
    return ri
}

#: The classes whose instances a reference to `ri` may hold: it and its subclasses in `u` and in
#: its own unit.
pub fn ref_family(ri: RefInfo, u: Unit) -> list[RefInfo] {
    var out: list[RefInfo] = [ri]
    var seen: set[int] = set()
    seen.add(ri.key)
    let owner: Unit = ri.ci.owner
    for pool in [u.classes, owner.classes] {
        for (_n, c) in pool.items() {
            let r = ref_info(c)
            if r is null { continue }
            let rr = r ?? (throw ValueError("tier: class"))
            if rr.key in seen or not rr.within(ri) { continue }
            seen.add(rr.key)
            out.push(rr)
        }
    }
    return out
}

fn _wrap_const(x: int, st: str) -> int {
    let w = _WIDTH[st]
    if w == 64 { return x }
    let m = (1 << w) - 1
    let low = x & m
    if st.starts_with("u") { return low }
    if low >= 1 << w - 1 { return low - (1 << w) }
    return low
}

var _LIBS: dict[str, Unit] = {}
#: Set by the tier's front end: `(unit, module source, name)` to the unit of a user module that
#: declares constant `name`, or null.
pub var CONST_LOADER: list[any] = []
#: Set by the tier's front end: loads a library unit by module name.
pub var LIB_LOADER: list[any] = []

#: The unit of library module `name` (`std.linalg`), loaded once per process.
pub fn load_lib(name: str) -> Unit {
    if name not in _LIBS {
        let loader = LIB_LOADER[0]
        _LIBS[name] = loader(name)
    }
    return _LIBS[name]
}

fn _st_of_elem(elem: int) -> str {
    if elem == E_F64 { return "f64" }
    if elem == E_F32 { return "f32" }
    if elem == E_I32 { return "i32" }
    if elem == E_U8 { return "bool" }
    return "i64"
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
    if t.kind == TyKind.Bytes { return "y" }
    return ""
}

fn _st_of_code(c: str) -> str {
    if c == "I" { return "i64" }
    if c == "F" { return "f64" }
    if c == "B" { return "bool" }
    if c == "f" { return "[f64" }
    if c == "i" { return "[i64" }
    if c == "b" { return "[bool" }
    if c == "y" { return "[b8" }
    return ""
}

fn _ty_of_code(c: str) -> int {
    if c == "I" { return T_I64 }
    if c == "F" { return T_F64 }
    if c == "B" { return T_BOOL }
    return T_PTR
}

fn _elem_of_code(c: str) -> int {
    if c == "y" { return E_B8 }
    if c == "g" { return E_F32 }
    if c == "f" { return E_F64 }
    if c == "i" { return E_I64 }
    return E_U8
}

fn _elem_ty(elem: int) -> int {
    if elem == E_F64 or elem == E_F32 { return T_F64 }
    if elem == E_I32 or elem == E_U32 { return T_I64 }
    if elem == E_I64 or elem == E_B8 { return T_I64 }
    return T_BOOL
}

fn _unsupported(what: str) -> void { throw ValueError(f"tier: {what}") }

#: True when declaration `decl` carries decorator `name`.
pub fn has_decorator(decl: Node, name: str) -> bool {
    if not decl.has("decorators") { return false }
    let ds: list[str]? = decl.get("decorators")
    for d in ds ?? [] {
        if d == name { return true }
    }
    return false
}

#: Nests with at least this many multiply-adds call the SME kernel (`JAITHON_TIER_SME_MIN`).
pub const SME_MIN_WORK: int = 1500

#: Smaller f64 nests with at least this many call the NEON kernel (`JAITHON_TIER_NEON_MIN`);
#: below it the loops are compiled in place.
pub const NEON_MIN_WORK: int = 256

fn _env_int(name: str, fallback: int) -> int {
    let s = __prim__.os_env(name) ?? ""
    if s == "" { return fallback }
    return int(s)
}

let _SME: bool = __prim__.tier_sme()

#: Source edits the builders found while `REWRITE[0]` is set: `(start, end, kind, text)` with
#: kind 0 an opening inserted at `start`, 1 `[start, end)` replaced, 2 a closing inserted at `end`.
#: They give interpreted code the float32 rounding and `@ieee` semantics compiled code has.
pub var REWRITE: list[bool] = [false]
#: The unit `semantic_text` is rewriting; builders of other units record nothing.
pub var REWRITE_HOME: list[any] = [null]

#: `O_CALL` targets, process-wide: an `O_CALL`'s `imm` indexes this list of `(unit, name)`.
pub var CALLEES: list[tuple[any, str]] = []

#: The `O_CALL` key of function `name` in unit `u`.
pub fn callee_key(u: Unit, name: str) -> int {
    for (k, (cu, cn)) in CALLEES.enumerate() {
        if cn == name and cu is u { return k }
    }
    CALLEES.push((u, name))
    return CALLEES.len() - 1
}
pub var EDITS: list[tuple[int, int, int, str]] = []

#: The `@ieee` helpers the edits call, by name.
pub let IEEE_OPS: dict[str, OpKind] = {
    "__jai_ieee_lt": OpKind.Lt,
    "__jai_ieee_le": OpKind.Le,
    "__jai_ieee_gt": OpKind.Gt,
    "__jai_ieee_ge": OpKind.Ge,
    "__jai_ieee_div": OpKind.Div,
}

let _IEEE_NAMES: dict[OpKind, str] = {
    OpKind.Lt: "__jai_ieee_lt",
    OpKind.Le: "__jai_ieee_le",
    OpKind.Gt: "__jai_ieee_gt",
    OpKind.Ge: "__jai_ieee_ge",
    OpKind.Div: "__jai_ieee_div",
}

let _ROUND_OPEN: str = "__prim__.f32_round(float("
let _ROUND_CLOSE: str = "))"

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
    pub var scopes: list[list[tuple[str, str, int, str]]]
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
    #: Scalar types finer than the IR type (`f32`, sized ints), by value id.
    pub var sty: dict[int, str]
    #: Kernel semantics: `float` is `f32`, `int` is `i32`, floats follow IEEE, ints wrap.
    pub var kernel: bool
    #: Local names bound to aggregates, to their class.
    pub var agg_of: dict[str, str]
    #: The thread index values `tid()` reads in a kernel.
    pub var tids: list[int]
    #: The class of the current function's aggregate result, or empty.
    pub var ret_agg: str
    #: Kernel arguments in declaration order: `(arg value, kind)`, kind one of `ptr f i u`.
    pub var pwords: list[tuple[int, str]]
    #: Kernel array parameters in order: `(storage kind, written)` filled after building.
    pub var arrays: list[_View]
    #: Set while inlining a class's `init`, the only place fields may be assigned.
    pub var in_init: int
    #: Set when building the per-thread GPU function: atomics stay `O_ATOM`.
    pub var gpu_atomics: bool
    #: Entry argument position (one per signature character) and each parameter's first one.
    pub var argpos: int
    pub var param_pos: list[int]
    pub var ret_sts: list[str]
    #: Stack bytes taken by local lists so far.
    pub var stack_bytes: int
    #: `@fast_math` on the function being lowered: FMA contraction and reassociation allowed.
    pub var fast: bool
    #: `@ieee` on the function being lowered: float compares, division and sqrt follow IEEE 754.
    pub var ieee: bool
    #: The unit being compiled; edits are only recorded for its own source.
    pub var home: Unit
    pub var origin: dict[int, Node]
    pub var edits: list[tuple[int, int, int, str]]
    pub var f32_keys: set[str]
    pub var quiet: int
    #: Dict parameters by name.
    pub var dicts: dict[str, _DictRef]
    #: The declared reference type of reference locals, by env key (narrowing rebinds them).
    pub var ref_decl: dict[str, str]
    #: Check every entry of dict parameters at entry, so lookups after side effects need no checks.
    #: Costs O(capacity) per call, so it is used only when lookups would otherwise check too late.
    pub var dict_scan: bool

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
        self.sty = {}
        self.kernel = false
        self.agg_of = {}
        self.tids = []
        self.ret_agg = ""
        self.pwords = []
        self.arrays = []
        self.in_init = 0
        self.gpu_atomics = false
        self.argpos = 0
        self.param_pos = []
        self.ret_sts = []
        self.stack_bytes = 0
        self.fast = name in unit.fns and has_decorator(unit.fns[name].decl, "fast_math")
        self.ieee = name in unit.fns and has_decorator(unit.fns[name].decl, "ieee")
        self.home = unit
        self.origin = {}
        self.edits = []
        self.f32_keys = set()
        self.quiet = 0
        self.dicts = {}
        self.ref_decl = {}
        self.dict_scan = false
    }

    fn _recording(self) -> bool {
        return REWRITE[0] and
            self.quiet == 0 and
            not self.kernel and
            self.unit is self.home and
            self.home is REWRITE_HOME[0]
    }

    fn _edit(self, start: int, end: int, kind: int, text: str) -> void {
        if self._recording() { self.edits.push((start, end, kind, text)) }
    }

    #: The source range of `node` widened over the grouping parentheses its span leaves unbalanced.
    fn _bal(self, node: Node) -> tuple[int, int] {
        return self._bal_range(node.span.start, node.span.end)
    }

    fn _bal_range(self, s0: int, e0: int) -> tuple[int, int] {
        let text = self.home.text
        var s = s0
        var e = e0
        var depth = 0
        var lack = 0
        for k in s..e {
            let ch = text[k]
            if ch == "(" {
                depth += 1
            } elif ch == ")" {
                depth -= 1
                if depth < 0 {
                    lack += 1
                    depth = 0
                }
            }
        }
        while lack > 0 {
            var k = s - 1
            while k >= 0 and
                (text[k] == " " or text[k] == "\n" or text[k] == "\r" or text[k] == "\t") {
                k -= 1
            }
            if k < 0 or text[k] != "(" { return (s0, e0) }
            s = k
            lack -= 1
        }
        while depth > 0 {
            var k = e
            while k < text.len() and
                (text[k] == " " or text[k] == "\n" or text[k] == "\r" or text[k] == "\t") {
                k += 1
            }
            if k >= text.len() or text[k] != ")" { return (s0, e0) }
            e = k + 1
            depth -= 1
        }
        return (s, e)
    }

    fn _wrap_round(self, node: Node) -> void {
        if not self._recording() { return }
        let (s, e) = self._bal(node)
        self._edit(s, e, 0, _ROUND_OPEN)
        self._edit(s, e, 2, _ROUND_CLOSE)
    }

    #: Route binary `node` through helper `name`: its operator becomes the argument comma.
    fn _helper_binary(self, node: Node, name: str) -> void {
        if not self._recording() { return }
        let text = self.home.text
        let left = node.require("left")
        let right = node.require("right")
        let (s, e) = self._bal(node)
        var k = left.span.end
        while k < right.span.start and
            (text[k] == " " or text[k] == ")" or text[k] == "\n" or text[k] == "\r" or text[k] == "\t") {
            k += 1
        }
        var j = k
        while j < right.span.start and
            (text[j] == "<" or text[j] == ">" or text[j] == "=" or text[j] == "/") {
            j += 1
        }
        if j == k { _unsupported("an operator the rewrite cannot find") }
        self._edit(s, e, 0, name + "(")
        self._edit(k, j, 1, ",")
        self._edit(s, e, 2, ")")
    }

    fn _commit(self) -> void {
        if REWRITE[0] {
            for e in self.edits { EDITS.push(e) }
        }
    }

    #: Lower the function declaration `decl` into `self.f`.
    pub fn build(self, decl: Node) -> Func {
        let entry = self.f.new_block()
        self.cur = entry
        var sig = ""
        self._push_scope()
        var checks: list[tuple[int, str, _View?]] = []
        for record in decl.records("params") {
            let name: str = record["name"]
            if name == "self" { _unsupported("a method") }
            if record.get("isVariadic", false) or record.get("isKwRest", false) {
                _unsupported("a variadic parameter")
            }
            let rst = self._ref_st(param_type(record))
            if rst != "" {
                sig += self._bind_ref_param(entry, name, rst, checks)
                continue
            }
            let st = self._param_st(record)
            let lists_ok = st == "[f64" or
                st == "[i64" or
                st == "[bool" or
                st == "[b8" or
                st == "[f32"
            if st == "" or _is_agg(st) or st.starts_with("[") and not lists_ok and not self.kernel {
                _unsupported(f"parameter `{name}` has a type the tier does not compile")
            }
            sig += self._bind_param(entry, name, st)
        }
        self.f.sig = sig
        self._check_params(checks)
        self.ret_sts = self._ret_sts(decl)
        for st in self.ret_sts {
            if _is_agg(st) { _unsupported("an aggregate result from a compiled entry") }
        }
        self.ret_tys = self._ret_tys(decl)
        self.f.rets = self.ret_tys
        let body = decl.require("body")
        if decl.flag("isExprBody") or body.kind != NodeKind.Block {
            self._return_values(body)
        } else {
            self._block(body)
        }
        if self.cur >= 0 {
            if self.ret_tys.len() > 0 {
                _unsupported("a path that falls off the end without a return")
            }
            self._ret([])
        }
        self._pop_scope()
        self._commit()
        return self.f
    }

    #: Lower `@kernel` function `decl` with kernel semantics. The CPU form (`driver`) loops over
    #: every thread index; the GPU form runs one thread whose indices are arguments 2000 to 2002.
    #: Both take the kernel's parameters (aggregates flattened) and then the grid size.
    pub fn build_kernel(self, decl: Node, driver: bool) -> Func {
        self.kernel = true
        self.f.kernel = true
        self.gpu_atomics = not driver
        let entry = self.f.new_block()
        self.cur = entry
        var sig = ""
        self._push_scope()
        for record in decl.records("params") {
            let name: str = record["name"]
            let st = self.tt(param_type(record))
            if st == "" or
                st.starts_with("[") and st != "[f32" and st != "[i32" and st != "[u32" and not _is_agg(st[1:]) {
                _unsupported(f"kernel parameter `{name}` has a type kernels do not take")
            }
            sig += self._bind_param(entry, name, st)
        }
        var dims: list[int] = []
        for _k in 0..3 {
            let (v, code) = self._scalar_arg(entry, "i32")
            dims.push(v)
            sig += code
        }
        self.f.sig = sig
        if self._ret_sts(decl).len() > 0 { _unsupported("a kernel that returns a value") }
        self.ret_tys = []
        self.ret_sts = []
        self.f.rets = []
        let body = decl.require("body")
        if driver {
            fn inner() -> void {
                self.tids = [
                    self.env[self.names["__tx"]],
                    self.env[self.names["__ty"]],
                    self.env[self.names["__tz"]],
                ]
                self.thread_body(body)
            }
            fn middle() -> void {
                self.range_loop(self.f.ci(0), dims[0], "__tx", false, body, inner)
            }
            fn outer() -> void {
                self.range_loop(self.f.ci(0), dims[1], "__ty", false, body, middle)
            }
            self.range_loop(self.f.ci(0), dims[2], "__tz", false, body, outer)
        } else {
            for k in 0..3 {
                self.tids.push(self._mark(self.f.emit(entry, O_ARG, T_I64, [], 2000 + k), "i32"))
            }
            self.thread_body(body)
        }
        if self.cur >= 0 { self._ret([]) }
        self._pop_scope()
        return self.f
    }

    pub fn thread_body(self, body: Node) -> void {
        let join = _Join(self.f.new_block(), self._visible())
        let saved = self.ret_join
        self.ret_join = join
        self.inlining.push("#kernel")
        if body.kind == NodeKind.Block { self._block(body) } else { self._stmt(body) }
        self.inlining.pop()
        if self.cur >= 0 { self._edge(join) }
        self.ret_join = saved
        self._seal(join)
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
                let elem = _elem_of_code(code)
                self._declare_list(name, _View(ptr, length, elem, self.nparams, if elem == E_F32 {
                    "f32"
                } else {
                    ""
                }))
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
        self._commit()
        return self.f
    }

    #: The tier type an annotation names in `unit`, or "" when the tier cannot hold it.
    pub fn tt(self, te: TypeExpr?, unit: Unit? = null) -> str {
        if te is null { return "" }
        let t = te ?? (throw ValueError("tier: type"))
        let u = unit ?? self.unit
        let n = t.name ?? ""
        if t.kind == TypeKind.Name {
            if n == "float" { return if self.kernel { "f32" } else { "f64" } }
            if n == "int" { return if self.kernel { "i32" } else { "i64" } }
            if n == "bytes" and not self.kernel { return "[b8" }
            if n in _SCALAR_NAMES { return _SCALAR_NAMES[n] }
            if n in u.classes { return "@" + class_key(u.classes[n]) }
            return ""
        }
        if t.kind == TypeKind.Generic and t.args.len() == 1 {
            let e = self.tt(t.args[0], u)
            if e == "" { return "" }
            if n == "list" and
                not self.kernel and
                (e == "f64" or e == "i64" or e == "bool" or e == "f32") {
                return "[" + e
            }
            if n == "array" and not e.starts_with("[") and e != "bool" { return "[" + e }
        }
        return ""
    }

    fn _ir(self, st: str) -> int {
        if _is_float(st) { return T_F64 }
        if st == "bool" { return T_BOOL }
        if _is_agg(st) or st.starts_with("[") { _unsupported(f"a {st} where a scalar is expected") }
        return T_I64
    }

    fn _dfloat(self) -> str { return if self.kernel { "f32" } else { "f64" } }

    fn _dint(self) -> str { return if self.kernel { "i32" } else { "i64" } }

    #: The scalar type of value `v`: `flit`/`ilit` for literals that adapt to their partner.
    fn _st(self, v: int) -> str {
        let known = self.sty.get(v, "")
        if known != "" { return known }
        let x = self.f.vals[v]
        if x.ty == T_BOOL { return "bool" }
        if x.op == O_CF { return "flit" }
        if x.op == O_CI { return "ilit" }
        if x.ty == T_F64 { return self._dfloat() }
        return self._dint()
    }

    fn _mark(self, v: int, st: str) -> int {
        if st != "f64" and st != "i64" and st != "bool" { self.sty[v] = st }
        if st == "f32" { self.f.f32s.add(v) }
        return v
    }

    fn _concrete(self, st: str) -> str {
        if st == "flit" { return self._dfloat() }
        if st == "ilit" { return self._dint() }
        return st
    }

    #: The type `a op b` computes in, by C's usual conversions with literals adapting.
    fn _common(self, a: str, b: str) -> str {
        if _is_float(a) or _is_float(b) {
            if a == "f64" or b == "f64" { return "f64" }
            if a == "f32" or b == "f32" { return "f32" }
            return self._dfloat()
        }
        if a == "bool" and b == "bool" { return "bool" }
        if a == "ilit" and b == "ilit" { return self._dint() }
        if a == "ilit" or a == "bool" { return self._concrete(b) }
        if b == "ilit" or b == "bool" { return a }
        if a == b { return a }
        if a == "i64" or b == "i64" { return "i64" }
        let wa = _WIDTH[a]
        let wb = _WIDTH[b]
        if wa != wb { return if wa > wb { a } else { b } }
        return if a.starts_with("u") { a } else { b }
    }

    #: `v` converted to scalar type `st`, with kernel or Jaithon semantics for float to int.
    fn _to(self, v: int, st: str) -> int {
        let have = self._st(v)
        if have == st { return v }
        if have.starts_with("&") or st.starts_with("&") {
            if not have.starts_with("&") or not st.starts_with("&") {
                _unsupported(f"a {have} where a {st} is expected")
            }
            return self._ref_to(v, have, st)
        }
        let x = self.f.vals[v]
        if st == "f64" {
            if have == "f32" { return self._mark(self._emit(O_COPY, T_F64, [v]), "f64") }
            if _is_float(have) { return v }
            return self._i2f(v)
        }
        if st == "f32" {
            let exact = x.op == O_CF and __prim__.f32_round(x.fimm) == x.fimm or
                x.op == O_CI and x.imm > -16777216 and x.imm < 16777216
            if self._recording() and v in self.origin and not exact {
                self._wrap_round(self.origin[v])
            }
            if x.op == O_CF {
                return self._mark(
                    self._emit(O_COPY, T_F64, [self.cf(__prim__.f32_round(x.fimm))]),
                    "f32"
                )
            }
            if x.op == O_CI {
                return self._mark(
                    self._emit(O_COPY, T_F64, [self.cf(__prim__.f32_round(float(x.imm)))]),
                    "f32"
                )
            }
            let wide = if _is_float(have) { v } else { self._i2f(v) }
            return self._mark(self._emit(O_FRND, T_F64, [wide]), "f32")
        }
        if st == "bool" {
            if have == "bool" { return v }
            _unsupported(f"a {have} where a bool is expected")
        }
        if _is_agg(st) or st.starts_with("[") { _unsupported(f"a {have} where a {st} is expected") }
        if _is_float(have) {
            if st == "i64" and not self.kernel { return self._emit(O_F2I, T_I64, [v], S_F2I) }
            let n = self._emit(O_F2IS, T_I64, [v], if st.starts_with("u") { 1 } else { 0 })
            if st == "i32" or st == "u32" or st == "i64" or st == "u64" { return self._mark(n, st) }
            return self._wrap(n, st)
        }
        if st == "i64" or st == "u64" {
            if x.op == O_CI { return v }
            return self._mark(self._emit(O_COPY, T_I64, [v]), st)
        }
        if x.op == O_CI {
            return self._mark(self._emit(O_COPY, T_I64, [self.ci(_wrap_const(x.imm, st))]), st)
        }
        if have == "bool" { return self._mark(self._emit(O_COPY, T_I64, [v]), st) }
        return self._wrap(v, st)
    }

    fn _wrap(self, v: int, st: str) -> int {
        if st == "u64" or st == "i64" { return self._mark(v, st) }
        let w = _WIDTH[st]
        return self._mark(self._emit(O_EXT, T_I64, [v], if st.starts_with("u") {
            64 + w
        } else {
            w
        }), st)
    }

    fn _float_of(self, v: int) -> int {
        let st = self._st(v)
        if _is_float(st) { return v }
        return self._to(v, self._dfloat())
    }

    #: Arithmetic in a sized int type: computed in 64 bits, then wrapped to its width.
    fn _sized_op(self, op: OpKind, a: int, b: int, st: str) -> int {
        let x = self._to(a, st)
        let y = self._to(b, st)
        let w = _WIDTH[st]
        if op == OpKind.Add or op == OpKind.AddWrap {
            return self._wrap(self._emit(O_IADD, T_I64, [x, y]), st)
        }
        if op == OpKind.Sub or op == OpKind.SubWrap {
            return self._wrap(self._emit(O_ISUB, T_I64, [x, y]), st)
        }
        if op == OpKind.Mul or op == OpKind.MulWrap {
            return self._wrap(self._emit(O_IMUL, T_I64, [x, y]), st)
        }
        if op == OpKind.Band { return self._wrap(self._emit(O_IAND, T_I64, [x, y]), st) }
        if op == OpKind.Bor { return self._wrap(self._emit(O_IOR, T_I64, [x, y]), st) }
        if op == OpKind.Bxor { return self._wrap(self._emit(O_IXOR, T_I64, [x, y]), st) }
        if st == "u64" { _unsupported(f"u64 operator {op}") }
        if op == OpKind.FloorDiv { return self._wrap(self._emit(O_DIVO, T_I64, [x, y]), st) }
        if op == OpKind.Mod { return self._wrap(self._emit(O_MODO, T_I64, [x, y]), st) }
        if op == OpKind.Shl or op == OpKind.Shr {
            let k = self._emit(O_IAND, T_I64, [y, self.ci(w - 1)])
            if op == OpKind.Shl { return self._wrap(self._emit(O_ISHL, T_I64, [x, k]), st) }
            let shift = if st.starts_with("u") { O_ISHRU } else { O_ISHR }
            return self._mark(self._emit(shift, T_I64, [x, k]), st)
        }
        _unsupported(f"{st} operator {op}")
        return -1
    }

    #: Arithmetic in `f32`: the f64 operation on f32 values, rounded, which is exact for these.
    fn _f32_op(self, op: OpKind, a: int, b: int) -> int {
        let x = self._to(a, "f32")
        let y = self._to(b, "f32")
        var r = -1
        if op == OpKind.Add {
            r = self._emit(O_FADD, T_F64, [x, y])
        } elif op == OpKind.Sub {
            r = self._emit(O_FSUB, T_F64, [x, y])
        } elif op == OpKind.Mul {
            r = self._emit(O_FMUL, T_F64, [x, y])
        } elif op == OpKind.Div {
            r = if self.kernel { self._emit(O_FDIV, T_F64, [x, y]) } else { self._fdiv(x, y) }
        } elif op == OpKind.Pow {
            let yv = self.f.vals[b]
            if not (yv.op == O_CI and yv.imm == 2 or yv.op == O_CF and yv.fimm == 2.0) {
                _unsupported("float `**` other than squaring")
            }
            r = self._emit(O_FMUL, T_F64, [x, x])
        } else {
            _unsupported(f"f32 operator {op}")
        }
        return self._mark(self._emit(O_FRND, T_F64, [r]), "f32")
    }

    #: The class info behind aggregate type `st`.
    fn _cls(self, st: str) -> ClassInfo { return _CLASS_KEYS[st[1:]] }

    #: The layout of aggregate type `st`.
    pub fn layout(self, st: str) -> Layout {
        let key = f"{st}:{self.kernel}"
        if key in _LAYOUTS { return _LAYOUTS[key] }
        let ci = self._cls(st)
        let lay = Layout()
        var at = 0
        var align = 1
        for (fname, te) in ci.fields {
            let fst = self.tt(te, ci.owner)
            if fst == "" or fst.starts_with("[") {
                _unsupported(f"field `{fname}` of `{ci.name}` is not a value type")
            }
            var size = 1
            var falign = 1
            var sub = Layout()
            if _is_agg(fst) {
                sub = self.layout(fst)
                size = sub.size
                falign = sub.align
            } elif fst == "f64" or fst == "i64" or fst == "u64" {
                size = 2
                falign = 2
            }
            at = (at + falign - 1) // falign * falign
            lay.fields.push((fname, lay.comps.len(), fst))
            if _is_agg(fst) {
                for (k, c) in sub.comps.enumerate() {
                    lay.comps.push(c)
                    lay.offs.push(at + sub.offs[k])
                }
            } else {
                lay.comps.push(fst)
                lay.offs.push(at)
            }
            at += size
            if falign > align { align = falign }
        }
        let owner: Unit = ci.owner
        if owner.lib == "std.linalg" {
            if ci.name == "vec3" or ci.name == "vec4" or ci.name == "quat" { align = 4 }
            if ci.name == "vec2" { align = 2 }
        }
        lay.align = align
        lay.size = (at + align - 1) // align * align
        _LAYOUTS[key] = lay
        return lay
    }

    fn _width_of(self, st: str) -> int {
        if _is_agg(st) { return self.layout(st).comps.len() }
        return 1
    }

    #: Storage kind and load kind of array element type `et`.
    fn _storage(self, et: str) -> int {
        var kinds: list[str] = [et]
        if _is_agg(et) { kinds = self.layout(et).comps }
        var stg = -1
        for k in kinds {
            var s = -1
            if k == "b8" {
                s = E_B8
            } elif k == "f32" {
                s = E_F32
            } elif k == "f64" {
                s = E_F64
            } elif k == "i64" {
                s = E_I64
            } elif k == "bool" {
                s = E_U8
            } elif _is_sized(k) and k != "u64" {
                s = E_I32
            } else {
                _unsupported(f"an array of {et}")
            }
            if stg >= 0 and s != stg {
                _unsupported(f"an array of {et}, whose fields need different storage")
            }
            stg = s
        }
        if _is_agg(et) and stg != E_F32 and stg != E_I32 {
            _unsupported(f"an array of {et} in 64-bit storage")
        }
        return stg
    }

    fn _load_kind(self, stg: int, st: str) -> int {
        if stg == E_I32 and st.starts_with("u") { return E_U32 }
        return stg
    }

    #: Element `idx` (already checked) of view `view`, as a scalar or an aggregate.
    fn _load_elem(self, view: _View, idx: int) -> any {
        if view.et.starts_with("&") {
            let at = self._emit(
                O_IADD,
                T_I64,
                [self._emit(O_IMUL, T_I64, [idx, self.ci(2)]), self.ci(1)]
            )
            return self._mark(self._emit(O_OLOAD, T_I64, [view.ptr, at], E_I64), view.et)
        }
        if not _is_agg(view.et) {
            let st = if view.et == "" { "" } else { view.et }
            let v = self._emit(
                O_LOAD,
                _elem_ty(view.elem),
                [view.ptr, idx],
                self._load_kind(view.elem, st)
            )
            if st != "" { self._mark(v, st) }
            return v
        }
        let lay = self.layout(view.et)
        let base = self._slot(self._emit(O_IMUL, T_I64, [idx, self.ci(view.stride)]))
        var comps: list[int] = []
        for (k, c) in lay.comps.enumerate() {
            let at = if lay.offs[k] == 0 {
                base
            } else {
                self._slot(self._emit(O_IADD, T_I64, [base, self.ci(lay.offs[k])]))
            }
            let v = self._emit(O_LOAD, self._ir(c), [view.ptr, at], self._load_kind(view.elem, c))
            comps.push(self._mark(v, c))
        }
        return _Agg(view.et, comps)
    }

    #: A storage slot index of a checked element: below the list length, so it fits 32 bits.
    fn _slot(self, v: int) -> int {
        if not self.kernel { return v }
        return self._emit(O_EXT, T_I64, [v], 32)
    }

    fn _store_elem(self, view: _View, idx: int, value: any) -> void {
        if view.elem == E_B8 { _unsupported("a store into bytes") }
        if view.et.starts_with("&") { _unsupported("a store into a list of instances") }
        if not _is_agg(view.et) {
            let v: int = value
            let st = if view.et == "" { _st_of_elem(view.elem) } else { view.et }
            self._emit(O_STORE, T_VOID, [view.ptr, idx, self._to(v, st)], view.elem)
            self.f.written.add(view.param)
            return
        }
        let a: _Agg = value
        let lay = self.layout(view.et)
        let base = self._slot(self._emit(O_IMUL, T_I64, [idx, self.ci(view.stride)]))
        for (k, c) in lay.comps.enumerate() {
            let at = if lay.offs[k] == 0 {
                base
            } else {
                self._slot(self._emit(O_IADD, T_I64, [base, self.ci(lay.offs[k])]))
            }
            self._emit(O_STORE, T_VOID, [view.ptr, at, self._to(a.comps[k], c)], view.elem)
        }
        self.f.written.add(view.param)
    }

    #: Bind parameter `name` of tier type `st` from the entry arguments.
    fn _bind_param(self, entry: int, name: str, st: str) -> str {
        if st.starts_with("[") {
            let et = st[1:]
            let ptr = self.f.emit(entry, O_ARG, T_PTR, [], self.int_args)
            let length = self.f.emit(entry, O_ARG, T_I64, [], self.int_args + 1)
            self.int_args += 2
            self.pwords.push((ptr, "ptr"))
            self.pwords.push((length, "u"))
            let stg = self._storage(et)
            var stride = 1
            var count = length
            if _is_agg(et) {
                stride = self.layout(et).size
                count = self._count_of(entry, length, stride)
            }
            self.param_pos.push(self.argpos)
            let view = _View(ptr, length, stg, self.argpos, if stg == E_B8 {
                ""
            } else {
                et
            }, stride, count)
            self.argpos += 1
            self._declare_list(name, view)
            self.arrays.push(view)
            self.nparams += 1
            if stg == E_F32 { return "g" }
            if stg == E_I32 { return "j" }
            if stg == E_B8 { return "y" }
            if stg == E_F64 { return "f" }
            if stg == E_I64 { return "i" }
            return "b"
        }
        self.param_pos.push(self.argpos)
        if _is_agg(st) {
            let lay = self.layout(st)
            var comps: list[int] = []
            var sig = ""
            for c in lay.comps {
                let (v, code) = self._scalar_arg(entry, c)
                comps.push(v)
                sig += code
            }
            self._declare_agg(name, _Agg(st, comps))
            self.nparams += 1
            return sig
        }
        let (v, code) = self._scalar_arg(entry, st)
        self._declare(name, v)
        if st == "f32" and not self.kernel { self.f32_keys.add(self.names[name]) }
        self.nparams += 1
        return code
    }

    fn _count_of(self, entry: int, length: int, stride: int) -> int {
        var sh = 0
        while 1 << sh < stride { sh += 1 }
        if 1 << sh == stride { return self.f.emit(entry, O_ISHR, T_I64, [length, self.ci(sh)]) }
        return self.f.emit(entry, O_IDIVF, T_I64, [length, self.ci(stride)])
    }

    fn _scalar_arg(self, entry: int, st: str) -> tuple[int, str] {
        self.argpos += 1
        if _is_float(st) {
            let raw = self.f.emit(entry, O_ARG, T_F64, [], 1000 + self.float_args)
            self.float_args += 1
            self.pwords.push((raw, "f"))
            if st == "f32" {
                return (self._mark(self.f.emit(entry, O_FRND, T_F64, [raw]), "f32"), "F")
            }
            return (raw, "F")
        }
        let ty = if st == "bool" { T_BOOL } else { T_I64 }
        let raw = self.f.emit(entry, O_ARG, ty, [], self.int_args)
        self.int_args += 1
        self.pwords.push((raw, if st.starts_with("u") { "u" } else { "i" }))
        if st == "bool" { return (raw, "B") }
        if _is_sized(st) and st != "u64" {
            let w = _WIDTH[st]
            return (self._mark(self.f.emit(entry, O_EXT, T_I64, [raw], if st.starts_with("u") {
                64 + w
            } else {
                w
            }), st), "I")
        }
        return (self._mark(raw, st), "I")
    }

    fn _declare_agg(self, name: str, a: _Agg) -> void {
        self._record(name)
        if name in self.names { self.names.remove(name) }
        if name in self.lnames { self.lnames.remove(name) }
        self.agg_of[name] = a.cls
        for (k, c) in a.comps.enumerate() { self._declare_comp(f"{name}.{k}", c) }
    }

    fn _declare_comp(self, key_name: str, value: int) -> void {
        self._record(key_name)
        self.counter += 1
        let key = f"{key_name}#{self.counter}"
        self.names[key_name] = key
        self.env[key] = value
    }

    fn _agg_var(self, name: str) -> _Agg {
        let cls = self.agg_of[name]
        var comps: list[int] = []
        for k in 0..self._width_of(cls) { comps.push(self.env[self.names[f"{name}.{k}"]]) }
        return _Agg(cls, comps)
    }

    fn _set_agg_var(self, name: str, a: _Agg, first: int = 0) -> void {
        for (k, c) in a.comps.enumerate() {
            let key = self.names[f"{name}.{first + k}"]
            self.env[key] = self._to(c, self._concrete(self._st(self.env[key])))
        }
    }

    fn _ret_of(self, decl: Node, owner: Unit) -> str {
        let te = decl.type_field("returnType")
        if te is null { return "" }
        let st = self.tt(te, owner)
        return if _is_agg(st) { st } else { "" }
    }

    fn _method_ret(self, cls: str, name: str) -> str {
        let ci = self._cls(cls)
        if name not in ci.methods { return "" }
        return self._ret_of(ci.methods[name], ci.owner)
    }

    #: The aggregate type of `node` from the tier's own view, "" for none, "?" when unknown.
    fn _agg_type_of(self, node: Node) -> str {
        let kind = node.kind
        if kind == NodeKind.Cast { return self._agg_type(node.require("operand")) }
        if kind == NodeKind.Binary {
            let op = node.op()
            var mname = ""
            if op == OpKind.Add { mname = "__add__" }
            if op == OpKind.Sub { mname = "__sub__" }
            if op == OpKind.Mul { mname = "__mul__" }
            if op == OpKind.Div { mname = "__div__" }
            if mname == "" { return "?" }
            let lt = self._agg_type(node.require("left"))
            if lt != "" { return self._method_ret(lt, mname) }
            let rt = self._agg_type(node.require("right"))
            if rt != "" and op == OpKind.Mul { return self._method_ret(rt, "__rmul__") }
            return ""
        }
        if kind == NodeKind.Ternary { return self._agg_type(node.require("thenExpr")) }
        if kind == NodeKind.IfExpr or kind == NodeKind.If {
            return self._agg_type(self._branch_node(node.require("thenBranch")))
        }
        if kind == NodeKind.Unary and node.op() == OpKind.Neg {
            let t = self._agg_type(node.require("operand"))
            return if t == "" { "" } else { self._method_ret(t, "__neg__") }
        }
        if kind == NodeKind.Member {
            let ot = self._agg_type(node.require("object"))
            if ot == "" { return "?" }
            let lay = self.layout(ot)
            for (fname, _first, fst) in lay.fields {
                if fname == node.text("name") { return if _is_agg(fst) { fst } else { "" } }
            }
            return ""
        }
        if kind == NodeKind.Call {
            let callee = node.require("callee")
            if callee.kind == NodeKind.Ident {
                let n = callee.text("name")
                if n in self.names or n in self.agg_of or n in self.lnames { return "?" }
                if n in self.unit.classes { return "@" + class_key(self.unit.classes[n]) }
                if n in self.unit.fns { return self._ret_of(self.unit.fns[n].decl, self.unit) }
                if n in self.unit.imported {
                    let (owner, real) = self.unit.imported[n]
                    let ou: Unit = owner
                    return self._ret_of(ou.fns[real].decl, ou)
                }
                return "?"
            }
            if callee.kind == NodeKind.Member {
                let obj = callee.require("object")
                if obj.kind == NodeKind.Ident and
                    obj.text("name") in self.unit.classes and
                    obj.text("name") not in self.names {
                    let ci = self.unit.classes[obj.text("name")]
                    let m = callee.text("name")
                    return if m in ci.methods { self._ret_of(ci.methods[m], ci.owner) } else { "" }
                }
                let ot = self._agg_type(obj)
                if ot != "" { return self._method_ret(ot, callee.text("name")) }
            }
        }
        return "?"
    }

    #: The aggregate type `node` evaluates to, or "".
    fn _agg_type(self, node: Node) -> str {
        if node.kind == NodeKind.Self { return self.agg_of.get("self", "") }
        if node.kind == NodeKind.NullLit or self._ref_type(node) != "" { return "" }
        if node.kind == NodeKind.Ident {
            let n = node.text("name")
            if n in self.agg_of and n not in self.names { return self.agg_of[n] }
            return ""
        }
        if node.kind == NodeKind.Index {
            let obj = node.require("object")
            if obj.kind == NodeKind.Ident and obj.text("name") in self.lnames {
                let et = self.views[self.lnames[obj.text("name")]].et
                return if _is_agg(et) { et } else { "" }
            }
        }
        let known = self._agg_type_of(node)
        if known != "?" { return known }
        let t = self.ctx.type_of(node)
        if t is null { return "" }
        let ty = t ?? (throw ValueError("tier: type"))
        if ty.kind != TyKind.Class { return "" }
        let parts = ty.name.split(".")
        let n = parts[parts.len() - 1]
        if n in self.unit.classes { return "@" + class_key(self.unit.classes[n]) }
        for (_k, ci) in _CLASS_KEYS.items() {
            if ci.name == n { return "@" + class_key(ci) }
        }
        return ""
    }

    fn _param_st(self, record: dict[str, any]) -> str {
        let st = self.tt(param_type(record))
        if st != "" { return st }
        return _st_of_code(kind_code(self.ctx.resolved_type(param_type(record))))
    }

    #: The scalar or aggregate types of `decl`'s results, in order; empty for `void`.
    fn _ret_sts(self, decl: Node) -> list[str] {
        let te = decl.type_field("returnType")
        if te is null { return [] }
        let t = te ?? (throw ValueError("tier: type"))
        if t.kind == TypeKind.Tuple {
            var out: list[str] = []
            for a in t.args {
                let st = self.tt(a)
                if st == "" or _is_agg(st) or st.starts_with("[") {
                    _unsupported("a tuple result with a non-scalar part")
                }
                out.push(st)
            }
            return out
        }
        let st = self.tt(t)
        if st != "" {
            if st.starts_with("[") { _unsupported("a result type the tier does not compile") }
            return [st]
        }
        let legacy = self._ret_tys_legacy(decl)
        var out: list[str] = []
        for ty in legacy {
            out.push(if ty == T_F64 { "f64" } elif ty == T_BOOL { "bool" } else { "i64" })
        }
        return out
    }

    fn _ret_tys(self, decl: Node) -> list[int] {
        var out: list[int] = []
        for st in self._ret_sts(decl) {
            if _is_agg(st) {
                for c in self.layout(st).comps { out.push(self._ir(c)) }
            } else {
                out.push(self._ir(st))
            }
        }
        return out
    }

    fn _ret_tys_legacy(self, decl: Node) -> list[int] {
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
                if c == "" or c == "f" or c == "i" or c == "b" or c == "y" {
                    _unsupported("a tuple result with a non-scalar part")
                }
                out.push(_ty_of_code(c))
            }
            return out
        }
        let c = kind_code(t)
        if c == "" or c == "f" or c == "i" or c == "b" or c == "y" {
            _unsupported("a result type the tier does not compile")
        }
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
            let (name, old, old_list, old_agg) = declared[k]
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
            if old_agg == "" {
                if name in self.agg_of { self.agg_of.remove(name) }
            } else {
                self.agg_of[name] = old_agg
            }
            k -= 1
        }
    }

    fn _record(self, name: str) -> void {
        let top = self.scopes[self.scopes.len() - 1]
        top.push(
            (name, self.names.get(name, ""), self.lnames.get(name, -1), self.agg_of.get(name, ""))
        )
    }

    fn _declare(self, name: str, value: int) -> void {
        self._record(name)
        self.counter += 1
        let key = f"{name}#{self.counter}"
        self.names[name] = key
        if name in self.lnames { self.lnames.remove(name) }
        if name in self.agg_of { self.agg_of.remove(name) }
        self.env[key] = value
    }

    fn _declare_list(self, name: str, view: _View) -> void {
        self._record(name)
        if name in self.names { self.names.remove(name) }
        if name in self.agg_of { self.agg_of.remove(name) }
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
            var pst = self._concrete(self._st(first))
            if pst.starts_with("&") {
                for (_src, _s, e) in j.edges { pst = self._join_st(pst, self._st(e[key])) }
            }
            let p = self._mark(self.f.add_param(j.block, self._vty(first)), pst)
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
        self._stmt_list(node.child_list("stmts"))
        self._pop_scope()
    }

    fn _stmt_list(self, stmts: list[Node]) -> void {
        var k = 0
        while k < stmts.len() {
            if self.cur < 0 { break }
            let st = stmts[k]
            if self.fast and
                not self.kernel and
                k + 1 < stmts.len() and
                st.kind == NodeKind.For and
                stmts[k + 1].kind == NodeKind.For and
                self._gemm(stmts[k + 1], st) {
                k += 2
                continue
            }
            self._stmt(st)
            k += 1
        }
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
                if self.ret_tys.len() > 0 {
                    _unsupported("a bare return in a function with a result")
                }
                self._return([])
            } else {
                self._return_values(value)
            }
        } else {
            _unsupported(f"statement {kind}")
        }
    }

    fn _return_values(self, value: Node) -> void {
        if self.ret_agg != "" {
            let a = self._agg(value)
            if self.cur < 0 { return }
            let lay = self.layout(self.ret_agg)
            var out: list[int] = []
            for (k, c) in a.comps.enumerate() { out.push(self._to(c, lay.comps[k])) }
            self._return(out)
            return
        }
        if self.ret_sts.len() > 1 {
            if value.kind != NodeKind.TupleLit {
                _unsupported("a tuple result that is not a tuple literal")
            }
            let items = value.child_list("items")
            if items.len() != self.ret_sts.len() { _unsupported("a tuple of the wrong size") }
            var out: list[int] = []
            for (k, item) in items.enumerate() {
                out.push(self._to(self._expr(item), self.ret_sts[k]))
            }
            self._return(out)
            return
        }
        if self.ret_sts.len() == 0 {
            self._effect(value)
            if self.cur >= 0 { self._return([]) }
            return
        }
        let v = self._expr(value)
        if self.cur < 0 { return }
        self._return([self._to(v, self.ret_sts[0])])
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
        if self._st(v).starts_with("&") { _unsupported("an instance where a scalar is expected") }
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
        let init = node.child("init")
        if init is null { _unsupported("a declaration without a value") }
        let init_node = init ?? (throw ValueError("tier: no init"))
        if pat.kind == NodeKind.PatTuple {
            self._tuple_decl(pat, init_node)
            return
        }
        if pat.kind != NodeKind.PatBind { _unsupported("a destructuring declaration") }
        let name = pat.text("name")
        var te = node.type_field("declaredType")
        if te is null { te = pat.type_field("type") }
        var st = self.tt(te)
        if init_node.kind == NodeKind.Ident and init_node.text("name") in self.lnames {
            self._declare_list(name, self.views[self.lnames[init_node.text("name")]])
            return
        }
        let rst = self._ref_st(te)
        if rst.starts_with("[") or rst.starts_with("{") {
            _unsupported(f"local `{name}` of a list or dict of instances")
        }
        if rst != "" or self._ref_type(init_node) != "" or init_node.kind == NodeKind.NullLit {
            let v = self._expr(init_node)
            if self.cur < 0 { return }
            let want = if rst != "" { rst } else { self._st(v) }
            if not want.starts_with("&") or want == "&?" {
                _unsupported(f"local `{name}` has a type the tier does not compile")
            }
            self._declare(name, self._to(v, want))
            self.ref_decl[self.names[name]] = want
            return
        }
        if self._local_list(name, st, init_node) { return }
        if st.starts_with("[") { _unsupported("a list value other than a parameter") }
        if st == "" { st = self._agg_type(init_node) }
        if _is_agg(st) {
            let a = self._agg(init_node)
            if self.cur < 0 { return }
            self._declare_agg(name, self._agg_to(a, st))
            return
        }
        if st == "" and te is not null {
            let code = kind_code(self.ctx.type_of(pat))
            if code == "" or code == "f" or code == "i" or code == "b" or code == "y" {
                _unsupported(f"local `{name}` has a type the tier does not compile")
            }
            st = _st_of_code(code)
        }
        let v = self._expr(init_node)
        if self.cur < 0 { return }
        if st == "" { st = self._concrete(self._st(v)) }
        if st == "i64" and self._st(v) == "bool" and te is null { st = "bool" }
        self._declare(name, self._to(v, st))
    }

    fn _local_list(self, name: str, st: str, init: Node) -> bool {
        if self.kernel or st != "" and not st.starts_with("[") { return false }
        var items: list[Node] = []
        var fill: Node? = null
        var count = -1
        if init.kind == NodeKind.ListLit {
            items = init.child_list("items")
            count = items.len()
        } elif init.kind == NodeKind.Comprehension {
            return self._local_comp(name, st, init)
        } elif init.kind == NodeKind.Binary and
            init.op() == OpKind.Mul and
            init.require("left").kind == NodeKind.ListLit {
            let one = init.require("left").child_list("items")
            if one.len() != 1 { return false }
            fill = one[0]
            let n = self._expr(init.require("right"))
            if not self.f.is_ci(n) { _unsupported("a local list whose length is not a constant") }
            count = self.f.vals[n].imm
            if count < 0 { count = 0 }
        } else {
            return false
        }
        if self.cur < 0 { return true }
        var values: list[int] = []
        for item in items { values.push(self._expr(item)) }
        var fv = -1
        if fill is not null { fv = self._expr(fill ?? (throw ValueError("tier: fill"))) }
        var et = if st.starts_with("[") { st[1:] } else { "" }
        if et == "" {
            let probe = if fv >= 0 { fv } elif values.len() > 0 { values[0] } else { -1 }
            if probe < 0 { _unsupported("an empty local list without a type") }
            et = self._concrete(self._st(probe))
        }
        if et != "f64" and et != "i64" and et != "bool" { _unsupported(f"a local list of {et}") }
        if count > LOCAL_LIST_ITEMS { _unsupported(f"a local list of {count} items") }
        self.stack_bytes += (count + 1) // 2 * 16
        if self.stack_bytes > LOCAL_LIST_BYTES {
            _unsupported("local lists larger than the stack allows")
        }
        let elem = if et == "f64" { E_F64 } elif et == "i64" { E_I64 } else { E_U8 }
        let p = self._emit(O_SALLOC, T_PTR, [], count)
        let view = _View(p, self.ci(count), elem, -1)
        for (k, v) in values.enumerate() { self._store_elem(view, self.ci(k), v) }
        if fv >= 0 {
            let x = self.f.vals[self._to(fv, et)]
            let zero = x.op == O_CI and x.imm == 0 or x.op == O_CF and x.imm == 0
            if not zero and count <= 64 {
                for k in 0..count { self._store_elem(view, self.ci(k), fv) }
            } elif not zero {
                let iv_name = f"__fill{self.f.vals.len()}"
                fn emit() -> void { self._store_elem(view, self._ident(iv_name), fv) }
                self.range_loop(self.ci(0), self.ci(count), iv_name, false, init, emit)
            }
        }
        self._declare_list(name, view)
        return true
    }

    #: `[e for v in a..b]` (or `range`) with constant bounds as a stack list filled by a loop.
    fn _local_comp(self, name: str, st: str, init: Node) -> bool {
        let ck: CompKind = init.get("compKind")
        if ck != CompKind.List { _unsupported("a dict, set or generator comprehension") }
        let clauses = init.records("clauses")
        if clauses.len() != 1 { _unsupported("a comprehension with more than one `for`") }
        let clause = clauses[0]
        let conds: list[Node] = clause.get("conditions", [])
        if conds.len() > 0 { _unsupported("a comprehension with an `if` filter") }
        let pat: Node = clause["pattern"]
        if pat.kind != NodeKind.PatBind {
            _unsupported("a comprehension over a destructuring pattern")
        }
        let it: Node = clause["iterable"]
        var lo = -1
        var hi = -1
        var inclusive = false
        if it.kind == NodeKind.Range {
            lo = self._expr(it.require("start"))
            hi = self._expr(it.require("stop"))
            inclusive = it.flag("inclusive")
        } elif it.kind == NodeKind.Call and
            it.require("callee").kind == NodeKind.Ident and
            it.require("callee").text("name") == "range" and
            "range" not in self.unit.fns {
            let args = it.records("args")
            if args.len() == 1 {
                lo = self.ci(0)
                hi = self._arg(args, 0)
            } elif args.len() == 2 {
                lo = self._arg(args, 0)
                hi = self._arg(args, 1)
            } else {
                _unsupported("a comprehension over a stepped range")
            }
        } else {
            _unsupported("a comprehension over something other than a range")
        }
        if self.cur < 0 { return true }
        if not self.f.is_ci(lo) or not self.f.is_ci(hi) {
            _unsupported("a comprehension whose length is not a constant")
        }
        let a = self.f.vals[lo].imm
        let b = self.f.vals[hi].imm + (if inclusive { 1 } else { 0 })
        let count = if b > a { b - a } else { 0 }
        let element = init.require("element")
        var et = if st.starts_with("[") { st[1:] } else { "" }
        if count > LOCAL_LIST_ITEMS { _unsupported(f"a comprehension of {count} items") }
        if count == 0 and et == "" { _unsupported("an empty comprehension without a type") }
        self.stack_bytes += (count + 1) // 2 * 16
        if self.stack_bytes > LOCAL_LIST_BYTES {
            _unsupported("local lists larger than the stack allows")
        }
        let p = self._emit(O_SALLOC, T_PTR, [], count)
        let view = _View(p, self.ci(count), E_F64, -1)
        if et != "" { comp_settle(view, et) }
        let var_name = pat.text("name")
        fn emit() -> void { et = self.comp_store(var_name, a, element, view, et) }
        if count > 0 { self.range_loop(self.ci(a), self.ci(b), var_name, false, init, emit) }
        self._declare_list(name, view)
        return true
    }

    #: One element of a local comprehension: evaluate it for loop variable `var_name` and store it
    #: at its offset from `first`. Returns the element type, fixed by the first element.
    pub fn comp_store(self, var_name: str, first: int, element: Node, view: _View, et: str) -> str {
        let iv = self._ident(var_name)
        let at = if first == 0 { iv } else { self._emit(O_ISUB, T_I64, [iv, self.ci(first)]) }
        let v = self._expr(element)
        if self.cur < 0 { return et }
        var t = et
        if t == "" {
            t = self._concrete(self._st(v))
            comp_settle(view, t)
        }
        self._store_elem(view, at, v)
        return t
    }

    fn _tuple_decl(self, pat: Node, init: Node) -> void {
        let names = pat.child_list("elems")
        var values: list[int] = []
        if init.kind == NodeKind.Call and init.require("callee").kind == NodeKind.Ident {
            let g = self.unit.gpu.get(init.require("callee").text("name"), "")
            if g == "tid2" or g == "tid3" {
                let n = if g == "tid2" { 2 } else { 3 }
                if self.tids.len() < 3 { _unsupported(f"{g}() outside a kernel") }
                for k in 0..n { values.push(self.tids[k]) }
            }
        }
        if init.kind == NodeKind.TupleLit {
            for item in init.child_list("items") { values.push(self._expr(item)) }
        }
        if values.len() == 0 or values.len() != names.len() {
            _unsupported("a destructuring declaration")
        }
        for (k, p) in names.enumerate() {
            if p.kind != NodeKind.PatBind { _unsupported("a nested pattern") }
            self._declare(p.text("name"), self._to(values[k], self._concrete(self._st(values[k]))))
        }
    }

    fn _agg_to(self, a: _Agg, st: str) -> _Agg {
        if a.cls != st { _unsupported(f"a {a.cls} where a {st} is expected") }
        let lay = self.layout(st)
        var comps: list[int] = []
        for (k, c) in a.comps.enumerate() { comps.push(self._to(c, lay.comps[k])) }
        return _Agg(st, comps)
    }

    fn _assign(self, node: Node) -> void {
        let target = node.require("target")
        let compound = node.flag("isCompound")
        if target.kind == NodeKind.Ident {
            let name = target.text("name")
            if name in self.agg_of and name not in self.names {
                var a: any = null
                if compound {
                    a = self._operator(node.op(), self._agg_var(name), node.require("value"))
                } else {
                    a = self._agg(node.require("value"))
                }
                if self.cur < 0 { return }
                self._set_agg_var(name, a)
                return
            }
            let key = self.names.get(name, "")
            if key == "" { _unsupported(f"assignment to `{name}`, which is not a local scalar") }
            let st = self.ref_decl.get(key, self._concrete(self._st(self.env[key])))
            if st.starts_with("&") and compound {
                _unsupported("a compound assignment to an instance")
            }
            var value = -1
            if compound {
                let vn = node.require("value")
                value = self._binop(node.op(), self.env[key], self._expr(vn), self._ir(st))
                let ieee_div = self.ieee and node.op() == OpKind.Div
                if st == "f32" or ieee_div {
                    let tn = target.text("name")
                    let sym = if ieee_div { "" } else { _OP_TEXT.get(node.op(), "") }
                    if not ieee_div and sym == "" {
                        _unsupported("a compound float32 assignment with this operator")
                    }
                    var head = if ieee_div {
                        f" = __jai_ieee_div({tn}, ("
                    } else {
                        f" = {tn} {sym} ("
                    }
                    var tail = if ieee_div { "))" } else { ")" }
                    if st == "f32" {
                        head = " = " + _ROUND_OPEN + head[3:]
                        tail = tail + _ROUND_CLOSE
                    }
                    var eq = target.span.end
                    while eq < vn.span.start and self.home.text[eq] != "=" { eq += 1 }
                    let (_vs, ve) = self._bal_range(eq + 1, vn.span.end)
                    self._edit(target.span.end, eq + 1, 1, head)
                    self._edit(target.span.start, ve, 2, tail)
                }
            } else {
                value = self._expr(node.require("value"))
            }
            if self.cur < 0 { return }
            self.env[key] = self._to(value, st)
            return
        }
        if target.kind == NodeKind.Member {
            self._field_assign(target, node)
            return
        }
        if target.kind != NodeKind.Index {
            _unsupported("an assignment target other than a name or an element")
        }
        let view = self._view(target.require("object"))
        let raw = self._expr(target.require("index"))
        if self._vty(raw) != T_I64 { _unsupported("a non-int index") }
        if compound {
            let index = self._index(view, raw)
            let old = self._load_elem(view, index)
            var value: any = null
            if _is_agg(view.et) {
                value = self._operator(node.op(), old, node.require("value"))
            } else {
                let o: int = old
                value = self._binop(
                    node.op(),
                    o,
                    self._expr(node.require("value")),
                    _elem_ty(view.elem)
                )
            }
            self._store_elem(view, index, value)
        } else {
            var value: any = null
            if _is_agg(view.et) {
                value = self._agg(node.require("value"))
            } else {
                value = self._expr(node.require("value"))
            }
            if self.cur < 0 { return }
            let index = self._index(view, raw)
            self._store_elem(view, index, value)
        }
    }

    #: `obj.f = value`: fields of `self` inside an `init`, or one field of an array element.
    fn _field_assign(self, target: Node, node: Node) -> void {
        let obj = target.require("object")
        let fname = target.text("name")
        if self._ref_type(obj) != "" {
            let v = self._expr(obj)
            if self.cur < 0 { return }
            let st = self._st(v)
            var x = -1
            if node.flag("isCompound") {
                let old = self._ref_field(v, st, fname)
                x = self._binop(node.op(), old, self._expr(node.require("value")), self._vty(old))
            } else {
                x = self._expr(node.require("value"))
            }
            if self.cur < 0 { return }
            self._ref_store(v, st, fname, x)
            return
        }
        if obj.kind == NodeKind.Index {
            let view = self._view(obj.require("object"))
            if not _is_agg(view.et) { _unsupported("a field of a scalar element") }
            let raw = self._expr(obj.require("index"))
            let index = self._index(view, raw)
            let lay = self.layout(view.et)
            let (first, n, fst) = self._field(view.et, fname)
            let base = self._emit(O_IMUL, T_I64, [index, self.ci(view.stride)])
            var parts: list[int] = []
            if _is_agg(fst) {
                let a = self._agg(node.require("value"))
                parts = a.comps
            } else {
                parts = [self._expr(node.require("value"))]
            }
            if node.flag("isCompound") { _unsupported("a compound assignment to an element field") }
            for k in 0..n {
                let at = self._emit(O_IADD, T_I64, [base, self.ci(lay.offs[first + k])])
                self._emit(
                    O_STORE,
                    T_VOID,
                    [view.ptr, at, self._to(parts[k], lay.comps[first + k])],
                    view.elem
                )
            }
            self.f.written.add(view.param)
            return
        }
        if obj.kind != NodeKind.Self or self.in_init == 0 {
            _unsupported("a field assignment outside `init` (compiled value types are immutable)")
        }
        let cls = self.agg_of["self"]
        let (first, _n, fst) = self._field(cls, fname)
        var parts: list[int] = []
        if _is_agg(fst) {
            parts = self._agg_to(self._agg(node.require("value")), fst).comps
        } else {
            var v = self._expr(node.require("value"))
            if node.flag("isCompound") {
                v = self._binop(node.op(), self._agg_var("self").comps[first], v, self._ir(fst))
            }
            parts = [v]
        }
        if self.cur < 0 { return }
        self._set_agg_var("self", _Agg(fst, parts), first)
    }

    #: The field `name` of aggregate type `st`: first component, component count, type.
    fn _field(self, st: str, name: str) -> tuple[int, int, str] {
        let lay = self.layout(st)
        for (fname, first, fst) in lay.fields {
            if fname == name { return (first, self._width_of(fst), fst) }
        }
        _unsupported(f"`{self._cls(st).name}` has no field `{name}`")
        return (0, 0, "")
    }

    fn _index(self, view: _View, raw: int) -> int {
        if self._st(raw).starts_with("&") { _unsupported("an instance used as an index") }
        let id = self._emit(O_INDEX, T_I64, [raw, view.count])
        if view.elem == E_B8 and id >= 0 and self.f.vals[id].op == O_INDEX {
            self.f.vals[id].elem = E_B8
        }
        return id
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
        let test = self._null_test(node.require("cond"))
        let saved = self.env.copy()
        let saved_names = self.names.copy()
        self.cur = t
        if test is not null {
            let (tn, on_null) = test ?? (throw ValueError("tier: test"))
            if not on_null { self._narrow(tn) }
        }
        self._body(node.child("thenBranch"))
        self._edge(join)
        self.env = saved.copy()
        self.names = saved_names
        self.cur = e
        if test is not null {
            let (tn, on_null) = test ?? (throw ValueError("tier: test"))
            if on_null { self._narrow(tn) }
        }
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
        inclusive: bool,
        emit: (fn() -> void)? = null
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
            let p = self._mark(f.add_param(header, self._vty(v)), self._concrete(self._st(v)))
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
        if emit is not null {
            let run = emit ?? (throw ValueError("tier: emit"))
            run()
        } else {
            self._block_or_stmt(body)
        }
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
            self._stmt_list(node.child_list("stmts"))
        } else {
            self._stmt(node)
        }
    }

    fn _for(self, node: Node) -> void {
        if self.fast and not self.kernel and self._gemm(node, null) { return }
        self._for_plain(node)
    }

    fn _for_plain(self, node: Node) -> void {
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
        } elif iterable.kind == NodeKind.Ident and
            iterable.text("name") in self.lnames and
            self.views[self.lnames[iterable.text("name")]].et.starts_with("&") {
            let view = self.views[self.lnames[iterable.text("name")]]
            let body = node.require("body")
            let iv = f"#it{self.counter}"
            self.counter += 1
            fn each() -> void {
                let item = self._load_elem(view, self.env[self.names[iv]])
                if item is _Agg {
                    self._declare_agg(name, item)
                } else {
                    let x: int = item
                    self._declare(name, x)
                }
                self._block_or_stmt(body)
            }
            self.range_loop(self.ci(0), view.count, iv, false, body, each)
            return
        } else {
            _unsupported("a for loop over something other than a range")
        }
        if self.cur < 0 { return }
        if self._vty(start) != T_I64 or self._vty(stop) != T_I64 {
            _unsupported("a range over non-ints")
        }
        self.range_loop(start, stop, name, inclusive, node.require("body"), null)
    }

    fn _terms(self, terms: list[Term], conds: list[int]) -> int {
        var acc = self.ci(0)
        for t in terms {
            var p = self.ci(1)
            for leaf in t.factors {
                let v = self._expr(leaf)
                if self._vty(v) != T_I64 { return -1 }
                if not self.f.is_ci(v) {
                    conds.push(self._emit(O_ICMP, T_BOOL, [v, self.ci(-(1 << 24))], C_GT))
                    conds.push(self._emit(O_ICMP, T_BOOL, [v, self.ci(1 << 24)], C_LT))
                }
                p = self._fold2(O_IMUL, p, v)
            }
            acc = self._fold2(if t.sign < 0 { O_ISUB } else { O_IADD }, acc, p)
        }
        return acc
    }

    fn _fold2(self, op: int, x: int, y: int) -> int {
        if self.f.is_ci(x) and self.f.is_ci(y) {
            let a = self.f.vals[x].imm
            let b = self.f.vals[y].imm
            if op == O_IMUL { return self.ci(a *% b) }
            if op == O_IADD { return self.ci(a +% b) }
            return self.ci(a -% b)
        }
        if op == O_IMUL and self.f.is_ci(x) and self.f.vals[x].imm == 1 { return y }
        if op == O_IADD and self.f.is_ci(x) and self.f.vals[x].imm == 0 { return y }
        return self._emit(op, T_I64, [x, y])
    }

    fn _within(self, v: int, lo: int, hi: int, conds: list[int]) -> void {
        conds.push(self._emit(O_ICMP, T_BOOL, [v, self.ci(lo)], C_GE))
        conds.push(self._emit(O_ICMP, T_BOOL, [v, self.ci(hi)], C_LE))
    }

    #: The largest index `base + c1 * (d1 - 1) + c2 * (d2 - 1)` must be below the length.
    fn _fits(
        self,
        base: int,
        c1: int,
        d1: int,
        c2: int,
        d2: int,
        count: int,
        conds: list[int]
    ) -> void {
        let one = self.ci(1)
        let x = self._fold2(O_IMUL, c1, self._fold2(O_ISUB, d1, one))
        let y = self._fold2(O_IMUL, c2, self._fold2(O_ISUB, d2, one))
        let top = self._fold2(O_IADD, self._fold2(O_IADD, base, x), y)
        conds.push(self._emit(O_ICMP, T_BOOL, [top, count], C_LT))
    }

    #: Lower a recognised matrix-multiply nest as a guarded call to the SME kernel, with the
    #: loops themselves as the path taken when a guard fails or the kernel declines. With
    #: `zero`, a loop clearing exactly C right before an accumulating nest folds into a store.
    fn _gemm(self, node: Node, zero: Node?) -> bool {
        var lists: set[str] = set()
        for name in self.lnames.keys() { lists.add(name) }
        let found = match_gemm(node, lists)
        if found is null { return false }
        let g = found ?? (throw ValueError("tier: gemm"))
        var cleared: list[Term] = []
        if zero is not null {
            if g.mode != G_ACC { return false }
            let z = match_zero(zero ?? (throw ValueError("tier: zero")), g.c.list)
            if z is null { return false }
            cleared = z ?? []
            g.mode = G_SET
        }
        let va = self.views[self.lnames[g.a.list]]
        let vb = self.views[self.lnames[g.b.list]]
        let vc = self.views[self.lnames[g.c.list]]
        let elem = vc.elem
        if elem != E_F64 and elem != E_F32 { return false }
        let neon = elem == E_F64
        if not _SME and not neon { return false }
        for v in [va, vb, vc] {
            if v.elem != elem or v.stride != 1 or _is_agg(v.et) { return false }
        }
        if g.acc is not null {
            let decl = g.acc ?? (throw ValueError("tier: acc"))
            var te = decl.type_field("declaredType")
            if te is null { te = decl.require("pattern").type_field("type") }
            var st = self.tt(te)
            if st == "" and te is null and decl.require("init").kind == NodeKind.FloatLit {
                st = "f64"
            }
            if st != (if elem == E_F32 { "f32" } else { "f64" }) { return false }
        }
        var conds: list[int] = []
        let m = self._terms(g.stops[g.i], conds)
        let n = self._terms(g.stops[g.j], conds)
        let k = self._terms(g.stops[g.k], conds)
        let a_off = self._terms(g.a.coef(""), conds)
        let a_si = self._terms(g.a.coef(g.i), conds)
        let a_sk = self._terms(g.a.coef(g.k), conds)
        let b_off = self._terms(g.b.coef(""), conds)
        let b_sk = self._terms(g.b.coef(g.k), conds)
        let b_sj = self._terms(g.b.coef(g.j), conds)
        let c_off = self._terms(g.c.coef(""), conds)
        let c_si = self._terms(g.c.coef(g.i), conds)
        for x in [m, n, k, a_off, a_si, a_sk, b_off, b_sk, b_sj, c_off, c_si] {
            if x < 0 { return false }
        }
        for d in [m, n, k] { self._within(d, 1, 1 << 20, conds) }
        for s in [a_si, a_sk, b_sk, b_sj, c_si] { self._within(s, 0, 1 << 26, conds) }
        for o in [a_off, b_off, c_off] { self._within(o, 0, 1 << 40, conds) }
        conds.push(self._emit(O_ICMP, T_BOOL, [c_si, n], C_GE))
        if zero is not null {
            let e = self._terms(cleared, conds)
            if e < 0 { return false }
            conds.push(self._emit(O_ICMP, T_BOOL, [e, self._fold2(O_IMUL, m, n)], C_EQ))
            conds.push(self._emit(O_ICMP, T_BOOL, [c_si, n], C_EQ))
            conds.push(self._emit(O_ICMP, T_BOOL, [c_off, self.ci(0)], C_EQ))
        }
        self._fits(a_off, a_si, m, a_sk, k, va.count, conds)
        self._fits(b_off, b_sk, k, b_sj, n, vb.count, conds)
        self._fits(c_off, c_si, m, self.ci(1), n, vc.count, conds)
        let work = self._fold2(O_IMUL, self._fold2(O_IMUL, m, n), k)
        let sme_min = _env_int("JAITHON_TIER_SME_MIN", SME_MIN_WORK)
        let neon_min = _env_int("JAITHON_TIER_NEON_MIN", NEON_MIN_WORK)
        let big = self._emit(O_ICMP, T_BOOL, [work, self.ci(sme_min)], C_GE)
        var neon_conds: list[int] = []
        if neon {
            neon_conds.push(self._emit(O_ICMP, T_BOOL, [work, self.ci(neon_min)], C_GE))
            let unit_b = self._emit(O_ICMP, T_BOOL, [b_sj, self.ci(1)], C_EQ)
            let small_b = self._emit(
                O_ICMP,
                T_BOOL,
                [self._fold2(O_IMUL, n, k), self.ci(G_NEON_PACK)],
                C_LE
            )
            neon_conds.push(self._emit(O_IOR, T_BOOL, [unit_b, small_b]))
        }
        if not _SME { conds.extend(neon_conds) }
        if not neon { conds.push(big) }
        let join = self._new_join()
        let fallback = self.f.new_block()
        self._guard_chain(conds, fallback)
        let args = [
            va.ptr,
            a_off,
            a_si,
            a_sk,
            vb.ptr,
            b_off,
            b_sk,
            b_sj,
            vc.ptr,
            c_off,
            c_si,
            m,
            n,
            k,
        ]
        let imm = (if elem == E_F32 { 1 } else { 0 }) | g.mode << 1
        self.f.calls = true
        self.f.written.add(vc.param)
        if _SME and neon {
            let on_sme = self.f.new_block()
            let on_neon = self.f.new_block()
            self._branch(big, on_sme, on_neon)
            self.cur = on_sme
            self._gemm_call(args, imm, join, fallback)
            self.cur = on_neon
            self._guard_chain(neon_conds, fallback)
            self._gemm_call(args, imm | G_NEON, join, fallback)
        } else {
            self._gemm_call(args, if _SME { imm } else { imm | G_NEON }, join, fallback)
        }
        self.cur = fallback
        if zero is not null { self._for_plain(zero ?? (throw ValueError("tier: zero"))) }
        if self.cur >= 0 { self._for_plain(node) }
        self._edge(join)
        self._seal(join)
        return true
    }

    #: Branch to `fallback` unless every condition in `conds` holds.
    fn _guard_chain(self, conds: list[int], fallback: int) -> void {
        for c in conds {
            let next = self.f.new_block()
            let src = self.cur
            self._branch(c, next, fallback)
            self.f.blocks[src].hint = 1
            self.cur = next
        }
    }

    #: Call the gemm kernel `imm`; on success continue at `join`, when it declines at `fallback`.
    fn _gemm_call(self, args: list[int], imm: int, join: _Join, fallback: int) -> void {
        let status = self._emit(O_GEMM, T_I64, args, imm)
        let ok = self._emit(O_ICMP, T_BOOL, [status, self.ci(0)], C_EQ)
        let done = self.f.new_block()
        self._branch(ok, done, fallback)
        self.cur = done
        self._edge(join)
    }

    #: A counted loop of `name` over `start..stop`, its body a statement or a callback.
    pub fn range_loop(
        self,
        start: int,
        stop: int,
        name: str,
        inclusive: bool,
        body: Node?,
        emit: (fn() -> void)?
    ) -> void {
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
        self._loop_body(
            body ?? (throw ValueError("tier: body")),
            exit,
            null,
            false,
            start,
            stop,
            name,
            inclusive,
            emit
        )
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
            self._call_any(node)
            return
        }
        self._expr(node)
    }

    fn _expr(self, node: Node) -> int {
        let before = self.f.vals.len()
        let r = self._expr0(node)
        if r < 0 or not self._recording() { return r }
        self.origin[r] = node
        let kind = node.kind
        let x = self.f.vals[r]
        if self.ieee and kind == NodeKind.Binary {
            let op = node.op()
            let is_div = op == OpKind.Div and self._vty(r) == T_F64
            let is_cmp = op in _IEEE_NAMES and op != OpKind.Div and r >= before and x.op == O_FCMP
            if is_div or is_cmp { self._helper_binary(node, _IEEE_NAMES[op]) }
        }
        if r >= before and x.op == O_FRND and self.sty.get(r, "") == "f32" {
            self._wrap_round(node)
        }
        if kind == NodeKind.Ident and self.names.get(node.text("name"), "") in self.f32_keys {
            self._wrap_round(node)
        }
        return r
    }

    fn _expr0(self, node: Node) -> int {
        let kind = node.kind
        if kind == NodeKind.IntLit { return self.ci(node.number("intLit")) }
        if kind == NodeKind.FloatLit {
            let value: float = node.get("floatLit")
            return self.cf(value)
        }
        if kind == NodeKind.BoolLit { return self.cb(node.flag("boolLit")) }
        if kind == NodeKind.Ident { return self._ident(node.text("name")) }
        if kind == NodeKind.Self and "self" in self.names { return self._ident("self") }
        if kind == NodeKind.NullLit {
            return self._mark(self._emit(O_COPY, T_I64, [self.ci(0)]), "&?")
        }
        if kind == NodeKind.Binary {
            let bop = node.op()
            let l = node.require("left")
            let r = node.require("right")
            let is_eq = bop == OpKind.Eq or
                bop == OpKind.Ne or
                bop == OpKind.Is or
                bop == OpKind.IsNot
            if is_eq and (l.kind == NodeKind.NullLit or r.kind == NodeKind.NullLit) {
                return self._null_compare(node)
            }
            if (bop == OpKind.In or bop == OpKind.NotIn) and
                r.kind == NodeKind.Ident and
                r.text("name") in self.dicts {
                let has = self._dict_has(self.dicts[r.text("name")], l)
                return if bop == OpKind.In { has } else { self._emit(O_NOT, T_BOOL, [has]) }
            }
            if bop == OpKind.Is or bop == OpKind.IsNot {
                if self._ref_type(l) != "" or self._ref_type(r) != "" {
                    let a = self._expr(l)
                    let b = self._expr(r)
                    return self._icmp(a, b, if bop == OpKind.Is { C_EQ } else { C_NE })
                }
            }
        }
        if kind == NodeKind.Cast {
            if rounded_arg(node) is not null { return self._expr(node.require("operand")) }
            let inner = self._expr(node.require("operand"))
            if inner >= 0 and self._st(inner).starts_with("&") {
                let rst = self._ref_st(node.type_field("target"))
                if rst == "" { _unsupported("a cast of an instance") }
                return self._to(inner, rst)
            }
            let st = self.tt(node.type_field("target"))
            if st != "" and not _is_agg(st) and not st.starts_with("[") {
                return self._to(inner, st)
            }
            let ty = self._ty(node)
            if ty == T_F64 and self._vty(inner) == T_I64 { return self._i2f(inner) }
            if ty == self._vty(inner) { return inner }
            _unsupported("a cast the tier does not compile")
        }
        if kind == NodeKind.Unary {
            if self._agg_type(node.require("operand")) != "" {
                return self._scalar(self._agg_unary(node))
            }
            return self._unary(node)
        }
        if kind == NodeKind.Binary {
            if self._agg_type(node.require("left")) != "" or
                self._agg_type(node.require("right")) != "" {
                return self._scalar(
                    self._operator(
                        node.op(),
                        self._agg_or_expr(node.require("left")),
                        node.require("right")
                    )
                )
            }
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
            return self._scalar(self._load_elem(view, self._index(view, raw)))
        }
        if kind == NodeKind.Member {
            let mo = node.require("object")
            if mo.kind == NodeKind.Ident and
                mo.text("name") in self.unit.const_mods and
                mo.text("name") not in self.names {
                let cn = node.text("name")
                let loader = CONST_LOADER[0]
                let found: Unit? = loader(self.unit, self.unit.const_mods[mo.text("name")], cn)
                if found is null { _unsupported(f"`{mo.text("name")}.{cn}` is not a constant") }
                let mu = found ?? (throw ValueError("tier: unit"))
                if cn not in mu.consts {
                    _unsupported(f"`{mo.text("name")}.{cn}` is not a constant")
                }
                return self._const_in(mu, mu.consts[cn], cn)
            }
            return self._scalar(self._member(node))
        }
        if kind == NodeKind.Call {
            let r = self._call_any(node)
            if r is null { _unsupported("a void call used as a value") }
            return self._scalar(r)
        }
        _unsupported(f"expression {kind}")
        return -1
    }

    fn _scalar(self, v: any) -> int {
        if v is _Agg { _unsupported("an aggregate where a scalar is expected") }
        let x: int = v
        return x
    }

    fn _agg_or_expr(self, node: Node) -> any {
        if self._agg_type(node) != "" { return self._agg(node) }
        return self._expr(node)
    }

    #: The aggregate `node` evaluates to.
    fn _agg(self, node: Node) -> _Agg {
        let kind = node.kind
        var r: any = null
        if kind == NodeKind.Cast and self._agg_type(node.require("operand")) != "" {
            return self._agg(node.require("operand"))
        }
        if kind == NodeKind.Self {
            if "self" not in self.agg_of { _unsupported("`self` outside a value-type method") }
            return self._agg_var("self")
        } elif kind == NodeKind.Ident {
            let name = node.text("name")
            if name in self.agg_of and name not in self.names { return self._agg_var(name) }
            _unsupported(f"`{name}` is not an aggregate the tier can see")
        } elif kind == NodeKind.Member {
            r = self._member(node)
        } elif kind == NodeKind.Index {
            let view = self._view(node.require("object"))
            let raw = self._expr(node.require("index"))
            r = self._load_elem(view, self._index(view, raw))
        } elif kind == NodeKind.Call {
            r = self._call_any(node)
        } elif kind == NodeKind.Binary {
            r = self._operator(
                node.op(),
                self._agg_or_expr(node.require("left")),
                node.require("right")
            )
        } elif kind == NodeKind.Unary {
            r = self._agg_unary(node)
        } elif kind == NodeKind.Ternary or kind == NodeKind.IfExpr or kind == NodeKind.If {
            r = self._agg_select(node)
        } else {
            _unsupported(f"an aggregate expression {kind}")
        }
        if r is _Agg {
            let a: _Agg = r
            return a
        }
        if self.cur < 0 { return _Agg("", []) }
        _unsupported("a scalar where an aggregate is expected")
        return _Agg("", [])
    }

    fn _member(self, node: Node) -> any {
        let obj = node.require("object")
        let fname = node.text("name")
        if self._ref_type(obj) != "" {
            let v = self._expr(obj)
            if self.cur < 0 { return null }
            return self._ref_field(v, self._st(v), fname)
        }
        if self._agg_type(obj) == "" { _unsupported(f"member `{fname}` of a non-aggregate") }
        let a = self._agg(obj)
        if self.cur < 0 { return null }
        let (first, n, fst) = self._field(a.cls, fname)
        if _is_agg(fst) { return _Agg(fst, a.comps[first:first + n]) }
        return a.comps[first]
    }

    fn _agg_unary(self, node: Node) -> any {
        let a = self._agg(node.require("operand"))
        if node.op() == OpKind.Neg { return self._method(a, "__neg__", [], node) }
        if node.op() == OpKind.Pos { return a }
        _unsupported(f"unary {node.op()} on an aggregate")
        return null
    }

    #: `left op right` where an operand is an aggregate, through the class's operator method.
    fn _operator(self, op: OpKind, left: any, right_node: Node) -> any {
        var name = ""
        if op == OpKind.Add { name = "__add__" }
        if op == OpKind.Sub { name = "__sub__" }
        if op == OpKind.Mul { name = "__mul__" }
        if op == OpKind.Div { name = "__div__" }
        if op == OpKind.Eq or op == OpKind.Ne { name = "__eq__" }
        if name == "" { _unsupported(f"operator {op} on an aggregate") }
        var r: any = null
        if left is _Agg {
            r = self._method(left, name, [right_node], right_node)
        } else {
            let a = self._agg(right_node)
            if name != "__mul__" { _unsupported(f"a scalar on the left of {op}") }
            r = self._method_values(a, "__rmul__", [left])
        }
        if op == OpKind.Ne { return self._emit(O_NOT, T_BOOL, [self._scalar(r)]) }
        return r
    }

    fn _unary(self, node: Node) -> int {
        let op = node.op()
        let operand = self._expr(node.require("operand"))
        let ty = self._vty(operand)
        let st = self._st(operand)
        if st.starts_with("&") { _unsupported(f"unary {node.op()} on an instance") }
        if op == OpKind.Pos { return operand }
        if op == OpKind.Neg {
            if ty == T_F64 {
                return self._mark(self._emit(O_FNEG, T_F64, [operand]), if st == "f32" {
                    st
                } else {
                    "f64"
                })
            }
            if ty != T_I64 { _unsupported("negation of a non-number") }
            if _is_sized(st) { return self._wrap(self._emit(O_INEG, T_I64, [operand]), st) }
            if self.kernel and st == "ilit" {
                return self._to(self._emit(O_INEG, T_I64, [operand]), "i32")
            }
            return self._emit(O_NEGO, T_I64, [operand])
        }
        if op == OpKind.Not {
            if ty != T_BOOL { _unsupported("`not` on a non-bool") }
            return self._emit(O_NOT, T_BOOL, [operand])
        }
        if op == OpKind.Bnot {
            if ty != T_I64 { _unsupported("`~` on a non-int") }
            let r = self._emit(O_IXOR, T_I64, [operand, self.ci(-1)])
            if _is_sized(st) { return self._wrap(r, st) }
            return r
        }
        _unsupported(f"unary {op}")
        return -1
    }

    fn _ident(self, name: str) -> int {
        let key = self.names.get(name, "")
        if key != "" { return self.env[key] }
        if name in self.unit.consts {
            let home: Unit = self.unit.const_home.get(name, self.unit)
            return self._const_in(home, self.unit.consts[name], name)
        }
        _unsupported(f"unknown name `{name}`")
        return -1
    }

    #: Constant `name` of `home` with initializer `init`, folded to a literal.
    fn _const_in(self, home: Unit, init: Node, name: str) -> int {
        let saved_env = self.env
        let saved_names = self.names
        let saved_unit = self.unit
        let saved_ctx = self.ctx
        self.env = {}
        self.names = {}
        self.unit = home
        self.ctx = home.ctx
        self.quiet += 1
        var v = self._expr(init)
        let declared = if name in home.const_types {
            self.tt(home.const_types[name], home)
        } else {
            ""
        }
        self.quiet -= 1
        self.env = saved_env
        self.names = saved_names
        self.unit = saved_unit
        self.ctx = saved_ctx
        var x = self.f.vals[v]
        if x.op == O_CI and declared == "f64" { v = self.cf(float(x.imm)) }
        x = self.f.vals[v]
        if x.op != O_CI and x.op != O_CF { _unsupported(f"constant `{name}` is not a literal") }
        return v
    }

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
            let tv = self._coerce(
                self._branch_value(then_node ?? (throw ValueError("tier: then"))),
                want
            )
            if self.cur >= 0 {
                self.env[key] = tv
                self._edge(join)
            }
            self.cur = e
            let ev = self._coerce(
                self._branch_value(else_node ?? (throw ValueError("tier: else"))),
                want
            )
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

    #: A conditional whose value is an aggregate: one join parameter per component.
    fn _agg_select(self, node: Node) -> _Agg {
        let cls = self._agg_type(node)
        if not _is_agg(cls) { _unsupported("a conditional aggregate of unknown type") }
        let width = self.layout(cls).comps.len()
        let then_node = if node.kind == NodeKind.Ternary {
            node.child("thenExpr")
        } else {
            node.child("thenBranch")
        }
        let else_node = if node.kind == NodeKind.Ternary {
            node.child("elseExpr")
        } else {
            node.child("elseBranch")
        }
        let join = self._new_join()
        let t = self.f.new_block()
        let e = self.f.new_block()
        var keys: list[str] = []
        for k in 0..width { keys.push(f"#asel{self.counter}.{k}") }
        self.counter += 1
        self._cond(node.require("cond"), t, e)
        for (blk, branch) in [(t, then_node), (e, else_node)] {
            self.cur = blk
            let a = self._agg_to(
                self._agg(self._branch_node(branch ?? (throw ValueError("tier: branch")))),
                cls
            )
            if self.cur >= 0 {
                for (k, key) in keys.enumerate() { self.env[key] = a.comps[k] }
                self._edge(join)
            }
        }
        for key in keys { join.keys.push(key) }
        self._seal(join)
        if self.cur < 0 { return _Agg("", []) }
        var comps: list[int] = []
        for key in keys {
            comps.push(self.env[key])
            self.env.remove(key)
        }
        return _Agg(cls, comps)
    }

    #: The value expression of an if-expression branch: an expression, a block holding one,
    #: or a nested `if` with both branches.
    fn _branch_node(self, node: Node) -> Node {
        if node.kind != NodeKind.Block { return node }
        let stmts = node.child_list("stmts")
        if stmts.len() == 1 and
            stmts[0].kind == NodeKind.If and
            stmts[0].child("elseBranch") is not null {
            return stmts[0]
        }
        if stmts.len() != 1 or stmts[0].kind != NodeKind.ExprStmt {
            _unsupported("an if-expression branch with statements")
        }
        return stmts[0].require("expr")
    }

    fn _branch_value(self, node: Node) -> int {
        let n = self._branch_node(node)
        if n.kind == NodeKind.If { return self._select_expr(n) }
        return self._expr(n)
    }

    fn _chain(self, node: Node) -> int {
        let operands = node.child_list("operands")
        let ops: list[OpKind] = node.get("ops")
        var prev = self._expr(operands[0])
        var acc = -1
        for (k, op) in ops.enumerate() {
            let nxt = self._expr(operands[k + 1])
            let c = self._binop(op, prev, nxt, T_BOOL)
            if self.ieee and self.f.vals[c].op == O_FCMP and op != OpKind.Eq and op != OpKind.Ne {
                _unsupported("a float comparison chain in an @ieee function")
            }
            acc = if acc < 0 { c } else { self._emit(O_IAND, T_BOOL, [acc, c]) }
            prev = nxt
        }
        return acc
    }

    fn _binop(self, op: OpKind, left: int, right: int, want: int) -> int {
        let ls = self._st(left)
        let rs = self._st(right)
        if ls.starts_with("&") or rs.starts_with("&") {
            _unsupported(f"operator {op} on an instance")
        }
        let plain = ls == "f64" or ls == "i64" or ls == "flit" or ls == "ilit" or ls == "bool"
        let plain_r = rs == "f64" or rs == "i64" or rs == "flit" or rs == "ilit" or rs == "bool"
        if not self.kernel and plain and plain_r { return self._binop64(op, left, right, want) }
        let is_cmp = op == OpKind.Lt or
            op == OpKind.Le or
            op == OpKind.Gt or
            op == OpKind.Ge or
            op == OpKind.Eq or
            op == OpKind.Ne
        let ct = self._common(ls, rs)
        if is_cmp {
            let a = self._to(left, ct)
            let b = self._to(right, ct)
            let c = _cond(op)
            if _is_float(ct) {
                if not self.kernel and c != C_EQ and c != C_NE { self._nan_check(a, b, c) }
                return self._emit(O_FCMP, T_BOOL, [a, b], c)
            }
            if ct == "u64" and c != C_EQ and c != C_NE { _unsupported("an ordered u64 comparison") }
            return self._emit(O_ICMP, T_BOOL, [a, b], c)
        }
        if ct == "bool" { return self._binop64(op, left, right, want) }
        if op == OpKind.Div and not _is_float(ct) {
            if self.kernel { return self._f32_op(op, left, right) }
            return self._binop64(op, self._to(left, "i64"), self._to(right, "i64"), want)
        }
        if ct == "f32" { return self._f32_op(op, left, right) }
        if ct == "f64" {
            return self._binop64(op, self._to(left, "f64"), self._to(right, "f64"), want)
        }
        if ct == "i64" {
            return self._binop64(op, self._to(left, "i64"), self._to(right, "i64"), want)
        }
        return self._sized_op(op, left, right, ct)
    }

    fn _binop64(self, op: OpKind, left: int, right: int, want: int) -> int {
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
                if lt != T_F64 and lt != T_I64 or rt != T_F64 and rt != T_I64 {
                    _unsupported("a mixed comparison")
                }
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
                if not self.ieee {
                    let z = self._emit(O_ICMP, T_BOOL, [right, self.ci(0)], C_EQ)
                    self._emit(O_UCHK, T_VOID, [z], S_DIV0)
                }
                return self._emit(O_FDIV, T_F64, [self._i2f(left), self._i2f(right)])
            }
            return self._fdiv(self._as_f(left), self._as_f(right))
        }
        if lt == T_F64 or rt == T_F64 or want == T_F64 {
            let a = self._as_f(left)
            let b = self._as_f(right)
            let fast = if self.fast { 1 } else { 0 }
            if op == OpKind.Add { return self._emit(O_FADD, T_F64, [a, b], fast) }
            if op == OpKind.Sub { return self._emit(O_FSUB, T_F64, [a, b], fast) }
            if op == OpKind.Mul { return self._emit(O_FMUL, T_F64, [a, b], fast) }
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
        if op == OpKind.Shl or op == OpKind.Shr {
            return self._shift(op == OpKind.Shl, left, right)
        }
        if op == OpKind.Pow { return self._ipow(left, right) }
        _unsupported(f"int operator {op}")
        return -1
    }

    fn _nan_check(self, a: int, b: int, code: int) -> void {
        if self.ieee { return }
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
        if self.ieee { return self._emit(O_FDIV, T_F64, [a, b]) }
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
        if ev.op != O_CI or ev.imm < 0 or ev.imm > 8 {
            _unsupported("int `**` with a non-constant exponent")
        }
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
        let r = self._call_any(node)
        if r is null { return -1 }
        return self._scalar(r)
    }

    #: A call: an int value, an aggregate, or null for a void call.
    fn _call_any(self, node: Node) -> any {
        let callee = node.require("callee")
        let args = node.records("args")
        for a in args {
            if a.get("spread", false) { _unsupported("a spread argument") }
        }
        if callee.kind == NodeKind.Member {
            let obj = callee.require("object")
            let mname = callee.text("name")
            if self._ref_type(obj) != "" {
                let v = self._expr(obj)
                if self.cur < 0 { return null }
                return self._ref_call(v, self._st(v), mname, args)
            }
            if obj.kind == NodeKind.Ident {
                let oname = obj.text("name")
                if oname in self.dicts { return self._dict_call(self.dicts[oname], mname, args) }
                if oname in self.unit.math_mods and oname not in self.names {
                    return self._math_call(mname, args, callee)
                }
                if oname == "__prim__" and mname == "f32_round" and args.len() == 1 {
                    let inner = rounded_arg(node)
                    if inner is not null {
                        return self._to(
                            self._expr(inner ?? (throw ValueError("tier: inner"))),
                            "f32"
                        )
                    }
                    return self._to(self._float_of(self._arg(args, 0)), "f32")
                }
                if oname in self.lnames and mname == "len" and args.len() == 0 {
                    return self._view(obj).count
                }
                if oname in self.unit.user_mods and
                    oname not in self.names and
                    oname not in self.agg_of {
                    let mu: Unit = self.unit.user_mods[oname]
                    if mname not in mu.fns {
                        _unsupported(f"`{oname}` has no compiled function `{mname}`")
                    }
                    return self._user_call_in(mu, mname, args)
                }
                if oname in self.unit.classes and
                    oname not in self.names and
                    oname not in self.agg_of {
                    let ci = self.unit.classes[oname]
                    if mname not in ci.methods {
                        _unsupported(f"`{oname}` has no method `{mname}`")
                    }
                    return self._inline_decl(
                        ci.methods[mname],
                        ci.owner,
                        f"{oname}.{mname}",
                        null,
                        args,
                        false
                    )
                }
            }
            if self._agg_type(obj) == "" { _unsupported("a method call on a non-aggregate") }
            let a = self._agg(obj)
            if self.cur < 0 { return null }
            return self._method(a, mname, [], node)
        }
        if callee.kind != NodeKind.Ident { _unsupported("an indirect call") }
        let name = callee.text("name")
        if name in self.names or name in self.lnames or name in self.agg_of {
            _unsupported("a call through a local")
        }
        if name.starts_with("__jai_ieee_") { return self._ieee_call(name, args, node) }
        if name == "__jai_fabs" { return self._math("fabs", args) }
        if self.ieee and
            (name == "min" or name == "max") and
            name not in self.unit.fns and
            name not in self.unit.math {
            let r = self._builtin(name, args)
            if self._vty(r) == T_F64 {
                self._edit(callee.span.start, callee.span.end, 1, f"__jai_ieee_{name}")
            }
            return r
        }
        if name in self.unit.classes { return self._construct(self.unit.classes[name], args) }
        if name in self.unit.gpu { return self._gpu(self.unit.gpu[name], args) }
        if name in self.unit.math { return self._math_call(self.unit.math[name], args, callee) }
        if name in self.unit.fns { return self._user_call(name, args) }
        if name in self.unit.imported {
            let (owner, real) = self.unit.imported[name]
            let ou: Unit = owner
            if ou.lib == "" { return self._user_call_in(ou, real, args) }
            return self._inline_decl(ou.fns[real].decl, ou, real, null, args, false)
        }
        for a in args {
            if a.get("name", null) is not null { _unsupported("a keyword argument") }
        }
        return self._builtin(name, args)
    }

    fn _math_call(self, name: str, args: list[dict[str, any]], callee: Node) -> any {
        let r = self._math(name, args)
        if self.ieee and name == "sqrt" {
            self._edit(callee.span.start, callee.span.end, 1, "__jai_ieee_sqrt")
        }
        if name == "fabs" and not self.kernel {
            self._edit(callee.span.start, callee.span.end, 1, "__jai_fabs")
        }
        return r
    }

    fn _ieee_call(self, name: str, args: list[dict[str, any]], node: Node) -> any {
        let saved = self.ieee
        self.ieee = true
        var r = -1
        if name in IEEE_OPS {
            if args.len() != 2 { _unsupported(f"`{name}` with {args.len()} arguments") }
            r = self._binop(IEEE_OPS[name], self._arg(args, 0), self._arg(args, 1), self._ty(node))
        } elif name == "__jai_ieee_min" or name == "__jai_ieee_max" {
            r = self._builtin(name[11:], args)
        } elif name == "__jai_ieee_sqrt" {
            let m: any = self._math("sqrt", args)
            r = m
        } else {
            _unsupported(f"call to `{name}`")
        }
        self.ieee = saved
        return r
    }

    fn _arg(self, args: list[dict[str, any]], k: int) -> int {
        let v = self._expr(arg_value(args[k]) ?? (throw ValueError("tier: argument")))
        if v >= 0 and self._st(v).starts_with("&") {
            _unsupported("an instance passed where a scalar is expected")
        }
        return v
    }

    fn _construct(self, ci: ClassInfo, args: list[dict[str, any]]) -> _Agg {
        let st = "@" + class_key(ci)
        let lay = self.layout(st)
        var comps: list[int] = []
        for c in lay.comps {
            comps.push(self._to(if _is_float(c) { self.cf(0.0) } else { self.ci(0) }, c))
        }
        let blank = _Agg(st, comps)
        if "init" not in ci.methods { return blank }
        let r = self._inline_decl(
            ci.methods["init"],
            ci.owner,
            f"{ci.name}.init",
            blank,
            args,
            true
        )
        let a: _Agg = r
        return a
    }

    #: Method `name` of aggregate `a`, with argument nodes `arg_nodes` (or `node`'s own arguments).
    fn _method(self, a: _Agg, name: str, arg_nodes: list[Node], node: Node) -> any {
        let ci = self._cls(a.cls)
        if name not in ci.methods { _unsupported(f"`{ci.name}` has no method `{name}`") }
        var args: list[dict[str, any]] = []
        if arg_nodes.len() > 0 {
            for n in arg_nodes { args.push({"value": n}) }
        } elif node.kind == NodeKind.Call {
            args = node.records("args")
        }
        return self._inline_decl(ci.methods[name], ci.owner, f"{ci.name}.{name}", a, args, false)
    }

    fn _method_values(self, a: _Agg, name: str, values: list[int]) -> any {
        let ci = self._cls(a.cls)
        if name not in ci.methods { _unsupported(f"`{ci.name}` has no method `{name}`") }
        return self._inline_decl(
            ci.methods[name],
            ci.owner,
            f"{ci.name}.{name}",
            a,
            [],
            false,
            values
        )
    }

    #: Inline `decl` from `owner` with receiver `recv` and call arguments `args` (or values
    #: already computed). For an `init`, returns the receiver's final fields as an aggregate.
    fn _inline_decl(
        self,
        decl: Node,
        owner: Unit,
        name: str,
        recv: _Agg?,
        args: list[dict[str, any]],
        is_init: bool,
        values: list[int] = [],
        recv_ref: int = -1,
        recv_st: str = ""
    ) -> any {
        if name in self.inlining { _unsupported(f"recursion through `{name}`") }
        var params: list[dict[str, any]] = []
        for record in decl.records("params") {
            let pname: str = record["name"]
            if pname != "self" { params.push(record) }
        }
        var given: list[any] = [null] * params.len()
        var k_pos = 0
        var pnames: list[str] = []
        for p in params {
            let pn: str = p["name"]
            pnames.push(pn)
        }
        for a in args {
            let an: str = a.get("name", null) ?? ""
            let vnode = arg_value(a) ?? (throw ValueError("tier: argument"))
            var at = k_pos
            if an != "" {
                at = pnames.index(an) ?? (throw ValueError(f"tier: `{name}` has no parameter `{an}`"))
            } else {
                k_pos += 1
            }
            if at >= params.len() { _unsupported(f"`{name}` called with too many arguments") }
            given[at] = vnode
        }
        for (k, v) in values.enumerate() { given[k] = v }
        var bound: list[tuple[str, str, any]] = []
        for (k, p) in params.enumerate() {
            let pname: str = p["name"]
            let rst = self._ref_st(param_type(p), owner)
            let st = if rst != "" { rst } else { self.tt(param_type(p), owner) }
            if st == "" {
                _unsupported(
                    f"parameter `{pname}` of `{name}` has a type the tier does not compile"
                )
            }
            let g = given[k]
            if g is null {
                bound.push((pname, st, null))
                continue
            }
            if g is int {
                let gv: int = g
                bound.push((pname, st, self._to(gv, st)))
                continue
            }
            let gn: Node = g
            if st.starts_with("{") {
                if gn.kind != NodeKind.Ident or gn.text("name") not in self.dicts {
                    _unsupported(f"a dict argument other than a dict parameter")
                }
                let dr = self.dicts[gn.text("name")]
                if dr.st != st { _unsupported(f"a {dr.st} where a {st} is expected") }
                bound.push((pname, st, dr))
            } elif st.starts_with("[") {
                let view = self._view(gn)
                if st.starts_with("[&") and view.et != st[1:] {
                    if not view.et.starts_with("&") or
                        not self._ri(view.et).within(self._ri(st[1:])) {
                        _unsupported(f"a list of {view.et} where a {st} is expected")
                    }
                }
                bound.push((pname, st, view))
            } elif _is_agg(st) {
                bound.push((pname, st, self._agg_to(self._agg(gn), st)))
            } else {
                bound.push((pname, st, self._to(self._expr(gn), st)))
            }
            if self.cur < 0 { return null }
        }
        let saved_env = self.env
        let saved_names = self.names
        let saved_lnames = self.lnames
        let saved_aggs = self.agg_of
        let saved_scopes = self.scopes
        let saved_loops = self.loops
        let saved_join = self.ret_join
        let saved_tys = self.ret_tys
        let saved_sts = self.ret_sts
        let saved_ragg = self.ret_agg
        let saved_unit = self.unit
        let saved_ctx = self.ctx
        let saved_dicts = self.dicts
        self.dicts = {}
        self.env = {}
        self.names = {}
        self.lnames = {}
        self.agg_of = {}
        self.scopes = []
        self.loops = []
        self.unit = owner
        self.ctx = owner.ctx
        if is_init { self.in_init += 1 }
        self._push_scope()
        if recv is not null { self._declare_agg("self", recv ?? (throw ValueError("tier: self"))) }
        if recv_ref >= 0 { self._declare("self", recv_ref) }
        for k in 0..bound.len() {
            let (pname, st, v) = bound[k]
            var val = v
            if val is null {
                let dv: Node? = params[k].get("defaultValue", null)
                if dv is null { _unsupported(f"`{name}` is missing argument `{pname}`") }
                let dn = dv ?? (throw ValueError("tier: default"))
                if _is_agg(st) {
                    val = self._agg_to(self._agg(dn), st)
                } else {
                    val = self._to(self._expr(dn), st)
                }
            }
            if val is _View {
                self._declare_list(pname, val)
            } elif val is _DictRef {
                self.dicts[pname] = val
            } elif val is _Agg {
                self._declare_agg(pname, val)
            } else {
                let iv: int = val
                self._declare(pname, iv)
                if st == "f32" { self.f32_keys.add(self.names[pname]) }
                if st.starts_with("&") { self.ref_decl[self.names[pname]] = st }
            }
        }
        self.ret_sts = self._ret_sts(decl)
        self.ret_agg = if self.ret_sts.len() == 1 and _is_agg(self.ret_sts[0]) {
            self.ret_sts[0]
        } else {
            ""
        }
        self.ret_tys = self._ret_tys(decl)
        let join = _Join(self.f.new_block(), [])
        for k in 0..self.ret_tys.len() { join.keys.push(f"#ret{k}") }
        var self_keys: list[str] = []
        if is_init {
            for k in 0..self._width_of(self.agg_of["self"]) {
                self_keys.push(self.names[f"self.{k}"])
            }
            for key in self_keys { join.keys.push(key) }
        }
        self.ret_join = join
        self.inlining.push(name)
        let saved_fast = self.fast
        let saved_ieee = self.ieee
        self.fast = has_decorator(decl, "fast_math")
        self.ieee = has_decorator(decl, "ieee")
        let body = decl.require("body")
        if decl.flag("isExprBody") or body.kind != NodeKind.Block {
            self._return_values(body)
        } else {
            self._block(body)
        }
        if self.cur >= 0 {
            if self.ret_tys.len() > 0 {
                _unsupported("a path that falls off the end without a return")
            }
            self._return([])
        }
        self.fast = saved_fast
        self.ieee = saved_ieee
        self.inlining.pop()
        let recv_cls = if recv is not null { self.agg_of["self"] } else { "" }
        self._pop_scope()
        self.env = {}
        self._seal(join)
        var result: any = null
        if self.cur >= 0 {
            if is_init {
                var comps: list[int] = []
                for key in self_keys { comps.push(self.env[key]) }
                result = _Agg(recv_cls, comps)
            } elif self.ret_agg != "" {
                var comps: list[int] = []
                for k in 0..self.ret_tys.len() { comps.push(self.env[f"#ret{k}"]) }
                result = _Agg(self.ret_agg, comps)
            } elif self.ret_tys.len() == 1 {
                result = self.env.get("#ret0", -1)
            }
        }
        if is_init { self.in_init -= 1 }
        self.env = saved_env
        self.names = saved_names
        self.lnames = saved_lnames
        self.agg_of = saved_aggs
        self.scopes = saved_scopes
        self.loops = saved_loops
        self.ret_join = saved_join
        self.ret_tys = saved_tys
        self.ret_sts = saved_sts
        self.ret_agg = saved_ragg
        self.unit = saved_unit
        self.ctx = saved_ctx
        self.dicts = saved_dicts
        return result
    }

    fn _linalg_fn(self, name: str, args: list[dict[str, any]]) -> any {
        let lib: Unit = load_lib("std.linalg")
        return self._inline_decl(lib.fns[name].decl, lib, name, null, args, false)
    }

    fn _math(self, name: str, args: list[dict[str, any]]) -> any {
        if name in _BIT_FNS { return self._bits(name, args) }
        if args.len() == 1 and name != "abs" {
            let probe = self._arg(args, 0)
            let st = self._st(probe)
            if st == "f32" or self.kernel and (st == "flit" or _is_sized(st) or st == "ilit") {
                let x = self._to(probe, "f32")
                if name == "sqrt" {
                    if not self.kernel {
                        self._sqrt_check(x)
                    }
                    return self._mark(
                        self._emit(O_FRND, T_F64, [self._emit(O_FSQRT, T_F64, [x])]),
                        "f32"
                    )
                }
                if name == "fabs" { return self._mark(self._emit(O_FABS, T_F64, [x]), "f32") }
                if name == "floor" { return self._mark(self._emit(O_FFLOOR, T_F64, [x]), "f32") }
                if name == "ceil" { return self._mark(self._emit(O_FCEIL, T_F64, [x]), "f32") }
                if name == "trunc" { return self._mark(self._emit(O_FTRUNC, T_F64, [x]), "f32") }
                if name in ["sin", "cos", "tan", "exp", "log", "asin", "acos", "atan"] {
                    if not self.kernel { return self._to(self._math64(name, args, x), "f32") }
                    return self._linalg_values(f"{name}32", [x])
                }
                _unsupported(f"math.{name} on float32")
            }
            return self._math64(name, args, probe)
        }
        if args.len() == 2 and (name == "atan2" or name == "pow") {
            let a = self._arg(args, 0)
            let b = self._arg(args, 1)
            let narrow = self._st(a) == "f32" or self._st(b) == "f32"
            if self.kernel {
                return self._linalg_values(f"{name}32", [self._to(a, "f32"), self._to(b, "f32")])
            }
            let h = binary_helper(name)
            if h >= 0 {
                self.f.calls = true
                let r = self._emit(O_CCALL, T_F64, [self._as_f(a), self._as_f(b)], h)
                return if narrow { self._to(r, "f32") } else { r }
            }
            if narrow { _unsupported(f"math.{name} on float32") }
        }
        return self._math64(name, args, -1)
    }

    fn _sqrt_check(self, x: int) -> void {
        if self.ieee { return }
        let bad = self._emit(O_FCMP, T_BOOL, [x, self.cf(0.0)], C_ULT)
        self._emit(O_UCHK, T_VOID, [bad, self.ci(M_SQRT), x], S_MATH)
    }

    fn _bits(self, name: str, args: list[dict[str, any]]) -> int {
        if self.kernel or args.len() != _BIT_FNS[name] { _unsupported(f"bits.{name} here") }
        let x = self._arg(args, 0)
        if self._vty(x) != T_I64 { _unsupported(f"bits.{name} of a non-int") }
        if name == "popcount" or name == "popcount32" {
            return self._emit(O_POPCNT, T_I64, [x], if name == "popcount" { 64 } else { 32 })
        }
        if name == "clz" { return self._emit(O_CLZ, T_I64, [x], 64) }
        if name == "ctz" { return self._emit(O_CTZ, T_I64, [x], 64) }
        if name == "wrap_u32" { return self._emit(O_IAND, T_I64, [x, self.ci(0xFFFFFFFF)]) }
        if name == "wrap_i32" { return self._emit(O_EXT, T_I64, [x], 32) }
        let k = self._arg(args, 1)
        if self._vty(k) != T_I64 { _unsupported(f"bits.{name} of a non-int") }
        if name == "ushr" {
            let neg = self._emit(O_ICMP, T_BOOL, [k, self.ci(0)], C_LT)
            self._emit(O_UCHK, T_VOID, [neg], S_SHIFT)
            let big = self._emit(O_ICMP, T_BOOL, [k, self.ci(64)], C_GE)
            let kv = self.f.vals[k]
            let amount = if kv.op == O_CI { self.ci(kv.imm & 63) } else { k }
            return self._emit(
                O_SEL,
                T_I64,
                [big, self.ci(0), self._emit(O_ISHRU, T_I64, [x, amount])]
            )
        }
        let amount = if name.starts_with("rotl") {
            self._emit(O_ISUB, T_I64, [self.ci(0), k])
        } else {
            k
        }
        return self._emit(O_ROR, T_I64, [x, amount], if name.ends_with("32") { 32 } else { 64 })
    }

    fn _linalg_values(self, name: str, values: list[int]) -> any {
        let lib: Unit = load_lib("std.linalg")
        return self._inline_decl(lib.fns[name].decl, lib, name, null, [], false, values)
    }

    fn _math64(self, name: str, args: list[dict[str, any]], probe: int) -> int {
        if args.len() != 1 { _unsupported(f"math.{name} with {args.len()} arguments") }
        if name == "abs" {
            let x = self._arg(args, 0)
            if self._vty(x) != T_I64 { _unsupported("math.abs of a non-int") }
            return self._emit(O_ABSO, T_I64, [x])
        }
        let x = self._as_f(if probe >= 0 { probe } else { self._arg(args, 0) })
        if name == "sqrt" {
            self._sqrt_check(x)
            return self._emit(O_FSQRT, T_F64, [x])
        }
        if name == "fabs" { return self._emit(O_FABS, T_F64, [x]) }
        if name == "floor" { return self._emit(O_FFLOOR, T_F64, [x]) }
        if name == "ceil" { return self._emit(O_FCEIL, T_F64, [x]) }
        if name == "trunc" { return self._emit(O_FTRUNC, T_F64, [x]) }
        let (h, dom) = unary_helper(name)
        if h < 0 or self.kernel { _unsupported(f"math.{name}") }
        let code = self.ci(h)
        if dom == D_FINITE {
            let inf = self._emit(
                O_FCMP,
                T_BOOL,
                [self._emit(O_FABS, T_F64, [x]), self.cf(1e308 * 10.0)],
                C_EQ
            )
            self._emit(O_UCHK, T_VOID, [inf, code, x], S_MATH)
        } elif dom == D_POSITIVE {
            let bad = self._emit(O_FCMP, T_BOOL, [x, self.cf(0.0)], C_ULE)
            self._emit(O_UCHK, T_VOID, [bad, code, x], S_MATH)
        } elif dom == D_UNIT {
            let lo = self._emit(O_FCMP, T_BOOL, [x, self.cf(-1.0)], C_ULT)
            self._emit(O_UCHK, T_VOID, [lo, code, x], S_MATH)
            let hi = self._emit(O_FCMP, T_BOOL, [x, self.cf(1.0)], C_UGT)
            self._emit(O_UCHK, T_VOID, [hi, code, x], S_MATH)
        }
        self.f.calls = true
        return self._emit(O_CCALL, T_F64, [x], h)
    }

    #: The `std.gpu` kernel intrinsics: thread indices and atomics.
    fn _gpu(self, name: str, args: list[dict[str, any]]) -> any {
        if name == "tid" {
            if self.tids.len() < 3 { _unsupported("tid() outside a kernel") }
            return self.tids[0]
        }
        if name.starts_with("atomic_") {
            if self.tids.len() < 3 { _unsupported(f"{name}() outside a kernel") }
            let view = self._view(arg_value(args[0]) ?? (throw ValueError("tier: atomic")))
            if _is_agg(view.et) { _unsupported(f"{name} on an array of aggregates") }
            let st = view.et
            if st != "i32" and st != "u32" and st != "f32" {
                _unsupported(f"{name} on an array of {st}")
            }
            let index = self._index(view, self._arg(args, 1))
            let kind = if name == "atomic_add" {
                0
            } elif name == "atomic_min" {
                1
            } elif name == "atomic_max" {
                2
            } else {
                3
            }
            if name != "atomic_add" and
                name != "atomic_min" and
                name != "atomic_max" and
                name != "atomic_cas" {
                _unsupported(f"{name}")
            }
            var operands: list[int] = []
            for k in 2..args.len() { operands.push(self._to(self._arg(args, k), st)) }
            if operands.len() != (if kind == 3 { 2 } else { 1 }) {
                _unsupported(f"{name} with {args.len()} arguments")
            }
            self.f.written.add(view.param)
            if self.gpu_atomics {
                var all: list[int] = [view.ptr, index]
                for o in operands { all.push(o) }
                let v = self._emit(O_ATOM, self._ir(st), all, kind)
                self.f.vals[v].elem = self._load_kind(view.elem, st)
                return self._mark(v, st)
            }
            let old: int = self._load_elem(view, index)
            var new_value = -1
            if kind == 0 {
                new_value = self._binop(OpKind.Add, old, operands[0], self._ir(st))
            } elif kind == 3 {
                let same = self._binop(OpKind.Eq, old, operands[0], T_BOOL)
                new_value = self._mark(
                    self._emit(O_SEL, self._ir(st), [same, operands[1], old]),
                    st
                )
            } else {
                let o = operands[0]
                let lt = self._binop(if kind == 1 { OpKind.Lt } else { OpKind.Gt }, o, old, T_BOOL)
                new_value = self._mark(self._emit(O_SEL, self._ir(st), [lt, o, old]), st)
            }
            self._store_elem(view, index, new_value)
            return old
        }
        _unsupported(f"{name}() in an expression")
        return null
    }

    fn _builtin(self, name: str, args: list[dict[str, any]]) -> int {
        if name == "len" and args.len() == 1 {
            let a = arg_value(args[0]) ?? (throw ValueError("tier: len"))
            return self._view(a).count
        }
        if name == "float" and args.len() == 1 {
            return self._to(self._arg(args, 0), self._dfloat())
        }
        if name == "int" and args.len() == 1 and self.kernel {
            return self._to(self._arg(args, 0), "i32")
        }
        if name == "abs" and args.len() == 1 or (name == "min" or name == "max") and args.len() == 2 {
            let a = self._arg(args, 0)
            let b = if args.len() == 2 { self._arg(args, 1) } else { a }
            let ct = self._common(self._st(a), self._st(b))
            if self.kernel or ct == "f32" or _is_sized(ct) {
                let x = self._to(a, ct)
                let y = self._to(b, ct)
                if name == "abs" {
                    if _is_float(ct) { return self._mark(self._emit(O_FABS, T_F64, [x]), ct) }
                    let neg = self._emit(O_ICMP, T_BOOL, [x, self.ci(0)], C_LT)
                    return self._wrap(
                        self._emit(O_SEL, T_I64, [neg, self._emit(O_INEG, T_I64, [x]), x]),
                        ct
                    )
                }
                if _is_float(ct) {
                    if not self.kernel {
                        self._nan_check(x, y, if name == "min" { 100 } else { 101 })
                    }
                    return self._mark(self._emit(if name == "min" {
                        O_FMIN
                    } else {
                        O_FMAX
                    }, T_F64, [x, y]), ct)
                }
                if ct == "u64" { _unsupported(f"{name} of u64") }
                return self._mark(self._emit(if name == "min" {
                    O_IMIN
                } else {
                    O_IMAX
                }, T_I64, [x, y]), ct)
            }
            return self._builtin64(name, args, if args.len() == 2 { [a, b] } else { [a] })
        }
        return self._builtin64(name, args)
    }

    fn _builtin64(self, name: str, args: list[dict[str, any]], pre: list[int] = []) -> int {
        if name == "float" and args.len() == 1 {
            return self._as_f(if pre.len() > 0 { pre[0] } else { self._arg(args, 0) })
        }
        if name == "int" and args.len() == 1 {
            let x = if pre.len() > 0 { pre[0] } else { self._arg(args, 0) }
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
            let x = if pre.len() > 0 { pre[0] } else { self._arg(args, 0) }
            if self._vty(x) == T_F64 { return self._emit(O_FABS, T_F64, [x]) }
            if self._vty(x) != T_I64 { _unsupported("abs of a non-number") }
            return self._emit(O_ABSO, T_I64, [x], 1)
        }
        if (name == "min" or name == "max") and args.len() == 2 {
            let a = if pre.len() > 0 { pre[0] } else { self._arg(args, 0) }
            let b = if pre.len() > 1 { pre[1] } else { self._arg(args, 1) }
            let ta = self._vty(a)
            if ta != self._vty(b) { _unsupported(f"{name} of mixed types") }
            if ta == T_F64 {
                self._nan_check(a, b, if name == "min" { 100 } else { 101 })
                return self._emit(if name == "min" { O_FMIN } else { O_FMAX }, T_F64, [a, b])
            }
            if ta == T_I64 {
                return self._emit(if name == "min" { O_IMIN } else { O_IMAX }, T_I64, [a, b])
            }
            _unsupported(f"{name} of non-numbers")
        }
        _unsupported(f"call to `{name}`")
        return -1
    }

    fn _user_call(self, name: str, args: list[dict[str, any]]) -> any {
        return self._user_call_in(self.unit, name, args)
    }

    #: A call to function `name` of unit `u`: inlined when small, else a direct call to its compiled copy.
    fn _user_call_in(self, u: Unit, name: str, args: list[dict[str, any]]) -> any {
        let info = u.fns[name]
        let decl = info.decl
        let callee = Builder(u, name)
        callee.kernel = self.kernel
        let wide = self.kernel or callee._has_agg(decl)
        if name not in self.inlining and
            (info.nodes <= _inline_limit() or wide) and
            not info.recursive {
            return self._inline_decl(decl, u, name, null, args, false)
        }
        if wide { _unsupported(f"a direct call to `{name}`, which takes or returns aggregates") }
        if info.builds < 0 {
            info.builds = 1
            try {
                Builder(u, name).build(decl)
            } catch _e: ValueError {
                info.builds = 0
            }
        }
        if info.builds == 0 {
            _unsupported(f"a direct call to `{name}`, which the tier does not compile")
        }
        for a in args {
            if a.get("name", null) is not null { _unsupported("a keyword argument") }
        }
        let params = decl.records("params")
        if params.len() != args.len() {
            _unsupported(f"`{name}` called with {args.len()} arguments")
        }
        var scalars: list[tuple[str, int]] = []
        var lists: list[tuple[str, _View]] = []
        for (k, record) in params.enumerate() {
            let pname: str = record["name"]
            let code = kind_code(u.ctx.resolved_type(param_type(record)))
            if code == "" { _unsupported(f"`{name}` has a parameter the tier does not compile") }
            if code == "f" or code == "i" or code == "b" or code == "y" {
                let view = self._view(arg_value(args[k]) ?? (throw ValueError("tier: argument")))
                let want = if self.tt(param_type(record)) == "[f32" {
                    E_F32
                } else {
                    _elem_of_code(code)
                }
                if view.elem != want { _unsupported("a list of the wrong element type") }
                lists.push((pname, view))
            } else {
                let v = self._coerce(self._arg(args, k), _ty_of_code(code))
                scalars.push((pname, v))
            }
        }
        if self.cur < 0 { return -1 }
        var flat: list[int] = []
        var k_s = 0
        var k_l = 0
        for record in params {
            let code = kind_code(u.ctx.resolved_type(param_type(record)))
            if code == "f" or code == "i" or code == "b" or code == "y" {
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
        let rets = Builder(u, name)._ret_tys(decl)
        if rets.len() > 1 { _unsupported("a direct call to a function with a tuple result") }
        let ty = if rets.len() == 0 { T_VOID } else { rets[0] }
        self.f.calls = true
        for (_n, view) in lists { self.f.written.add(view.param) }
        let r = self._emit(O_CALL, ty, flat, callee_key(u, name))
        if ty == T_VOID { return null }
        return self._mark(r, Builder(u, name)._ret_sts(decl)[0])
    }

    #: The reference type annotation `te` names in `unit`: `&K` an instance of class K, `&?K` one
    #: or null, `[&K` a list of instances, `{i<st>` a dict from int to `st`; "" for anything else.
    fn _ref_st(self, te: TypeExpr?, unit: Unit? = null) -> str {
        if te is null or self.kernel { return "" }
        let t = te ?? (throw ValueError("tier: type"))
        let u = unit ?? self.unit
        let n = t.name ?? ""
        if t.kind == TypeKind.Name {
            if n in u.classes and ref_info(u.classes[n]) is not null {
                return "&" + class_key(u.classes[n])
            }
            return ""
        }
        if t.kind == TypeKind.Optional {
            let inner = self._ref_st(t.inner, u)
            return if inner.starts_with("&") and not inner.starts_with("&?") {
                "&?" + inner[1:]
            } else {
                ""
            }
        }
        if t.kind == TypeKind.Generic and n == "list" and t.args.len() == 1 {
            let e = self._ref_st(t.args[0], u)
            return if e.starts_with("&") and not e.starts_with("&?") { "[" + e } else { "" }
        }
        if t.kind == TypeKind.Generic and n == "dict" and t.args.len() == 2 {
            let k = t.args[0]
            if k.kind != TypeKind.Name or (k.name ?? "") != "int" { return "" }
            let e = self._ref_st(t.args[1], u)
            if e.starts_with("&") and not e.starts_with("&?") { return "{i" + e }
            let v = self.tt(t.args[1], u)
            if v == "i64" or v == "f64" or v == "bool" { return "{i" + v }
        }
        return ""
    }

    #: The class behind reference type `st`, recorded for tagging at install.
    fn _ri(self, st: str) -> RefInfo {
        let k = if st.starts_with("&?") { st[2:] } elif st.starts_with("&") { st[1:] } else { "" }
        if k == "" or k not in _CLASS_KEYS {
            _unsupported(f"a {st} where a class instance is expected")
        }
        let r = ref_info(_CLASS_KEYS[k]) ?? (throw ValueError("tier: class"))
        REF_CLASSES[r.key] = r
        return r
    }

    #: The reference type `node` has, from names already bound, without lowering it; "" for none.
    fn _ref_type(self, node: Node) -> str {
        let kind = node.kind
        if kind == NodeKind.Self or kind == NodeKind.Ident {
            let n = if kind == NodeKind.Self { "self" } else { node.text("name") }
            let key = self.names.get(n, "")
            if key == "" or key not in self.env { return "" }
            let st = self._st(self.env[key])
            return if st.starts_with("&") and st != "&?" { st } else { "" }
        }
        if kind == NodeKind.Cast { return self._ref_type(node.require("operand")) }
        if kind == NodeKind.Member {
            let ot = self._ref_type(node.require("object"))
            if ot == "" { return "" }
            let ri = self._ri(ot)
            let slot = ri.slot(node.text("name"))
            if slot < 0 or ri.kinds[slot] != "O" { return "" }
            let home: Unit = ri.homes[slot]
            return self._ref_st(ri.types[slot], home)
        }
        if kind == NodeKind.Index {
            let obj = node.require("object")
            if obj.kind == NodeKind.Ident and obj.text("name") in self.lnames {
                let et = self.views[self.lnames[obj.text("name")]].et
                return if et.starts_with("&") { et } else { "" }
            }
            return ""
        }
        if kind == NodeKind.Call {
            let callee = node.require("callee")
            if callee.kind != NodeKind.Member { return "" }
            let obj = callee.require("object")
            if obj.kind == NodeKind.Ident and
                obj.text("name") in self.dicts and
                callee.text("name") == "get" {
                let d = self.dicts[obj.text("name")]
                return if d.st.starts_with("{i&") { "&?" + d.st[3:] } else { "" }
            }
        }
        return ""
    }

    #: The reference type values of types `a` and `b` share at a join.
    fn _join_st(self, a: str, b: str) -> str {
        if a == b { return a }
        if a == "&?" { return if b.starts_with("&?") { b } else { "&?" + b[1:] } }
        if b == "&?" { return self._join_st(b, a) }
        let nullable = a.starts_with("&?") or b.starts_with("&?")
        let ra = self._ri(a)
        let rb = self._ri(b)
        var k = ""
        if ra.within(rb) {
            k = class_key(rb.ci)
        } elif rb.within(ra) {
            k = class_key(ra.ci)
        } else {
            _unsupported(f"a join of unrelated classes {a} and {b}")
        }
        return (if nullable { "&?" } else { "&" }) + k
    }

    #: Reference `v` of type `have` as type `want`.
    fn _ref_to(self, v: int, have: str, want: str) -> int {
        if have == want { return v }
        if want == "&?" or have.starts_with("&?") and not want.starts_with("&?") {
            _unsupported(f"a {have} where a {want} is expected")
        }
        if have != "&?" and not self._ri(have).within(self._ri(want)) {
            _unsupported(f"a {have} where a {want} is expected")
        }
        return self._mark(self._emit(O_COPY, T_I64, [v]), want)
    }

    fn _deopt_if(self, cond: int) -> void { self._emit(O_UCHK, T_VOID, [cond], S_DEOPT) }

    fn _icmp(self, a: int, b: int, c: int) -> int { return self._emit(O_ICMP, T_BOOL, [a, b], c) }

    fn _oload(self, base: int, idx: int, elem: int, ty: int) -> int {
        return self._emit(O_OLOAD, ty, [base, self.ci(idx)], elem)
    }

    fn _jump(self, target: int, args: list[int]) -> void {
        let b = self.f.blocks[self.cur]
        b.kind = K_JMP
        b.succ = [target]
        b.succ_args = [args]
        self.cur = -1
    }

    #: Check that `v` is an instance of a class in `ri`'s family (or null when `nullable`) whose
    #: float fields hold floats; otherwise the call reruns interpreted. `deopt_ok` later checks
    #: that no side effect comes first.
    fn _validate(self, v: int, ri: RefInfo, nullable: bool) -> void {
        let fam = ref_family(ri, self.home)
        for r in fam { REF_CLASSES[r.key] = r }
        let join = self._new_join()
        if nullable {
            let t = self.f.new_block()
            let e = self.f.new_block()
            self._branch(self._icmp(v, self.ci(0), C_EQ), t, e)
            self.cur = t
            self._edge(join)
            self.cur = e
        }
        self._deopt_if(self._icmp(self._oload(v, 0, E_I32, T_I64), self.ci(14), C_NE))
        let klass = self._oload(v, 2, E_I64, T_I64)
        self._deopt_if(self._icmp(klass, self.ci(0), C_EQ))
        let key = self._oload(klass, 11, E_U32, T_I64)
        let nf = self._emit(O_IAND, T_I64, [self._oload(v, 6, E_I32, T_I64), self.ci(65535)])
        for (k, r) in fam.enumerate() {
            let last = k == fam.len() - 1
            var miss = -1
            if last {
                self._deopt_if(self._icmp(key, self.ci(r.key), C_NE))
            } else {
                let hit = self.f.new_block()
                miss = self.f.new_block()
                self._branch(self._icmp(key, self.ci(r.key), C_EQ), hit, miss)
                self.cur = hit
            }
            self._deopt_if(self._icmp(nf, self.ci(r.names.len()), C_NE))
            for (slot, kd) in r.kinds.enumerate() {
                if kd == "F" {
                    self._deopt_if(
                        self._icmp(self._oload(v, 8 + 4 * slot, E_I32, T_I64), self.ci(3), C_NE)
                    )
                }
            }
            self._edge(join)
            if not last { self.cur = miss }
        }
        self._seal(join)
    }

    #: A loaded value `(tag, payload)` as a reference of type `st`, validated.
    fn _ref_value(self, tag: int, pay: int, st: str) -> int {
        let nullable = st.starts_with("&?")
        let ri = self._ri(st)
        if nullable {
            let bad = self._emit(
                O_IAND,
                T_BOOL,
                [self._icmp(tag, self.ci(4), C_NE), self._icmp(tag, self.ci(0), C_NE)]
            )
            self._deopt_if(bad)
        } else {
            self._deopt_if(self._icmp(tag, self.ci(4), C_NE))
        }
        let p = self._mark(
            self._emit(O_SEL, T_I64, [self._icmp(tag, self.ci(4), C_EQ), pay, self.ci(0)]),
            st
        )
        self._validate(p, ri, nullable)
        return p
    }

    fn _ref_slot(self, st: str, fname: str) -> tuple[RefInfo, int] {
        if st.starts_with("&?") { _unsupported(f"field `{fname}` of a value that may be null") }
        let ri = self._ri(st)
        let slot = ri.slot(fname)
        if slot < 0 { _unsupported(f"`{ri.ci.name}` has no field `{fname}`") }
        return (ri, slot)
    }

    #: Field `fname` of reference `v` of type `st`.
    fn _ref_field(self, v: int, st: str, fname: str) -> int {
        let (ri, slot) = self._ref_slot(st, fname)
        let kd = ri.kinds[slot]
        if kd == "I" { return self._oload(v, 5 + 2 * slot, E_I64, T_I64) }
        if kd == "F" { return self._oload(v, 5 + 2 * slot, E_F64, T_F64) }
        if kd == "B" { return self._oload(v, 40 + 16 * slot, E_U8, T_BOOL) }
        if kd == "O" {
            let home: Unit = ri.homes[slot]
            let fst = self._ref_st(ri.types[slot], home)
            let tag = self._oload(v, 8 + 4 * slot, E_I32, T_I64)
            let pay = self._oload(v, 5 + 2 * slot, E_I64, T_I64)
            return self._ref_value(tag, pay, fst)
        }
        _unsupported(f"field `{fname}` of `{ri.ci.name}` has a type the tier does not read")
        return -1
    }

    #: Store `value` into field `fname` of reference `v` of type `st`.
    fn _ref_store(self, v: int, st: str, fname: str, value: int) -> void {
        let (ri, slot) = self._ref_slot(st, fname)
        if ri.lets[slot] { _unsupported(f"an assignment to `let` field `{fname}`") }
        let kd = ri.kinds[slot]
        if kd == "I" {
            self._emit(O_OSTORE, T_VOID, [v, self.ci(5 + 2 * slot), self._to(value, "i64")], E_I64)
        } elif kd == "F" {
            self._emit(O_OSTORE, T_VOID, [v, self.ci(5 + 2 * slot), self._to(value, "f64")], E_F64)
        } elif kd == "B" {
            self._emit(
                O_OSTORE,
                T_VOID,
                [v, self.ci(40 + 16 * slot), self._to(value, "bool")],
                E_U8
            )
        } elif kd == "O" {
            let home: Unit = ri.homes[slot]
            let fst = self._ref_st(ri.types[slot], home)
            let want = if fst.starts_with("&?") { fst } else { "&?" + fst[1:] }
            let x = self._to(value, want)
            let tag = self._emit(
                O_SEL,
                T_I64,
                [self._icmp(x, self.ci(0), C_NE), self.ci(4), self.ci(0)]
            )
            self._emit(O_OSTORE, T_VOID, [v, self.ci(8 + 4 * slot), tag], E_I32)
            self._emit(O_OSTORE, T_VOID, [v, self.ci(5 + 2 * slot), x], E_I64)
        } else {
            _unsupported(f"field `{fname}` of `{ri.ci.name}` has a type the tier does not write")
        }
    }

    #: Method `mname` of reference `v` of type `st`: inlined, dispatched on the class key when
    #: the classes `v` may hold run different bodies.
    fn _ref_call(self, v: int, st: str, mname: str, args: list[dict[str, any]]) -> any {
        if st.starts_with("&?") { _unsupported(f"method `{mname}` of a value that may be null") }
        let ri = self._ri(st)
        let fam = ref_family(ri, self.home)
        var decls: list[Node] = []
        var owners: list[ClassInfo] = []
        var groups: list[list[RefInfo]] = []
        for r in fam {
            REF_CLASSES[r.key] = r
            let m = r.method(mname)
            if m is null { _unsupported(f"`{r.ci.name}` has no method `{mname}`") }
            let (decl, oc) = m ?? (throw ValueError("tier: method"))
            var at = -1
            for (k, d) in decls.enumerate() {
                if d is decl { at = k }
            }
            if at < 0 {
                decls.push(decl)
                owners.push(oc)
                groups.push([r])
            } else {
                groups[at].push(r)
            }
        }
        if groups.len() == 1 {
            return self._ref_method(v, st, ri, decls[0], owners[0], groups[0], mname, args)
        }
        let klass = self._oload(v, 2, E_I64, T_I64)
        let key = self._oload(klass, 11, E_U32, T_I64)
        let join = self._new_join()
        let rkey = f"#m{self.counter}"
        self.counter += 1
        join.keys.push(rkey)
        let saved = self.env.copy()
        for (k, g) in groups.enumerate() {
            self.env = saved.copy()
            let last = k == groups.len() - 1
            var miss = -1
            if not last {
                var cond = self._icmp(key, self.ci(g[0].key), C_EQ)
                for r in g[1:] {
                    cond = self._emit(O_IOR, T_BOOL, [cond, self._icmp(key, self.ci(r.key), C_EQ)])
                }
                let hit = self.f.new_block()
                miss = self.f.new_block()
                self._branch(cond, hit, miss)
                self.cur = hit
            }
            let r = self._ref_method(v, st, ri, decls[k], owners[k], g, mname, args)
            if self.cur >= 0 {
                if r is not null { self.env[rkey] = self._scalar(r) }
                self._edge(join)
            }
            if not last { self.cur = miss }
        }
        self.env = saved
        self._seal(join)
        let out = self.env.get(rkey, -1)
        if rkey in self.env { self.env.remove(rkey) }
        return if out < 0 { null } else { out }
    }

    fn _ref_method(
        self,
        v: int,
        st: str,
        ri: RefInfo,
        decl: Node,
        oc: ClassInfo,
        group: list[RefInfo],
        mname: str,
        args: list[dict[str, any]]
    ) -> any {
        var recv = st
        if group.len() == 1 {
            recv = "&" + class_key(group[0].ci)
        } else {
            let orf = ref_info(oc)
            if orf is not null and (orf ?? ri).within(ri) { recv = "&" + class_key(oc) }
        }
        let me = self._mark(self._emit(O_COPY, T_I64, [v]), recv)
        return self._inline_decl(
            decl,
            oc.owner,
            f"{oc.name}.{mname}",
            null,
            args,
            false,
            [],
            me,
            recv
        )
    }

    #: Look `key` up in dict `d` by the table layout the VM's `jaiTableFindIntQuick` probes:
    #: `(found, tag, payload, float payload, bool payload)` of its value. Without `dict_scan` a
    #: key that is not an int at the slot reruns the call interpreted; with it, the entry check
    #: made sure every key is an int and every value has the declared kind.
    fn _dict_probe(self, d: int, key: int) -> tuple[int, int, int, int, int] {
        var h = key
        h = self._emit(O_IXOR, T_I64, [h, self._emit(O_ISHRU, T_I64, [h, self.ci(30)])])
        h = self._emit(O_IMUL, T_I64, [h, self.ci(-4658895280553007687)])
        h = self._emit(O_IXOR, T_I64, [h, self._emit(O_ISHRU, T_I64, [h, self.ci(27)])])
        h = self._emit(O_IMUL, T_I64, [h, self.ci(-7723592293110705685)])
        h = self._emit(O_IXOR, T_I64, [h, self._emit(O_ISHRU, T_I64, [h, self.ci(31)])])
        let out = self.f.new_block()
        let found = self.f.add_param(out, T_BOOL)
        let tag = self.f.add_param(out, T_I64)
        let pay = self.f.add_param(out, T_I64)
        let fpay = self.f.add_param(out, T_F64)
        let bpay = self.f.add_param(out, T_BOOL)
        let miss_args = [self.cb(false), self.ci(0), self.ci(0), self.cf(0.0), self.cb(false)]
        let count = self._oload(d, 9, E_I32, T_I64)
        let some = self.f.new_block()
        let none = self.f.new_block()
        self._branch(self._icmp(count, self.ci(0), C_EQ), none, some)
        self.cur = none
        self._jump(out, miss_args.copy())
        self.cur = some
        let mask = self._emit(O_ISUB, T_I64, [self._oload(d, 11, E_I32, T_I64), self.ci(1)])
        let entries = self._oload(d, 2, E_I64, T_I64)
        let start = self._emit(O_IAND, T_I64, [h, mask])
        let head = self.f.new_block()
        let i = self.f.add_param(head, T_I64)
        self._jump(head, [start])
        self.cur = head
        let w4 = self._emit(O_IMUL, T_I64, [i, self.ci(12)])
        let w8 = self._emit(O_IMUL, T_I64, [i, self.ci(6)])
        let order = self._emit(
            O_OLOAD,
            T_I64,
            [entries, self._emit(O_IADD, T_I64, [w4, self.ci(10)])],
            E_I32
        )
        let empty = self.f.new_block()
        let live = self.f.new_block()
        self._branch(self._icmp(order, self.ci(-2), C_EQ), empty, live)
        self.cur = empty
        self._jump(out, miss_args.copy())
        self.cur = live
        let eh = self._emit(
            O_OLOAD,
            T_I64,
            [entries, self._emit(O_IADD, T_I64, [w8, self.ci(4)])],
            E_I64
        )
        let same = self._emit(
            O_IAND,
            T_BOOL,
            [self._icmp(order, self.ci(0), C_GE), self._icmp(eh, h, C_EQ)]
        )
        let kcheck = self.f.new_block()
        let hit = self.f.new_block()
        let next = self.f.new_block()
        self._branch(same, kcheck, next)
        self.cur = kcheck
        if not self.dict_scan {
            self._deopt_if(
                self._icmp(self._emit(O_OLOAD, T_I64, [entries, w4], E_I32), self.ci(2), C_NE)
            )
        }
        let kpay = self._emit(
            O_OLOAD,
            T_I64,
            [entries, self._emit(O_IADD, T_I64, [w8, self.ci(1)])],
            E_I64
        )
        self._branch(self._icmp(kpay, key, C_EQ), hit, next)
        self.cur = next
        self._jump(
            head,
            [self._emit(O_IAND, T_I64, [self._emit(O_IADD, T_I64, [i, self.ci(1)]), mask])]
        )
        self.cur = hit
        let vat = self._emit(O_IADD, T_I64, [w8, self.ci(3)])
        let vtag = self._emit(
            O_OLOAD,
            T_I64,
            [entries, self._emit(O_IADD, T_I64, [w4, self.ci(4)])],
            E_I32
        )
        let vpay = self._emit(O_OLOAD, T_I64, [entries, vat], E_I64)
        let vf = self._emit(O_OLOAD, T_F64, [entries, vat], E_F64)
        let vb = self._emit(
            O_OLOAD,
            T_BOOL,
            [
                entries,
                self._emit(
                    O_IADD,
                    T_I64,
                    [self._emit(O_IMUL, T_I64, [i, self.ci(48)]), self.ci(24)]
                ),
            ],
            E_U8
        )
        self._jump(out, [self.cb(true), vtag, vpay, vf, vb])
        self.cur = out
        return (found, tag, pay, fpay, bpay)
    }

    #: `d.get(key)` or `d.get(key, default)` on dict parameter `d`.
    fn _dict_call(self, dr: _DictRef, mname: str, args: list[dict[str, any]]) -> any {
        if mname != "get" or args.len() < 1 or args.len() > 2 {
            _unsupported(f"dict method `{mname}`")
        }
        for a in args {
            if a.get("name", null) is not null { _unsupported("a keyword argument") }
        }
        let key = self._arg(args, 0)
        if self._vty(key) != T_I64 or self._st(key) == "bool" {
            _unsupported("a dict key that is not an int")
        }
        let vst = dr.st[2:]
        if vst.starts_with("&") {
            if args.len() == 2 { _unsupported("a default for a dict of instances") }
            let (_found, tag, pay, _f, _b) = self._dict_probe(dr.ptr, key)
            let rst = "&?" + vst[1:]
            if not self.dict_scan { return self._ref_value(tag, pay, rst) }
            self._ri(rst)
            return self._mark(
                self._emit(
                    O_SEL,
                    T_I64,
                    [self._icmp(tag, self.ci(4), C_EQ), pay, self.ci(0)]
                ),
                rst
            )
        }
        if args.len() != 2 { _unsupported("`get` without a default on a dict of scalars") }
        let dflt = self._to(self._arg(args, 1), vst)
        let (found, tag, pay, fpay, bpay) = self._dict_probe(dr.ptr, key)
        if not self.dict_scan {
            let want = if vst == "i64" { 2 } elif vst == "f64" { 3 } else { 1 }
            self._deopt_if(
                self._emit(O_IAND, T_BOOL, [found, self._icmp(tag, self.ci(want), C_NE)])
            )
        }
        let v = if vst == "f64" { fpay } elif vst == "bool" { bpay } else { pay }
        return self._emit(O_SEL, self._vty(dflt), [found, v, dflt])
    }

    fn _dict_has(self, dr: _DictRef, key_node: Node) -> int {
        let key = self._expr(key_node)
        if self._vty(key) != T_I64 or self._st(key) == "bool" {
            _unsupported("a dict key that is not an int")
        }
        let (found, _tag, _pay, _f, _b) = self._dict_probe(dr.ptr, key)
        return found
    }

    #: For `x == null` style tests on a local: its name and whether the test is true for null.
    fn _null_test(self, cond: Node) -> tuple[str, bool]? {
        if cond.kind != NodeKind.Binary { return null }
        let op = cond.op()
        if op != OpKind.Eq and op != OpKind.Ne and op != OpKind.Is and op != OpKind.IsNot {
            return null
        }
        let l = cond.require("left")
        let r = cond.require("right")
        var other = l
        if l.kind == NodeKind.NullLit {
            other = r
        } elif r.kind != NodeKind.NullLit {
            return null
        }
        if other.kind != NodeKind.Ident { return null }
        if not self._ref_type(other).starts_with("&?") { return null }
        return (other.text("name"), op == OpKind.Eq or op == OpKind.Is)
    }

    #: Rebind local `name`, known non-null here, to a non-null reference.
    fn _narrow(self, name: str) -> void {
        let key = self.names.get(name, "")
        if key == "" or self.cur < 0 or key not in self.env { return }
        let v = self.env[key]
        let st = self._st(v)
        if st.starts_with("&?") and st != "&?" {
            self.env[key] = self._mark(self._emit(O_COPY, T_I64, [v]), "&" + st[2:])
        }
    }

    #: `a == null`, `a is not null` and the like on a reference: a pointer compare.
    fn _null_compare(self, node: Node) -> int {
        let op = node.op()
        let l = node.require("left")
        let r = node.require("right")
        let other = if l.kind == NodeKind.NullLit { r } else { l }
        if other.kind == NodeKind.NullLit { return self.cb(op == OpKind.Eq or op == OpKind.Is) }
        let v = self._expr(other)
        if self.cur < 0 { return -1 }
        let st = self._st(v)
        if not st.starts_with("&") {
            _unsupported("a null test on a value that is not an instance")
        }
        if (op == OpKind.Eq or op == OpKind.Ne) and st != "&?" {
            for r2 in ref_family(self._ri(st), self.home) {
                if r2.has_eq { _unsupported("`==` with null on a class that defines `__eq__`") }
            }
        }
        return self._icmp(v, self.ci(0), if op == OpKind.Eq or op == OpKind.Is {
            C_EQ
        } else {
            C_NE
        })
    }

    #: Bind entry parameter `name` of reference type `st`; its checks wait in `checks` until
    #: every parameter is bound.
    fn _bind_ref_param(
        self,
        entry: int,
        name: str,
        st: str,
        checks: list[tuple[int, str, _View?]]
    ) -> str {
        self.param_pos.push(self.argpos)
        self.argpos += 1
        self.nparams += 1
        if st.starts_with("[") {
            let ptr = self.f.emit(entry, O_ARG, T_PTR, [], self.int_args)
            let length = self.f.emit(entry, O_ARG, T_I64, [], self.int_args + 1)
            self.int_args += 2
            self.f.objs.add(ptr)
            let view = _View(ptr, length, E_I64, self.argpos - 1, st[1:])
            self._declare_list(name, view)
            checks.push((ptr, st, view))
            return "O"
        }
        let v = self.f.emit(entry, O_ARG, T_I64, [], self.int_args)
        self.int_args += 1
        self.f.objs.add(v)
        if st.starts_with("{") {
            self._record(name)
            self.dicts[name] = _DictRef(v, st)
            if self.dict_scan { checks.push((v, st, null)) }
            return "d"
        }
        self._mark(v, st)
        self._declare(name, v)
        self.ref_decl[self.names[name]] = st
        checks.push((v, st, null))
        return if st.starts_with("&?") { "p" } else { "o" }
    }

    #: Check every entry of dict `d` of type `st` at entry: int keys, and values of the declared
    #: kind (validated instances or null). Lookups in the body then need no checks, since compiled
    #: code cannot change the dict.
    fn _check_dict(self, d: int, st: str) -> void {
        let vst = st[2:]
        let count = self._oload(d, 9, E_I32, T_I64)
        let some = self.f.new_block()
        let join = self._new_join()
        let none = self.f.new_block()
        self._branch(self._icmp(count, self.ci(0), C_EQ), none, some)
        self.cur = none
        self._edge(join)
        self.cur = some
        let cap = self._oload(d, 11, E_I32, T_I64)
        let entries = self._oload(d, 2, E_I64, T_I64)
        fn each() -> void {
            let i = self.env[self.names["#dchk"]]
            let w4 = self._emit(O_IMUL, T_I64, [i, self.ci(12)])
            let w8 = self._emit(O_IMUL, T_I64, [i, self.ci(6)])
            let order = self._emit(
                O_OLOAD,
                T_I64,
                [entries, self._emit(O_IADD, T_I64, [w4, self.ci(10)])],
                E_I32
            )
            let live = self.f.new_block()
            let skip = self._new_join()
            let dead = self.f.new_block()
            self._branch(self._icmp(order, self.ci(0), C_GE), live, dead)
            self.cur = dead
            self._edge(skip)
            self.cur = live
            self._deopt_if(
                self._icmp(self._emit(O_OLOAD, T_I64, [entries, w4], E_I32), self.ci(2), C_NE)
            )
            let vtag = self._emit(
                O_OLOAD,
                T_I64,
                [entries, self._emit(O_IADD, T_I64, [w4, self.ci(4)])],
                E_I32
            )
            if vst.starts_with("&") {
                let pay = self._emit(
                    O_OLOAD,
                    T_I64,
                    [entries, self._emit(O_IADD, T_I64, [w8, self.ci(3)])],
                    E_I64
                )
                self._ref_value(vtag, pay, "&?" + vst[1:])
            } else {
                let want = if vst == "i64" { 2 } elif vst == "f64" { 3 } else { 1 }
                self._deopt_if(self._icmp(vtag, self.ci(want), C_NE))
            }
            self._edge(skip)
            self._seal(skip)
        }
        self._push_scope()
        self.range_loop(self.ci(0), cap, "#dchk", false, Node(NodeKind.Block), each)
        self._pop_scope()
        self._edge(join)
        self._seal(join)
    }

    fn _check_params(self, checks: list[tuple[int, str, _View?]]) -> void {
        for (v, st, view) in checks {
            if st.starts_with("{") {
                self._check_dict(v, st)
                continue
            }
            if view is null {
                self._validate(v, self._ri(st), st.starts_with("&?"))
                continue
            }
            let vw = view ?? (throw ValueError("tier: view"))
            let ri = self._ri(st[1:])
            fn each() -> void {
                let i = self.env[self.names["#chk"]]
                let tag = self._emit(
                    O_OLOAD,
                    T_I64,
                    [vw.ptr, self._emit(O_IMUL, T_I64, [i, self.ci(4)])],
                    E_I32
                )
                self._deopt_if(self._icmp(tag, self.ci(4), C_NE))
                let at = self._emit(
                    O_IADD,
                    T_I64,
                    [self._emit(O_IMUL, T_I64, [i, self.ci(2)]), self.ci(1)]
                )
                self._validate(self._emit(O_OLOAD, T_I64, [vw.ptr, at], E_I64), ri, false)
            }
            self._push_scope()
            self.range_loop(self.ci(0), vw.count, "#chk", false, Node(NodeKind.Block), each)
            self._pop_scope()
        }
    }

    fn _has_agg(self, decl: Node) -> bool {
        for record in decl.records("params") {
            let st = self.tt(param_type(record))
            if _is_agg(st) or self._ref_st(param_type(record)) != "" { return true }
        }
        for st in self._ret_sts(decl) {
            if _is_agg(st) { return true }
        }
        return false
    }
}

let _BIT_FNS: dict[str, int] = {
    "popcount": 1,
    "popcount32": 1,
    "clz": 1,
    "ctz": 1,
    "wrap_u32": 1,
    "wrap_i32": 1,
    "rotl": 2,
    "rotr": 2,
    "rotl32": 2,
    "rotr32": 2,
    "ushr": 2,
}

let _OP_TEXT: dict[OpKind, str] = {
    OpKind.Add: "+",
    OpKind.Sub: "-",
    OpKind.Mul: "*",
    OpKind.Div: "/",
}

fn comp_settle(view: _View, et: str) -> void {
    if et != "f64" and et != "i64" and et != "bool" { _unsupported(f"a comprehension of {et}") }
    view.elem = if et == "f64" { E_F64 } elif et == "i64" { E_I64 } else { E_U8 }
}

fn _cond(op: OpKind) -> int {
    if op == OpKind.Lt { return C_LT }
    if op == OpKind.Le { return C_LE }
    if op == OpKind.Gt { return C_GT }
    if op == OpKind.Ge { return C_GE }
    if op == OpKind.Eq { return C_EQ }
    return C_NE
}
