#: MSL backend for `@kernel` functions: the per-thread typed SSA printed as one Metal kernel,
#: blocks as cases of a dispatch loop (MSL has no goto), with safe math and no contraction.
from .ir import Func, Val, T_VOID, T_I64, T_F64, T_BOOL, T_PTR
from .ir import O_ARG, O_PARAM, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR, O_IXOR
from .ir import O_ISHL, O_ISHR, O_ISHRU, O_INEG, O_IMIN, O_IMAX, O_IDIVF, O_IMODF, O_FADD, O_FSUB
from .ir import O_FMUL, O_FDIV, O_FNEG, O_FABS, O_FSQRT, O_FMIN, O_FMAX, O_FFLOOR, O_FCEIL
from .ir import O_FTRUNC, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL, O_LOAD, O_STORE, O_COPY
from .ir import O_DIVO, O_MODO, O_INDEX, O_UCHK, O_FRND, O_EXT, O_F2IS, O_ATOM, O_NOP
from .ir import E_F32, E_I32, E_U32, K_JMP, K_BR, K_RET, C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, C_UO
from .ir import S_INDEX, S_IDIV0

#: Error codes a kernel leaves in its first error word.
pub const ERR_INDEX: int = 1
pub const ERR_DIV0: int = 2
pub const ERR_OTHER: int = 3

let _PRELUDE: str = """#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
static inline long jfdiv(long a, long b) { long q = a / b; return (q * b != a && ((a < 0) != (b < 0))) ? q - 1 : q; }
static inline long jfmod(long a, long b) { long r = a % b; return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r; }
static inline float jftz(float x) { uint b = as_type<uint>(x); return (b & 0x7f800000u) == 0u ? as_type<float>(b & 0x80000000u) : x; }
static inline int jf2i(float x) { return isnan(x) ? 0 : x >= 2147483647.0f ? 2147483647 : x <= -2147483648.0f ? (-2147483647 - 1) : (int)x; }
static inline uint jf2u(float x) { return !(x > 0.0f) ? 0u : x >= 4294967295.0f ? 4294967295u : (uint)x; }
static inline void jfail(device atomic_uint* e, uint code, long a, long b, uint at) {
    uint z = 0;
    while (!atomic_compare_exchange_weak_explicit(&e[0], &z, code, memory_order_relaxed, memory_order_relaxed) && z == 0) {}
    if (z == 0) {
        atomic_store_explicit(&e[1], (uint)a, memory_order_relaxed);
        atomic_store_explicit(&e[2], (uint)b, memory_order_relaxed);
        atomic_store_explicit(&e[3], at, memory_order_relaxed);
    }
}
static inline float jfatom(device atomic_uint* p, float v, int kind, float cmp) {
    uint old = atomic_load_explicit(p, memory_order_relaxed);
    while (true) {
        float o = as_type<float>(old);
        float n = kind == 0 ? o + v : kind == 1 ? (v < o ? v : o) : kind == 2 ? (v > o ? v : o) : (o == cmp ? v : o);
        if (kind == 3 && o != cmp) return o;
        if (atomic_compare_exchange_weak_explicit(p, &old, as_type<uint>(n), memory_order_relaxed, memory_order_relaxed)) return o;
    }
}
"""

#: The MSL for kernel `f`, named `entry`. `pwords` lists the arguments in order as
#: `(value, kind)`: `ptr` binds the next buffer, `f`/`i`/`u` the next parameter word.
pub fn emit_msl(f: Func, pwords: list[tuple[int, str]], entry: str) -> str {
    return _Msl(f, pwords).text(entry)
}

class _Msl {
    pub var f: Func
    pub var bufs: dict[int, int]
    pub var buf_kind: list[int]
    pub var words: dict[int, tuple[int, str]]
    pub var nwords: int
    pub var lines: list[str]
    pub var ity: dict[int, str]

    pub fn init(self, f: Func, pwords: list[tuple[int, str]]) {
        self.f = f
        self.bufs = {}
        self.buf_kind = []
        self.words = {}
        self.nwords = 0
        self.lines = []
        self.ity = {}
        for (v, kind) in pwords {
            if kind == "ptr" {
                self.bufs[v] = self.buf_kind.len()
                self.buf_kind.push(E_F32)
            } else {
                self.words[v] = (self.nwords, kind)
                self.nwords += 1
            }
        }
        for blk in f.blocks {
            if blk.dead { continue }
            for i in blk.insts {
                let x = f.vals[i]
                if (x.op == O_LOAD or x.op == O_STORE or x.op == O_ATOM) and x.args[0] in self.bufs {
                    let k = if x.op == O_ATOM { x.elem } else { x.imm }
                    self.buf_kind[self.bufs[x.args[0]]] = if k == E_F32 { E_F32 } else { E_I32 }
                }
            }
        }
    }

    #: True when `id` is a 32-bit signed value or a constant that fits one.
    pub fn narrow(self, id: int) -> bool {
        let v = self.f.vals[id]
        if v.op == O_CI { return v.imm >= -2147483648 and v.imm <= 2147483647 }
        return v.ty == T_I64 and self.int_type(id) == "int"
    }

    pub fn ctype(self, id: int) -> str {
        let v = self.f.vals[id]
        if v.ty == T_F64 { return "float" }
        if v.ty == T_BOOL { return "bool" }
        return self.int_type(id)
    }

    pub fn int_type(self, id: int) -> str {
        if id in self.ity { return self.ity[id] }
        let v = self.f.vals[id]
        var t = "long"
        if v.op == O_EXT {
            t = if v.imm < 64 { "int" } else { "uint" }
        } elif v.op == O_ARG {
            if v.imm >= 2000 {
                t = "int"
            } elif id in self.words {
                let (_w, kind) = self.words[id]
                t = if kind == "u" { "uint" } else { "int" }
            }
        } elif v.op == O_LOAD or v.op == O_ATOM {
            let k = if v.op == O_ATOM { v.elem } else { v.imm }
            t = if k == E_U32 { "uint" } else { "int" }
        } elif v.op == O_F2IS {
            t = if v.imm == 1 { "uint" } else { "int" }
        } elif v.op == O_INDEX {
            t = if self.int_type(v.args[0]) == "int" { "int" } else { "long" }
        } elif v.op == O_PARAM {
            t = self.param_type(id)
        }
        self.ity[id] = t
        return t
    }

    #: Block parameters are `int` when every incoming value is, assumed first and checked to a fixpoint.
    pub fn param_type(self, id: int) -> str {
        if id in self.ity { return self.ity[id] }
        let f = self.f
        var params: list[int] = []
        for blk in f.blocks {
            if blk.dead { continue }
            for p in blk.params {
                if f.vals[p].ty == T_I64 { params.push(p) }
            }
        }
        for p in params { self.ity[p] = "int" }
        var changed = true
        while changed {
            changed = false
            for blk in f.blocks {
                if blk.dead { continue }
                for (k, target) in blk.succ.enumerate() {
                    let ps = f.blocks[target].params
                    for (j, a) in blk.succ_args[k].enumerate() {
                        let p = ps[j]
                        if f.vals[p].ty != T_I64 or self.ity[p] != "int" { continue }
                        let av = f.vals[a]
                        let fits = if av.op == O_CI {
                            av.imm >= -2147483648 and av.imm <= 2147483647
                        } else {
                            self.int_type(a) == "int"
                        }
                        if not fits {
                            self.ity[p] = "long"
                            changed = true
                        }
                    }
                }
            }
        }
        return self.ity[id]
    }

    pub fn ref(self, id: int) -> str {
        let v = self.f.vals[id]
        if v.op == O_CI {
            if v.ty == T_BOOL { return if v.imm != 0 { "true" } else { "false" } }
            return f"{v.imm}L"
        }
        if v.op == O_CF { return f"as_type<float>({_fbits(v.fimm)}u)" }
        if v.op == O_ARG and v.ty == T_PTR { return f"a{self.bufs[id]}" }
        return f"v{id}"
    }

    pub fn text(self, entry: str) -> str {
        let f = self.f
        f.analyze()
        var head: list[str] = []
        for (k, kind) in self.buf_kind.enumerate() {
            let t = if kind == E_F32 { "float" } else { "int" }
            head.push(f"device {t}* a{k} [[buffer({k})]]")
        }
        let nb = self.buf_kind.len()
        head.push(f"constant uint* P [[buffer({nb})]]")
        head.push(f"device atomic_uint* E [[buffer({nb + 1})]]")
        head.push("uint3 gid [[thread_position_in_grid]]")
        var out: list[str] = [_PRELUDE, f"kernel void {entry}({', '.join(head)}) {{"]
        var dims: list[int] = []
        for blk in f.blocks {
            if blk.dead { continue }
            for p in blk.params { out.push(f"    {self.ctype(p)} v{p};") }
            for i in blk.insts {
                let v = f.vals[i]
                if v.ty == T_VOID or v.op == O_NOP { continue }
                if v.op == O_ARG and v.ty == T_PTR { continue }
                out.push(f"    {self.ctype(i)} v{i};")
            }
        }
        for (id, slot) in self.words.items() {
            let (w, kind) = slot
            let v = f.vals[id]
            if v.ty == T_F64 {
                out.push(f"    v{id} = jftz(as_type<float>(P[{w}]));")
            } elif v.ty == T_BOOL {
                out.push(f"    v{id} = P[{w}] != 0;")
            } elif kind == "u" {
                out.push(f"    v{id} = P[{w}];")
            } else {
                out.push(f"    v{id} = as_type<int>(P[{w}]);")
            }
        }
        out.push(
            f"    if (gid.x >= P[{self.nwords - 3}] || gid.y >= P[{self.nwords - 2}] || gid.z >= P[{self.nwords - 1}]) return;"
        )
        for blk in f.blocks {
            if blk.dead { continue }
            for i in blk.insts {
                let v = f.vals[i]
                if v.op == O_ARG and v.imm >= 2000 {
                    let axis = ["x", "y", "z"][v.imm - 2000]
                    out.push(f"    v{i} = (int)gid.{axis};")
                }
            }
        }
        out.push(f"    uint bb = {f.rpo[0]};")
        out.push("    for (;;) {")
        out.push("        switch (bb) {")
        for b in f.rpo {
            let blk = f.blocks[b]
            out.push(f"        case {b}: {{")
            for i in blk.insts {
                let line = self.inst(i)
                if line != "" { out.push("            " + line) }
            }
            if blk.kind == K_RET {
                out.push("            return;")
            } elif blk.kind == K_JMP {
                out.push("            " + self.jump(blk.succ[0], blk.succ_args[0]))
            } elif blk.kind == K_BR {
                let t = self.jump(blk.succ[0], blk.succ_args[0])
                let e = self.jump(blk.succ[1], blk.succ_args[1])
                out.push(f"            if ({self.ref(blk.cond)}) {{ {t} }} else {{ {e} }}")
            }
            out.push("        }")
        }
        out.push("        default: return;")
        out.push("        }")
        out.push("    }")
        out.push("}")
        return "\n".join(out) + "\n"
    }

    pub fn jump(self, target: int, args: list[int]) -> str {
        let params = self.f.blocks[target].params
        var s = ""
        for (k, a) in args.enumerate() { s += f"{self.ctype(params[k])} t{k} = {self.ref(a)}; " }
        for (k, p) in params.enumerate() { s += f"v{p} = t{k}; " }
        return s + f"bb = {target}; continue;"
    }

    pub fn fail(self, code: int, a: str, b: str, at: int) -> str {
        return f"{{ jfail(E, {code}u, {a}, {b}, {at}u); return; }}"
    }

    pub fn inst(self, id: int) -> str {
        let f = self.f
        let v = f.vals[id]
        let op = v.op
        let a = v.args
        fn r(k: int) -> str { return self.ref(a[k]) }
        fn l(k: int) -> str { return f"(long)({self.ref(a[k])})" }
        fn u(k: int) -> str { return f"(ulong)({self.ref(a[k])})" }
        let d = f"v{id}"
        if op == O_CI or op == O_CF or op == O_PARAM or op == O_ARG or op == O_NOP { return "" }
        if op == O_COPY { return f"{d} = {r(0)};" }
        if op == O_IADD { return f"{d} = (long)({u(0)} + {u(1)});" }
        if op == O_ISUB { return f"{d} = (long)({u(0)} - {u(1)});" }
        if op == O_IMUL { return f"{d} = (long)({u(0)} * {u(1)});" }
        if op == O_IAND { return f"{d} = {l(0)} & {l(1)};" }
        if op == O_IOR { return f"{d} = {l(0)} | {l(1)};" }
        if op == O_IXOR { return f"{d} = {l(0)} ^ {l(1)};" }
        if op == O_ISHL { return f"{d} = (long)({u(0)} << ({r(1)} & 63));" }
        if op == O_ISHR { return f"{d} = {l(0)} >> ({r(1)} & 63);" }
        if op == O_ISHRU { return f"{d} = (long)({u(0)} >> ({r(1)} & 63));" }
        if op == O_INEG { return f"{d} = (long)(0ul - {u(0)});" }
        if op == O_IMIN { return f"{d} = {l(1)} < {l(0)} ? {r(1)} : {r(0)};" }
        if op == O_IMAX { return f"{d} = {l(1)} > {l(0)} ? {r(1)} : {r(0)};" }
        if op == O_IDIVF { return f"{d} = jfdiv({l(0)}, {l(1)});" }
        if op == O_IMODF { return f"{d} = jfmod({l(0)}, {l(1)});" }
        if op == O_DIVO or op == O_MODO {
            let fn_name = if op == O_DIVO { "jfdiv" } else { "jfmod" }
            return f"if ({r(1)} == 0) {self.fail(ERR_DIV0, l(0), "0", 0)} {d} = {fn_name}({l(0)}, {l(1)});"
        }
        if op == O_EXT {
            let w = v.imm & 63
            let t = if v.imm < 64 {
                ["", "char", "short", "", "int"][w // 8]
            } else {
                ["", "uchar", "ushort", "", "uint"][w // 8]
            }
            return f"{d} = ({self.ctype(id)})({t})({r(0)});"
        }
        if op == O_FADD { return f"{d} = {r(0)} + {r(1)};" }
        if op == O_FSUB { return f"{d} = {r(0)} - {r(1)};" }
        if op == O_FMUL { return f"{d} = {r(0)} * {r(1)};" }
        if op == O_FDIV { return f"{d} = {r(0)} / {r(1)};" }
        if op == O_FNEG { return f"{d} = -{r(0)};" }
        if op == O_FABS { return f"{d} = fabs({r(0)});" }
        if op == O_FSQRT { return f"{d} = sqrt({r(0)});" }
        if op == O_FFLOOR { return f"{d} = floor({r(0)});" }
        if op == O_FCEIL { return f"{d} = ceil({r(0)});" }
        if op == O_FTRUNC { return f"{d} = trunc({r(0)});" }
        if op == O_FRND { return f"{d} = {r(0)};" }
        if op == O_FMIN { return f"{d} = {r(1)} < {r(0)} ? {r(1)} : {r(0)};" }
        if op == O_FMAX { return f"{d} = {r(1)} > {r(0)} ? {r(1)} : {r(0)};" }
        if op == O_I2F { return f"{d} = (float)({r(0)});" }
        if op == O_F2IS { return f"{d} = {if v.imm == 1 { "jf2u" } else { "jf2i" }}({r(0)});" }
        if op == O_NOT { return f"{d} = !{r(0)};" }
        if op == O_SEL { return f"{d} = {r(0)} ? {r(1)} : {r(2)};" }
        if op == O_FCMP and v.imm == C_UO { return f"{d} = isnan({r(0)}) || isnan({r(1)});" }
        if op == O_FCMP { return f"{d} = {r(0)} {_cop(v.imm)} {r(1)};" }
        if op == O_ICMP and self.narrow(a[0]) and self.narrow(a[1]) {
            return f"{d} = {r(0)} {_cop(v.imm)} {r(1)};"
        }
        if op == O_ICMP { return f"{d} = {l(0)} {_cop(v.imm)} {l(1)};" }
        if op == O_INDEX and self.int_type(id) == "int" {
            let fail = self.fail(ERR_INDEX, l(0), l(1), 0)
            return f"{d} = {r(0)}; if ({d} < 0) {d} += (int){r(1)}; if ((uint){d} >= (uint){r(1)}) {fail}"
        }
        if op == O_INDEX {
            let fail = self.fail(ERR_INDEX, l(0), l(1), 0)
            return f"{d} = {r(0)}; if ({d} < 0) {d} += {r(1)}; if ((ulong){d} >= {u(1)}) {fail}"
        }
        if op == O_UCHK { return f"if ({r(0)}) {self.fail(ERR_OTHER, "0", "0", v.imm)}" }
        if op == O_LOAD and v.imm == E_F32 { return f"{d} = jftz({r(0)}[{r(1)}]);" }
        if op == O_LOAD {
            let cast = if v.imm == E_U32 { "(uint)" } else { "" }
            return f"{d} = {cast}{r(0)}[{r(1)}];"
        }
        if op == O_STORE {
            let ty = if v.imm == E_F32 { "float" } else { "int" }
            return f"{r(0)}[{r(1)}] = ({ty})({r(2)});"
        }
        if op == O_ATOM {
            let p = f"&{r(0)}[{r(1)}]"
            if v.elem == E_F32 {
                let cmp = if v.imm == 3 { r(2) } else { "0.0f" }
                let val = if v.imm == 3 { r(3) } else { r(2) }
                return f"{d} = jftz(jfatom((device atomic_uint*){p}, {val}, {v.imm}, {cmp}));"
            }
            let at = if v.elem == E_U32 { "atomic_uint" } else { "atomic_int" }
            let t = if v.elem == E_U32 { "uint" } else { "int" }
            let ptr = f"(device {at}*){p}"
            if v.imm == 3 {
                return f"{{ {t} e = ({t})({r(2)}); while (!atomic_compare_exchange_weak_explicit({ptr}, &e, ({t})({r(3)}), memory_order_relaxed, memory_order_relaxed) && e == ({t})({r(2)})) {{}} {d} = e; }}"
            }
            let name = ["add", "min", "max"][v.imm]
            return f"{d} = atomic_fetch_{name}_explicit({ptr}, ({t})({r(2)}), memory_order_relaxed);"
        }
        throw ValueError(f"tier: no MSL lowering for {f.show(id)}")
        return ""
    }
}

fn _fbits(x: float) -> int {
    let b: bytes = __prim__.pack_params("f", [x])
    return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24
}

fn _cop(c: int) -> str {
    if c == C_EQ { return "==" }
    if c == C_NE { return "!=" }
    if c == C_LT { return "<" }
    if c == C_LE { return "<=" }
    if c == C_GT { return ">" }
    return ">="
}
