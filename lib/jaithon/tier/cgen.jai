#: C backend for the typed tier: prints functions as C with the external entry signature, as a
#: differential oracle for the arm64 backend and a ceiling when built with clang -O3.
from .ir import Func, Val, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, T_V2
from .ir import O_ARG, O_PARAM, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR, O_IXOR
from .ir import O_ISHL, O_ISHR, O_INEG, O_IMIN, O_IMAX, O_IDIVF, O_IMODF, O_FADD, O_FSUB
from .ir import O_FMUL, O_FDIV, O_FNEG, O_FABS, O_FSQRT, O_FMIN, O_FMAX, O_FFLOOR, O_FCEIL
from .ir import O_GEMM, O_FMA
from .ir import O_FTRUNC, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL, O_LOAD, O_STORE, O_CALL
from .ir import O_OLOAD, O_OSTORE
from .ir import O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO, O_INDEX, O_F2I, O_ABSO
from .ir import O_UCHK, O_COPY, O_VLOAD, O_VSTORE, O_VADD, O_VSUB, O_VMUL, O_VDIV, O_VSPLAT
from .ir import O_VPACK, O_VLANE, O_VMULL, O_VNEG, O_VSQRT, O_FRND, O_EXT, O_F2IS, O_ISHRU
from .ir import E_F32, E_I32, E_U32, E_B8, T_F32, T_V4, O_FEXT
from .ir import O_CCALL, O_POPCNT, O_CLZ, O_CTZ, O_ROR, O_SALLOC
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET
from .ir import S_INDEX, S_OVERFLOW, S_IDIV0, S_F2I, OV_ADD, OV_SUB, OV_MUL, OV_FLOORDIV, OV_NEG

let _CTY: list[str] = [
    "void",
    "int64_t",
    "double",
    "int64_t",
    "char *",
    "tier_v2",
    "float",
    "tier_v4",
]

#: The C prelude every emitted unit needs once.
pub let C_PRELUDE: str = "#include <stdint.h>\n#include <string.h>\n#include <math.h>\ntypedef double tier_v2 __attribute__((vector_size(16)));\ntypedef float tier_v4 __attribute__((vector_size(16)));\nstatic inline double tier_f(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }\nstatic inline int64_t tier_fdiv(int64_t x, int64_t y) { int64_t q = x / y, r = x % y; if (r != 0 && ((r < 0) != (y < 0))) q -= 1; return q; }\nstatic inline int64_t tier_fmod(int64_t x, int64_t y) { int64_t r = x % y; if (r != 0 && ((r < 0) != (y < 0))) r += y; return r; }\n"

fn _cop(cond: int) -> str {
    if cond == C_EQ { return "==" }
    if cond == C_NE { return "!=" }
    if cond == C_GE { return ">=" }
    if cond == C_LT { return "<" }
    if cond == C_GT { return ">" }
    return "<="
}

fn _hex(bits: int) -> str {
    let digits = "0123456789abcdef"
    var out = ""
    for k in 0..16 {
        let nib = bits >> (15 - k) * 4 & 15
        out += digits[nib]
    }
    return "0x" + out + "ULL"
}

fn _elem(ty: int, kind: int = 0) -> str {
    if kind == E_F32 { return "float" }
    if kind == E_I32 { return "int32_t" }
    if kind == E_U32 { return "uint32_t" }
    if kind == 7 { return "uint8_t" }
    if ty == T_F64 { return "double" }
    if ty == T_F32 { return "float" }
    if ty == T_BOOL { return "uint8_t" }
    return "int64_t"
}

#: The C text of `fns`, one function per entry named `<prefix><index>`.
pub fn emit_c(f: Func, names: list[str]) -> str {
    return emit_unit([f], "tier_fn_")
}

#: The C text of a whole unit; function k is `<prefix>k`.
pub fn emit_unit(fns: list[Func], prefix: str) -> str { return emit_unit_with(fns, prefix, {}) }

#: `emit_unit`, with the body of function k replaced by `bodies[k]` when it has an entry.
pub fn emit_unit_with(fns: list[Func], prefix: str, bodies: dict[int, str]) -> str {
    var out: list[str] = []
    for k in 0..fns.len() {
        out.push(f"int64_t {prefix}{k}(const int64_t *xs, const double *ds, int64_t *out);")
    }
    for (k, f) in fns.enumerate() {
        if k in bodies {
            out.push(
                f"int64_t {prefix}{k}(const int64_t *xs, const double *ds, int64_t *out) {{ (void)xs; (void)ds; (void)out; {bodies[k]} }}"
            )
        } else {
            out.push(_function(f, f"{prefix}{k}", prefix))
        }
    }
    return "\n".join(out) + "\n"
}

fn _function(f: Func, name: str, prefix: str) -> str {
    var out: list[str] = [f"int64_t {name}(const int64_t *xs, const double *ds, int64_t *out) {{"]
    out.push(
        "    int64_t cx[64]; double cd[64]; int64_t cr[16]; int64_t st; (void)cx; (void)cd; (void)cr; (void)st;"
    )
    for b in f.blocks {
        if b.dead { continue }
        for p in b.params { out.push(f"    {_CTY[f.vals[p].ty]} v{p};") }
        for i in b.insts {
            let v = f.vals[i]
            if v.ty != T_VOID { out.push(f"    {_CTY[v.ty]} v{i};") }
            if v.op == O_SALLOC { out.push(f"    int64_t sa{i}[{v.imm}];") }
        }
    }
    var first = true
    for b in f.blocks {
        if b.dead { continue }
        if not first { out.push(f"  b{b.id}:;") }
        first = false
        for i in b.insts { out.push("    " + _inst(f, f.vals[i], prefix)) }
        if b.kind == K_RET {
            var ki = 0
            var kf = 0
            var parts = ""
            for r in b.rets {
                if f.vals[r].ty == T_F64 {
                    parts += f"{{ double t = {_ref(f, r)}; memcpy(&out[{8 + kf}], &t, 8); }} "
                    kf += 1
                } else {
                    parts += f"out[{ki}] = {_ref(f, r)}; "
                    ki += 1
                }
            }
            out.push(f"    {parts}return 0;")
        } elif b.kind == K_JMP {
            out.push("    " + _jump(f, b.succ[0], b.succ_args[0]))
        } else {
            out.push(f"    if ({_ref(f, b.cond)}) {{ {_jump(f, b.succ[0], b.succ_args[0])} }}")
            out.push("    " + _jump(f, b.succ[1], b.succ_args[1]))
        }
    }
    out.push("}")
    return "\n".join(out)
}

fn _jump(f: Func, target: int, args: list[int]) -> str {
    let params = f.blocks[target].params
    var text = "{ "
    for (k, a) in args.enumerate() { text += f"{_CTY[f.vals[a].ty]} t{k} = {_ref(f, a)}; " }
    for (k, p) in params.enumerate() { text += f"v{p} = t{k}; " }
    return text + f"goto b{target}; }}"
}

fn _ref(f: Func, id: int) -> str {
    let v = f.vals[id]
    if v.op == O_CI { return f"((int64_t){v.imm}LL)" }
    if v.op == O_CF and v.ty == T_F32 { return f"((float)tier_f({_hex(v.imm)}))" }
    if v.op == O_CF { return f"tier_f({_hex(v.imm)})" }
    return f"v{id}"
}

fn _flush(f: Func, v: Val) -> str {
    var s = ""
    var k = 0
    while k < v.flush.len() {
        let ty = f.vals[v.flush[k + 2]].ty
        s += f"(({_elem(ty, v.flush[k + 3])} *){_ref(f, v.flush[k])})[{_ref(f, v.flush[k + 1])}] = {_ref(f, v.flush[k + 2])}; "
        k += 4
    }
    return s
}

fn _trap(f: Func, v: Val, status: int, payload: str) -> str {
    return f"{{ {_flush(f, v)}{payload}return {status}; }}"
}

let _UNORD_C: list[str] = [">=", ">", "<="]

let _HELPER_C: list[str] = ["", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log"]

fn _low(bits: int) -> str { return if bits == 32 { " & 0xFFFFFFFFull" } else { "" } }

fn _inst(f: Func, v: Val, prefix: str) -> str {
    let op = v.op
    let a = v.args
    let id = v.id
    fn r(k: int) -> str { return _ref(f, a[k]) }
    fn i(k: int) -> str {
        return if f.vals[a[k]].ty == T_PTR { f"(int64_t)(intptr_t){r(k)}" } else { r(k) }
    }
    if op == O_CI or op == O_CF or op == O_PARAM { return f"/* v{id} */" }
    if op == O_ARG {
        if v.ty == T_F64 { return f"v{id} = ds[{v.imm - 1000}];" }
        if v.ty == T_PTR { return f"v{id} = (char *)(intptr_t)xs[{v.imm}];" }
        return f"v{id} = xs[{v.imm}];"
    }
    if op == O_COPY { return f"v{id} = {r(0)};" }
    if op == O_IADD and v.ty == T_PTR {
        return f"v{id} = (char *)((uintptr_t){r(0)} + (uintptr_t){r(1)});"
    }
    if op == O_IADD { return f"v{id} = (int64_t)((uint64_t){i(0)} + (uint64_t){i(1)});" }
    if op == O_ISUB { return f"v{id} = (int64_t)((uint64_t){i(0)} - (uint64_t){i(1)});" }
    if op == O_IMUL { return f"v{id} = (int64_t)((uint64_t){r(0)} * (uint64_t){r(1)});" }
    if op == O_IAND { return f"v{id} = {r(0)} & {r(1)};" }
    if op == O_IOR { return f"v{id} = {r(0)} | {r(1)};" }
    if op == O_IXOR { return f"v{id} = {r(0)} ^ {r(1)};" }
    if op == O_ISHL { return f"v{id} = (int64_t)((uint64_t){r(0)} << ({r(1)} & 63));" }
    if op == O_ISHR { return f"v{id} = {r(0)} >> ({r(1)} & 63);" }
    if op == O_INEG { return f"v{id} = (int64_t)(0 - (uint64_t){r(0)});" }
    if op == O_NOT { return f"v{id} = !{r(0)};" }
    if op == O_IMIN { return f"v{id} = {r(1)} < {r(0)} ? {r(1)} : {r(0)};" }
    if op == O_IMAX { return f"v{id} = {r(1)} > {r(0)} ? {r(1)} : {r(0)};" }
    if op == O_FMIN { return f"v{id} = {r(1)} < {r(0)} ? {r(1)} : {r(0)};" }
    if op == O_FMAX { return f"v{id} = {r(1)} > {r(0)} ? {r(1)} : {r(0)};" }
    if op == O_SEL { return f"v{id} = {r(0)} ? {r(1)} : {r(2)};" }
    if op == O_IDIVF { return f"v{id} = tier_fdiv({r(0)}, {r(1)});" }
    if op == O_IMODF { return f"v{id} = tier_fmod({r(0)}, {r(1)});" }
    if op == O_FADD { return f"v{id} = {r(0)} + {r(1)};" }
    if op == O_FSUB { return f"v{id} = {r(0)} - {r(1)};" }
    if op == O_FMUL { return f"v{id} = {r(0)} * {r(1)};" }
    if op == O_FDIV { return f"v{id} = {r(0)} / {r(1)};" }
    if op == O_FNEG { return f"v{id} = -{r(0)};" }
    if op == O_FABS { return f"v{id} = fabs({r(0)});" }
    if op == O_FSQRT { return f"v{id} = sqrt({r(0)});" }
    if op == O_FFLOOR { return f"v{id} = floor({r(0)});" }
    if op == O_FCEIL { return f"v{id} = ceil({r(0)});" }
    if op == O_FTRUNC { return f"v{id} = trunc({r(0)});" }
    if op == O_I2F { return f"v{id} = (double){r(0)};" }
    if op == O_FRND and v.ty == T_F32 { return f"v{id} = (float){r(0)};" }
    if op == O_FRND { return f"v{id} = (double)(float){r(0)};" }
    if op == O_FEXT { return f"v{id} = (double){r(0)};" }
    if op == O_ISHRU { return f"v{id} = (int64_t)((uint64_t){r(0)} >> ({r(1)} & 63));" }
    if op == O_EXT {
        let w = v.imm & 63
        let cty = if v.imm < 64 { f"int{w}_t" } else { f"uint{w}_t" }
        return f"v{id} = (int64_t)({cty}){r(0)};"
    }
    if op == O_F2IS and v.imm == 1 {
        return f"v{id} = !({r(0)} > 0.0) ? 0 : {r(0)} >= 4294967295.0 ? 4294967295LL : (int64_t)(uint32_t){r(0)};"
    }
    if op == O_F2IS {
        return f"v{id} = {r(0)} != {r(0)} ? 0 : {r(0)} >= 2147483647.0 ? 2147483647LL : {r(0)} <= -2147483648.0 ? -2147483648LL : (int64_t)(int32_t){r(0)};"
    }
    if op == O_FCMP and v.imm == 6 { return f"v{id} = isnan({r(0)}) || isnan({r(1)});" }
    if op == O_FCMP and v.imm >= 7 and v.imm <= 9 {
        return f"v{id} = !({r(0)} {_UNORD_C[v.imm - 7]} {r(1)});"
    }
    if op == O_FCMP { return f"v{id} = {r(0)} {_cop(v.imm)} {r(1)};" }
    if op == O_ICMP { return f"v{id} = {i(0)} {_cop(v.imm)} {i(1)};" }
    if op == O_LOAD or op == O_OLOAD { return f"v{id} = (({_elem(v.ty, v.imm)} *){r(0)})[{r(1)}];" }
    if op == O_STORE or op == O_OSTORE {
        let ty = f.vals[a[2]].ty
        return f"(({_elem(ty, v.imm)} *){r(0)})[{r(1)}] = {r(2)};"
    }
    if op == O_INDEX {
        let fail = _trap(
            f,
            v,
            S_INDEX,
            f"out[0] = {r(0)}; out[1] = {r(1)}; out[2] = {if v.elem == E_B8 { 1 } else { 0 }}; "
        )
        return f"v{id} = {r(0)}; if ((uint64_t)v{id} >= (uint64_t){r(1)}) {{ if (v{id} < 0 && v{id} + {r(1)} >= 0) v{id} += {r(1)}; else {fail} }}"
    }
    if op == O_ADDO or op == O_SUBO or op == O_MULO {
        let fn_name = if op == O_ADDO { "add" } elif op == O_SUBO { "sub" } else { "mul" }
        let code = if op == O_ADDO {
            OV_ADD
        } elif op == O_SUBO {
            OV_SUB
        } elif v.imm == 5 {
            5
        } else {
            OV_MUL
        }
        return f"if (__builtin_{fn_name}_overflow({r(0)}, {r(1)}, &v{id})) {_trap(f, v, S_OVERFLOW, f"out[0] = {code}; ")}"
    }
    if op == O_NEGO {
        return f"if ({r(0)} == INT64_MIN) {_trap(f, v, S_OVERFLOW, f"out[0] = {OV_NEG}; ")} v{id} = -{r(0)};"
    }
    if op == O_ABSO {
        let code = if v.imm == 1 { 6 } else { 7 }
        return f"if ({r(0)} == INT64_MIN) {_trap(f, v, S_OVERFLOW, f"out[0] = {code}; ")} v{id} = {r(0)} < 0 ? -{r(0)} : {r(0)};"
    }
    if op == O_DIVO or op == O_MODO {
        let z = _trap(f, v, S_IDIV0, "")
        let ov = _trap(f, v, S_OVERFLOW, f"out[0] = {OV_FLOORDIV}; ")
        if op == O_DIVO {
            return f"if ({r(1)} == 0) {z} if ({r(0)} == INT64_MIN && {r(1)} == -1) {ov} v{id} = tier_fdiv({r(0)}, {r(1)});"
        }
        return f"if ({r(1)} == 0) {z} v{id} = ({r(1)} == -1) ? 0 : tier_fmod({r(0)}, {r(1)});"
    }
    if op == O_F2I {
        let fail = _trap(f, v, S_F2I, f"{{ double t = {r(0)}; memcpy(&out[8], &t, 8); }} ")
        return f"if (!({r(0)} < 9223372036854775808.0 && {r(0)} >= -9223372036854775808.0)) {fail} v{id} = (int64_t){r(0)};"
    }
    if op == O_UCHK {
        var payload = ""
        var ki = 0
        for x in a[1:] {
            if f.vals[x].ty == T_F64 {
                payload += f"{{ double t = {_ref(f, x)}; memcpy(&out[8], &t, 8); }} "
            } else {
                payload += f"out[{ki}] = {_ref(f, x)}; "
                ki += 1
            }
        }
        return f"if ({r(0)}) {_trap(f, v, v.imm, payload)}"
    }
    if op == O_GEMM { return f"v{id} = 1;" }
    if op == O_FMA and v.ty == T_F32 {
        if v.imm == 1 { return f"v{id} = fmaf(-{r(0)}, {r(1)}, {r(2)});" }
        if v.imm == 2 { return f"v{id} = fmaf({r(0)}, {r(1)}, -{r(2)});" }
        return f"v{id} = fmaf({r(0)}, {r(1)}, {r(2)});"
    }
    if op == O_FMA {
        if v.imm == 1 { return f"v{id} = fma(-{r(0)}, {r(1)}, {r(2)});" }
        if v.imm == 2 { return f"v{id} = fma({r(0)}, {r(1)}, -{r(2)});" }
        return f"v{id} = fma({r(0)}, {r(1)}, {r(2)});"
    }
    if op == O_CALL {
        var s = "{ "
        var ki = 0
        var kf = 0
        for x in a {
            let ty = f.vals[x].ty
            if ty == T_F64 {
                s += f"cd[{kf}] = {_ref(f, x)}; "
                kf += 1
            } elif ty == T_PTR {
                s += f"cx[{ki}] = (int64_t)(intptr_t){_ref(f, x)}; "
                ki += 1
            } else {
                s += f"cx[{ki}] = {_ref(f, x)}; "
                ki += 1
            }
        }
        s += f"st = {prefix}{v.imm}(cx, cd, cr); if (st != 0) {{ {_flush(f, v)}memcpy(out, cr, sizeof cr); return st; }} "
        if v.ty == T_F64 {
            s += f"memcpy(&v{id}, &cr[8], 8); "
        } elif v.ty != T_VOID {
            s += f"v{id} = cr[0]; "
        }
        return s + "}"
    }
    if op == O_CCALL {
        var cargs: list[str] = []
        for k in 0..a.len() { cargs.push(r(k)) }
        return f"v{id} = {_HELPER_C[v.imm]}({', '.join(cargs)});"
    }
    if op == O_POPCNT { return f"v{id} = __builtin_popcountll((uint64_t){r(0)}{_low(v.imm)});" }
    if op == O_CLZ and v.imm == 32 {
        return f"v{id} = (uint32_t){r(0)} == 0 ? 32 : __builtin_clz((uint32_t){r(0)});"
    }
    if op == O_CLZ { return f"v{id} = {r(0)} == 0 ? 64 : __builtin_clzll((uint64_t){r(0)});" }
    if op == O_CTZ and v.imm == 32 {
        return f"v{id} = (uint32_t){r(0)} == 0 ? 32 : __builtin_ctz((uint32_t){r(0)});"
    }
    if op == O_CTZ { return f"v{id} = {r(0)} == 0 ? 64 : __builtin_ctzll((uint64_t){r(0)});" }
    if op == O_ROR and v.imm == 32 {
        return f"{{ uint32_t x = (uint32_t){r(0)}; unsigned k = (unsigned){r(1)} & 31; v{id} = (int64_t)(uint32_t)(k ? (x >> k) | (x << (32 - k)) : x); }}"
    }
    if op == O_ROR {
        return f"{{ uint64_t x = (uint64_t){r(0)}; unsigned k = (unsigned){r(1)} & 63; v{id} = (int64_t)(k ? (x >> k) | (x << (64 - k)) : x); }}"
    }
    if op == O_SALLOC { return f"memset(sa{id}, 0, sizeof sa{id}); v{id} = (char *)sa{id};" }
    if op == O_VLOAD and v.ty == T_V4 { return f"memcpy(&v{id}, ((float *){r(0)}) + {r(1)}, 16);" }
    if op == O_VSTORE and f.vals[a[2]].ty == T_V4 {
        return f"{{ tier_v4 t = {r(2)}; memcpy(((float *){r(0)}) + {r(1)}, &t, 16); }}"
    }
    if op == O_VLOAD { return f"memcpy(&v{id}, ((double *){r(0)}) + {r(1)}, 16);" }
    if op == O_VSTORE {
        return f"{{ tier_v2 t = {r(2)}; memcpy(((double *){r(0)}) + {r(1)}, &t, 16); }}"
    }
    if op == O_VSQRT and v.ty == T_V4 {
        return f"v{id} = (tier_v4){{sqrtf({r(0)}[0]), sqrtf({r(0)}[1]), sqrtf({r(0)}[2]), sqrtf({r(0)}[3])}};"
    }
    if op == O_VSPLAT and v.ty == T_V4 {
        return f"v{id} = (tier_v4){{{r(0)}, {r(0)}, {r(0)}, {r(0)}}};"
    }
    if op == O_VADD { return f"v{id} = {r(0)} + {r(1)};" }
    if op == O_VSUB { return f"v{id} = {r(0)} - {r(1)};" }
    if op == O_VMUL { return f"v{id} = {r(0)} * {r(1)};" }
    if op == O_VDIV { return f"v{id} = {r(0)} / {r(1)};" }
    if op == O_VNEG { return f"v{id} = -{r(0)};" }
    if op == O_VSQRT { return f"v{id} = (tier_v2){{sqrt({r(0)}[0]), sqrt({r(0)}[1])}};" }
    if op == O_VMULL and (f.vals[a[1]].ty == T_F64 or f.vals[a[1]].ty == T_F32) {
        return f"v{id} = {r(0)} * {r(1)};"
    }
    if op == O_VMULL { return f"v{id} = {r(0)} * {r(1)}[{v.imm}];" }
    if op == O_VSPLAT { return f"v{id} = (tier_v2){{{r(0)}, {r(0)}}};" }
    if op == O_VPACK { return f"v{id} = (tier_v2){{{r(0)}, {r(1)}}};" }
    if op == O_VLANE { return f"v{id} = {r(0)}[{v.imm}];" }
    throw ValueError(f"tier: no C lowering for {f.show(id)}")
    return ""
}
