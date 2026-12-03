#: C backend for the typed tier: prints a function as C, as a differential oracle for the
#: arm64 backend and as a ceiling measurement when built with clang -O3 -ffp-contract=off.
from jaithon.compile.jaic.bits import float_bits
from .ir import Func, Val, T_VOID, T_F64, T_PTR
from .ir import O_ARG, O_CONST_I, O_CONST_F, O_IADD, O_ISUB, O_IMUL, O_IAND
from .ir import O_IOR, O_IXOR, O_ISHL, O_INEG, O_FADD, O_FSUB, O_FMUL, O_FDIV
from .ir import O_FNEG, O_I2F, O_ICMP, O_FCMP, O_LOAD, O_STORE, O_GUARD
from .ir import O_VLOAD, O_VSTORE, O_VFADD, O_VFMUL_S, O_VZERO, O_VDUP, O_VLANE, O_VPACK, O_VFSUB, O_VFMUL
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, K_JMP, K_RET

let _CTY: list[str] = ["void", "int64_t", "double", "_Bool", "double *", "tier_v2"]

#: The C prelude every emitted function needs once per translation unit.
pub let C_PRELUDE: str = "#include <stdint.h>\n#include <string.h>\ntypedef struct { int64_t status; int64_t bits; } TierRet;\ntypedef double tier_v2 __attribute__((vector_size(16)));\nstatic inline double tier_f(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }\n"

fn _cop(cond: int) -> str {
    if cond == C_EQ { return "==" }
    if cond == C_NE { return "!=" }
    if cond == C_GE { return ">=" }
    if cond == C_LT { return "<" }
    if cond == C_GT { return ">" }
    return "<="
}

fn _bin(op: int) -> str {
    if op == O_IADD or op == O_FADD or op == O_VFADD { return "+" }
    if op == O_ISUB or op == O_FSUB or op == O_VFSUB { return "-" }
    if op == O_IMUL or op == O_FMUL or op == O_VFMUL { return "*" }
    if op == O_FDIV { return "/" }
    if op == O_IAND { return "&" }
    if op == O_IOR { return "|" }
    if op == O_IXOR { return "^" }
    if op == O_ISHL { return "<<" }
    return ">>"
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

#: The C text of `f`, a function returning `TierRet` with int arguments then float arguments.
pub fn emit_c(f: Func) -> str {
    var ints = 0
    var floats = 0
    for c in f.sig {
        if c == "L" { ints += 2 } elif c == "I" { ints += 1 } else { floats += 1 }
    }
    var params: list[str] = []
    for k in 0..ints { params.push(f"int64_t x{k}") }
    for k in 0..floats { params.push(f"double d{k}") }
    var out: list[str] = [f"TierRet {f.name}({', '.join(params)}) {{"]
    var live: set[int] = set()
    for b in f.blocks {
        for p in b.params { live.add(p) }
        for i in b.insts { live.add(i) }
    }
    for v in f.vals {
        if v.id in live and v.ty != T_VOID { out.push(f"    {_CTY[v.ty]} v{v.id};") }
    }
    for b in f.blocks {
        out.push(f"  b{b.id}:;")
        for i in b.insts { out.push("    " + _inst(f.vals[i])) }
        if b.kind == K_RET {
            if b.ret < 0 {
                out.push("    return (TierRet){0, 0};")
            } elif f.vals[b.ret].ty == T_F64 {
                out.push(
                    f"    {{ TierRet r = {{0, 0}}; memcpy(&r.bits, &v{b.ret}, 8); return r; }}"
                )
            } else {
                out.push(f"    return (TierRet){{0, (int64_t)v{b.ret}}};")
            }
        } elif b.kind == K_JMP {
            out.push("    " + _jump(f, b.succ[0], b.succ_args[0]))
        } else {
            out.push(f"    if (v{b.cond}) {{ {_jump(f, b.succ[0], b.succ_args[0])} }}")
            out.push("    " + _jump(f, b.succ[1], b.succ_args[1]))
        }
    }
    out.push("}")
    return "\n".join(out) + "\n"
}

fn _jump(f: Func, target: int, args: list[int]) -> str {
    let params = f.blocks[target].params
    var text = "{ "
    for (k, a) in args.enumerate() { text += f"{_CTY[f.vals[a].ty]} t{k} = v{a}; " }
    for (k, p) in params.enumerate() { text += f"v{p} = t{k}; " }
    return text + f"goto b{target}; }}"
}

fn _inst(v: Val) -> str {
    let op = v.op
    let a = v.args
    if op == O_ARG {
        if v.ty == T_F64 { return f"v{v.id} = d{v.imm - 100};" }
        if v.ty == T_PTR { return f"v{v.id} = (double *)(intptr_t)x{v.imm};" }
        return f"v{v.id} = x{v.imm};"
    }
    if op == O_CONST_I { return f"v{v.id} = (int64_t){v.imm}LL;" }
    if op == O_CONST_F { return f"v{v.id} = tier_f({_hex(float_bits(v.fimm))});" }
    if op == O_INEG or op == O_FNEG { return f"v{v.id} = -v{a[0]};" }
    if op == O_I2F { return f"v{v.id} = (double)v{a[0]};" }
    if op == O_ICMP or op == O_FCMP { return f"v{v.id} = v{a[0]} {_cop(v.imm)} v{a[1]};" }
    if op == O_LOAD { return f"v{v.id} = v{a[0]}[v{a[1]}];" }
    if op == O_STORE { return f"v{a[0]}[v{a[1]}] = v{a[2]};" }
    if op == O_GUARD { return f"if (!v{a[0]}) return (TierRet){{1, 0}};" }
    if op == O_VLOAD { return f"memcpy(&v{v.id}, v{a[0]} + v{a[1]}, 16);" }
    if op == O_VSTORE { return f"memcpy(v{a[0]} + v{a[1]}, &v{a[2]}, 16);" }
    if op == O_VFMUL_S { return f"v{v.id} = v{a[0]} * v{a[1]};" }
    if op == O_VPACK { return f"v{v.id} = (tier_v2){{v{a[0]}, v{a[1]}}};" }
    if op == O_VZERO { return f"v{v.id} = (tier_v2){{0.0, 0.0}};" }
    if op == O_VDUP { return f"v{v.id} = (tier_v2){{v{a[0]}, v{a[0]}}};" }
    if op == O_VLANE { return f"v{v.id} = v{a[0]}[{v.imm}];" }
    return f"v{v.id} = v{a[0]} {_bin(op)} v{a[1]};"
}
