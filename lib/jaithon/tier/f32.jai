#: Native float32 for the typed tier: the builder's float32 arithmetic (a double operation
#: rounded after each step) becomes single-precision `T_F32` operations with the same bits.
from .ir import Func, Val, T_F64, T_F32, T_BOOL, E_F32, is_float_ty
from .ir import O_ARG, O_PARAM, O_CF, O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FSQRT, O_FNEG, O_FABS
from .ir import O_FFLOOR, O_FCEIL, O_FTRUNC, O_FMIN, O_FMAX, O_SEL, O_COPY, O_FRND, O_LOAD
from .ir import O_STORE, O_FCMP, O_FEXT
from jaithon.compile.jaic.bits import float_bits

#: The float32 bit pattern of `x`, which must be exact in float32.
pub fn f32_bits(x: float) -> int {
    let d = float_bits(x)
    let sign = d >> 63 & 1
    let e = d >> 52 & 0x7FF
    let m = d & 0xFFFFFFFFFFFFF
    if e == 0x7FF {
        let nan = if m != 0 { 0x400000 | m >> 29 } else { 0 }
        return sign << 31 | 0x7F800000 | nan
    }
    if e == 0 and m == 0 { return sign << 31 }
    let ue = e - 1023
    if ue >= -126 { return sign << 31 | ue + 127 << 23 | m >> 29 }
    return sign << 31 | (1 << 52 | m) >> -97 - ue
}

#: True when `x` is a float32 value (NaN counts).
pub fn is_f32_exact(x: float) -> bool { return x != x or __prim__.f32_round(x) == x }

fn _rounds(op: int) -> bool {
    return op == O_FADD or op == O_FSUB or op == O_FMUL or op == O_FDIV or op == O_FSQRT
}

fn _exact(op: int) -> bool {
    return op == O_FNEG or
        op == O_FABS or
        op == O_FFLOOR or
        op == O_FCEIL or
        op == O_FTRUNC or
        op == O_FMIN or
        op == O_FMAX or
        op == O_SEL or
        op == O_COPY
}

#: The argument positions of `v` that carry floats.
fn _float_args(f: Func, v: Val) -> list[int] {
    if v.op == O_SEL { return [1, 2] }
    if v.op == O_LOAD { return [] }
    if v.op == O_STORE { return [2] }
    var out: list[int] = []
    for (k, a) in v.args.enumerate() {
        if is_float_ty(f.vals[a].ty) { out.push(k) }
    }
    return out
}

class _Rewrite {
    pub var f: Func
    pub var after: dict[int, list[int]]
    pub var head: dict[int, list[int]]
    pub var narrowed: dict[int, int]
    pub var widened: dict[int, int]

    pub fn init(self, f: Func) {
        self.f = f
        self.after = {}
        self.head = {}
        self.narrowed = {}
        self.widened = {}
    }

    fn place(self, def: int, made: int) -> void {
        let d = self.f.vals[def]
        if d.op == O_PARAM {
            if d.block not in self.head { self.head[d.block] = [] }
            self.head[d.block].push(made)
        } else {
            if def not in self.after { self.after[def] = [] }
            self.after[def].push(made)
        }
    }

    #: `a` as a float32 operand: itself, a float32 constant, or a narrowing of an exact double.
    pub fn as32(self, a: int) -> int {
        let x = self.f.vals[a]
        if x.ty == T_F32 { return a }
        if x.op == O_CF { return self.f.cf32(x.fimm, x.imm) }
        if a in self.narrowed { return self.narrowed[a] }
        let n = self.f.make(O_FRND, T_F32, [a], 0, 0.0, x.block)
        self.place(a, n)
        self.narrowed[a] = n
        return n
    }

    #: `a` as a double operand: widened once after its definition when it is float32.
    pub fn as64(self, a: int) -> int {
        let x = self.f.vals[a]
        if x.ty != T_F32 { return a }
        if x.op == O_CF { return self.f.cf(x.fimm, x.imm) }
        if a in self.widened { return self.widened[a] }
        let w = self.f.make(O_FEXT, T_F64, [a], 0, 0.0, x.block)
        self.place(a, w)
        self.widened[a] = w
        return w
    }

    pub fn commit(self) -> void {
        let f = self.f
        for blk in f.blocks {
            if blk.dead { continue }
            var out: list[int] = []
            for i in self.head.get(blk.id, []) { out.push(i) }
            for i in blk.insts {
                out.push(i)
                self._emit_after(i, out)
            }
            blk.insts = out
        }
    }

    fn _emit_after(self, i: int, out: list[int]) -> void {
        for j in self.after.get(i, []) {
            out.push(j)
            self._emit_after(j, out)
        }
    }
}

#: Retype the values the builder marked float32 to `T_F32`, fusing each rounded double
#: operation into its single-precision form, and convert where float32 meets double.
#: Returns true if anything changed.
pub fn native_f32(f: Func) -> bool {
    if f.f32s.len() == 0 or f.kernel { return false }
    let n = f.vals.len()
    let uses = f.use_counts()
    var marked: list[bool] = [false] * n
    for v in f.f32s {
        if v < n { marked[v] = true }
    }
    fn compatible(a: int) -> bool {
        let x = f.vals[a]
        if x.op == O_CF { return x.ty == T_F64 and is_f32_exact(x.fimm) }
        return marked[a] and x.ty == T_F64
    }
    var live: list[bool] = [false] * n
    var incoming: dict[int, list[int]] = {}
    for blk in f.blocks {
        if blk.dead { continue }
        for p in blk.params { live[p] = true }
        for i in blk.insts { live[i] = true }
        for (s, t) in blk.succ.enumerate() {
            for (k, a) in blk.succ_args[s].enumerate() {
                let p = f.blocks[t].params[k]
                if p not in incoming { incoming[p] = [] }
                incoming[p].push(a)
            }
        }
    }
    var to32: list[bool] = [false] * n
    var fused: list[int] = [-1] * n
    for v in f.f32s {
        if v >= n or not live[v] { continue }
        let x = f.vals[v]
        if x.ty != T_F64 { continue }
        if x.op == O_FRND {
            to32[v] = true
            let a = f.vals[x.args[0]]
            if _rounds(a.op) and
                a.ty == T_F64 and
                uses[a.id] == 1 and
                live[a.id] and
                not marked[a.id] {
                var ok = true
                for k in _float_args(f, a) {
                    if not compatible(a.args[k]) { ok = false }
                }
                if ok { fused[v] = a.id }
            }
            continue
        }
        if x.op == O_LOAD {
            if x.imm == E_F32 { to32[v] = true }
            continue
        }
        if x.op == O_PARAM {
            var ok = true
            for a in incoming.get(v, []) {
                if not compatible(a) { ok = false }
            }
            to32[v] = ok
            continue
        }
        if _exact(x.op) {
            var ok = true
            for k in _float_args(f, x) {
                if not compatible(x.args[k]) { ok = false }
            }
            to32[v] = ok
        }
    }
    var fwd: list[int] = [-1] * n
    var any = false
    for v in 0..n {
        if not to32[v] { continue }
        any = true
        let x = f.vals[v]
        if fused[v] >= 0 {
            f.vals[fused[v]].ty = T_F32
            fwd[v] = fused[v]
        } else {
            x.ty = T_F32
        }
    }
    if not any { return false }
    f.apply_fwd(fwd)
    let rw = _Rewrite(f)
    for blk in f.blocks {
        if blk.dead { continue }
        for i in blk.insts {
            if fwd[i] >= 0 { continue }
            let v = f.vals[i]
            if v.op == O_FRND and v.ty == T_F32 {
                v.args[0] = rw.as64(v.args[0])
                continue
            }
            let fa = _float_args(f, v)
            if fa.len() == 0 { continue }
            var native = v.ty == T_F32
            if v.op == O_STORE { native = v.imm == E_F32 and f.vals[v.args[2]].ty == T_F32 }
            if v.op == O_FCMP {
                native = true
                for k in fa {
                    let a = f.vals[v.args[k]]
                    if not (a.ty == T_F32 or a.op == O_CF and is_f32_exact(a.fimm)) {
                        native = false
                    }
                }
                var one32 = false
                for k in fa {
                    if f.vals[v.args[k]].ty == T_F32 { one32 = true }
                }
                native = native and one32
            }
            for k in fa {
                v.args[k] = if native { rw.as32(v.args[k]) } else { rw.as64(v.args[k]) }
            }
        }
        for (s, t) in blk.succ.enumerate() {
            for (k, a) in blk.succ_args[s].enumerate() {
                let p = f.vals[f.blocks[t].params[k]]
                if p.ty == T_F32 {
                    blk.succ_args[s][k] = rw.as32(a)
                } elif is_float_ty(f.vals[a].ty) {
                    blk.succ_args[s][k] = rw.as64(a)
                }
            }
        }
        for (k, r) in blk.rets.enumerate() { blk.rets[k] = rw.as64(r) }
    }
    rw.commit()
    var consts: list[int] = [-1] * f.vals.len()
    var folded = false
    for blk in f.blocks {
        if blk.dead { continue }
        for i in blk.insts {
            let v = f.vals[i]
            if v.op == O_COPY and v.ty == T_F32 and f.vals[v.args[0]].op == O_CF {
                consts[i] = v.args[0]
                folded = true
            }
        }
    }
    if folded { f.apply_fwd(consts) }
    return true
}
