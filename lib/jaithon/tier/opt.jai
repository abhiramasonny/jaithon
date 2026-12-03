#: Typed-tier passes: trivial block-parameter removal, dead code elimination, and
#: bounds/overflow/alias proofs that collapse every check into guards at function entry.
from .ir import Func, Val, T_VOID, T_I64, T_BOOL
from .ir import O_ARG, O_PARAM, O_CONST_I, O_CONST_F, O_IADD, O_ISUB, O_IMUL, O_IAND
from .ir import O_INEG, O_ISHL, O_LOAD, O_STORE, O_GUARD, O_ICMP, O_VSTORE
from .ir import C_NE, C_GE, C_LE, C_GT
from .build import Builder

let _MAX: int = 9223372036854775807
let _BIG: int = 1 << 61

#: Rewrite every use of `old` to `new`.
pub fn replace_uses(f: Func, old: int, new: int) -> void {
    for v in f.vals {
        for (k, a) in v.args.enumerate() {
            if a == old { v.args[k] = new }
        }
    }
    for b in f.blocks {
        if b.cond == old { b.cond = new }
        if b.ret == old { b.ret = new }
        for args in b.succ_args {
            for (k, a) in args.enumerate() {
                if a == old { args[k] = new }
            }
        }
    }
}

#: Drop block parameters that only ever receive themselves or one other value.
pub fn simplify_params(f: Func) -> void {
    var changed = true
    while changed {
        changed = false
        for b in f.blocks {
            if b.id == 0 { continue }
            var k = 0
            while k < b.params.len() {
                let p = b.params[k]
                var only = -1
                var trivial = true
                for src in f.blocks {
                    for (s, target) in src.succ.enumerate() {
                        if target != b.id { continue }
                        let a = src.succ_args[s][k]
                        if a == p or a == only { continue }
                        if only < 0 {
                            only = a
                        } else {
                            trivial = false
                        }
                    }
                }
                if trivial and only >= 0 {
                    b.params.remove_at(k)
                    for src in f.blocks {
                        for (s, target) in src.succ.enumerate() {
                            if target == b.id { src.succ_args[s].remove_at(k) }
                        }
                    }
                    replace_uses(f, p, only)
                    changed = true
                } else {
                    k += 1
                }
            }
        }
    }
}

fn _has_effect(v: Val) -> bool {
    return v.op == O_STORE or v.op == O_GUARD or v.op == O_ARG or v.op == O_VSTORE
}

#: Remove instructions and block parameters that no effect, guard, branch or return
#: depends on, including cycles that run only through loop parameters.
pub fn dce(f: Func) -> void {
    var live: set[int] = set()
    var work: list[int] = []
    var param_at: dict[int, tuple[int, int]] = {}
    for blk in f.blocks {
        for (k, p) in blk.params.enumerate() { param_at[p] = (blk.id, k) }
        for i in blk.insts {
            if _has_effect(f.vals[i]) { work.push(i) }
        }
        if blk.cond >= 0 { work.push(blk.cond) }
        if blk.ret >= 0 { work.push(blk.ret) }
    }
    while work.len() > 0 {
        let v = work.pop()
        if v in live { continue }
        live.add(v)
        for a in f.vals[v].args { work.push(a) }
        if v in param_at {
            let (target, k) = param_at[v]
            for src in f.blocks {
                for (s, t) in src.succ.enumerate() {
                    if t == target { work.push(src.succ_args[s][k]) }
                }
            }
        }
    }
    for blk in f.blocks {
        var kept: list[int] = []
        for i in blk.insts {
            if i in live { kept.push(i) }
        }
        blk.insts = kept
        var k = blk.params.len() - 1
        while k >= 0 {
            if blk.params[k] not in live {
                blk.params.remove_at(k)
                for src in f.blocks {
                    for (s, t) in src.succ.enumerate() {
                        if t == blk.id { src.succ_args[s].remove_at(k) }
                    }
                }
            }
            k -= 1
        }
    }
}

class _Range {
    pub var base: int
    pub var lo: int
    pub var hi: int

    pub fn init(self, base: int, lo: int, hi: int) {
        self.base = base
        self.lo = lo
        self.hi = hi
    }
}

fn _small(x: int) -> bool { return x > -_BIG and x < _BIG }

#: Prove every index in bounds and every integer op free of overflow, given guards that
#: are placed at function entry. Raises `ValueError` for anything it cannot prove.
pub fn bounds(f: Func, b: Builder) -> void {
    var ranges: list[_Range?] = [null] * f.vals.len()
    var induction: dict[int, tuple[int, int]] = {}
    for lp in b.loops { induction[lp.induction] = (lp.start, lp.stop) }
    var pure_hi: dict[int, int] = {}
    var sym_lo: dict[str, int] = {}
    var sym_hi: dict[str, int] = {}
    var sym_keys: list[tuple[int, int]] = []
    var guarded_bases: set[int] = set()
    var pending: list[tuple[int, int]] = []
    for v in f.vals {
        ranges[v.id] = _range_of(f, v, ranges, induction)
    }
    for v in f.vals {
        if v.op == O_LOAD or v.op == O_STORE {
            let ptr = v.args[0]
            let r = ranges[v.args[1]]
            if r is null { throw ValueError(f"tier: cannot prove index v{v.args[1]} in range") }
            if r.base < 0 {
                if r.lo < 0 { throw ValueError(f"tier: index v{v.args[1]} may be negative") }
                pure_hi[ptr] = max(pure_hi.get(ptr, 0), r.hi)
            } else {
                let key = f"{ptr}:{r.base}"
                if key not in sym_lo {
                    sym_lo[key] = r.lo
                    sym_hi[key] = r.hi
                    sym_keys.push((ptr, r.base))
                } else {
                    sym_lo[key] = min(sym_lo[key], r.lo)
                    sym_hi[key] = max(sym_hi[key], r.hi)
                }
                guarded_bases.add(r.base)
            }
        }
    }
    for v in f.vals {
        if v.ty != T_I64 or v.id in b.safe_adds { continue }
        if v.op != O_IADD and
            v.op != O_ISUB and
            v.op != O_IMUL and
            v.op != O_INEG and
            v.op != O_ISHL {
            continue
        }
        let r = ranges[v.id]
        if r is null { throw ValueError(f"tier: cannot prove v{v.id} does not overflow") }
        if r.base >= 0 and r.base not in guarded_bases {
            throw ValueError(f"tier: cannot prove v{v.id} does not overflow")
        }
    }
    var guards: list[int] = []
    for (ptr, hi) in pure_hi.items() {
        let length = b.lens[ptr]
        guards.push(_cmp(f, length, b.const_i(hi), C_GT))
    }
    for (ptr, base) in sym_keys {
        let key = f"{ptr}:{base}"
        let length = b.lens[ptr]
        guards.push(_cmp(f, base, b.const_i(-sym_lo[key]), C_GE))
        let limit = f.make(O_IADD, T_I64, [length, b.const_i(-1 - sym_hi[key])], 0, 0.0, 0)
        guards.push(limit)
        guards.push(_cmp(f, base, limit, C_LE))
    }
    let ptrs: list[int] = b.lists_in_order
    for (i, p) in ptrs.enumerate() {
        for q in ptrs[i + 1:] {
            if p in b.stored or q in b.stored { guards.push(_cmp(f, p, q, C_NE)) }
        }
    }
    var placed: list[int] = []
    for g in guards {
        placed.push(g)
        if f.vals[g].op == O_ICMP { placed.push(f.make(O_GUARD, T_VOID, [g], 0, 0.0, 0)) }
    }
    let entry = f.blocks[0]
    var at = 0
    for (k, i) in entry.insts.enumerate() {
        let op = f.vals[i].op
        if op == O_ARG or op == O_CONST_I or op == O_CONST_F { at = k + 1 }
    }
    var rebuilt: list[int] = entry.insts[:at]
    for g in placed { rebuilt.push(g) }
    for i in entry.insts[at:] { rebuilt.push(i) }
    entry.insts = rebuilt
}

fn _cmp(f: Func, a: int, b: int, cond: int) -> int {
    return f.make(O_ICMP, T_BOOL, [a, b], cond, 0.0, 0)
}

fn _range_of(
    f: Func,
    v: Val,
    ranges: list[_Range?],
    induction: dict[int, tuple[int, int]]
) -> _Range? {
    if v.op == O_CONST_I { return _Range(-1, v.imm, v.imm) }
    if v.op == O_ARG and v.ty == T_I64 { return _Range(v.id, 0, 0) }
    if v.op == O_PARAM and v.id in induction {
        let (start, stop) = induction[v.id]
        let s = f.vals[start]
        if s.op != O_CONST_I { return null }
        let e = f.vals[stop]
        if e.op == O_CONST_I { return _Range(-1, s.imm, e.imm - 1) }
        return _Range(-1, s.imm, _MAX - 1)
    }
    if v.args.len() < 2 and v.op != O_INEG { return null }
    if v.op == O_IAND {
        let c = f.vals[v.args[1]]
        if c.op == O_CONST_I and c.imm >= 0 {
            let r = ranges[v.args[0]]
            if r is not null and r.base < 0 and r.lo >= 0 { return _Range(-1, 0, min(r.hi, c.imm)) }
            return _Range(-1, 0, c.imm)
        }
        return null
    }
    let a = ranges[v.args[0]]
    if a is null { return null }
    if v.op == O_INEG {
        if a.base >= 0 { return null }
        return _Range(-1, -a.hi, -a.lo)
    }
    let b = ranges[v.args[1]]
    if b is null { return null }
    if v.op == O_IADD {
        if a.base >= 0 and b.base >= 0 { return null }
        if not (_small(a.lo) and _small(a.hi) and _small(b.lo) and _small(b.hi)) { return null }
        return _Range(max(a.base, b.base), a.lo + b.lo, a.hi + b.hi)
    }
    if v.op == O_ISUB {
        if b.base >= 0 { return null }
        if not (_small(a.lo) and _small(a.hi) and _small(b.lo) and _small(b.hi)) { return null }
        return _Range(a.base, a.lo - b.hi, a.hi - b.lo)
    }
    if v.op == O_IMUL {
        if a.base >= 0 or b.base >= 0 { return null }
        let lim = 1 << 30
        if a.lo < -lim or a.hi > lim or b.lo < -lim or b.hi > lim { return null }
        let p1 = a.lo * b.lo
        let p2 = a.lo * b.hi
        let p3 = a.hi * b.lo
        let p4 = a.hi * b.hi
        return _Range(-1, min(min(p1, p2), min(p3, p4)), max(max(p1, p2), max(p3, p4)))
    }
    return null
}
