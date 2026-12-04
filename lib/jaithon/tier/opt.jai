#: Scalar passes for the typed tier: CFG cleanup, constant folding with sparse conditional
#: propagation, global value numbering, loop-invariant code motion and dead code removal.
from .ir import Func, Val, Block, Loop, is_pure, is_pinned, is_trap, is_effect, reads_mem, may_alias
from .ir import T_VOID, T_I64, T_F64, T_BOOL
from .ir import O_NOP, O_ARG, O_PARAM, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR
from .ir import O_IXOR, O_ISHL, O_ISHR, O_INEG, O_IMIN, O_IMAX, O_FADD, O_FSUB, O_FMUL
from .ir import O_FDIV, O_FNEG, O_FABS, O_FSQRT, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL
from .ir import O_GEMM, O_FMA, O_FRND, O_FEXT, T_F32, O_COPY
from .ir import O_LOAD, O_STORE, O_CALL, O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO
from .ir import O_INDEX, O_UCHK, O_ABSO, O_IDIVF, O_IMODF, O_FMIN, O_FMAX, O_F2I
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET
from jaithon.compile.jaic.bits import float_bits

let _MAX: int = 9223372036854775807
let _MIN: int = -9223372036854775807 - 1

fn _int_cond(c: int, x: int, y: int) -> bool {
    if c == C_EQ { return x == y }
    if c == C_NE { return x != y }
    if c == C_LT { return x < y }
    if c == C_LE { return x <= y }
    if c == C_GT { return x > y }
    return x >= y
}

fn _float_cond(c: int, x: float, y: float) -> bool {
    if c == 6 { return x != x or y != y }
    if c == 7 { return x != x or y != y or x < y }
    if c == 8 { return x != x or y != y or x <= y }
    if c == 9 { return x != x or y != y or x > y }
    if c == C_EQ { return x == y }
    if c == C_NE { return x != y }
    if c == C_LT { return x < y }
    if c == C_LE { return x <= y }
    if c == C_GT { return x > y }
    return x >= y
}

fn _add_ok(x: int, y: int) -> bool {
    if y > 0 { return x <= _MAX - y }
    return x >= _MIN - y
}

fn _sub_ok(x: int, y: int) -> bool {
    if y > 0 { return x >= _MIN + y }
    return x <= _MAX + y
}

fn _mul_ok(x: int, y: int) -> bool {
    if x == 0 or y == 0 { return true }
    let lim = 3037000499
    if x > -lim and x < lim and y > -lim and y < lim { return true }
    return false
}

fn _floordiv(x: int, y: int) -> int {
    var q = x // y
    return q
}

#: The constant `id` folds to, or -1. Folds only what is exact and cannot trap.
pub fn fold(f: Func, id: int) -> int {
    let v = f.vals[id]
    let op = v.op
    let a = v.args
    if a.len() == 0 { return -1 }
    var all_const = true
    for x in a {
        let o = f.vals[x].op
        if o != O_CI and o != O_CF { all_const = false }
    }
    if op == O_SEL {
        let c = f.vals[a[0]]
        if c.op == O_CI { return if c.imm != 0 { a[1] } else { a[2] } }
        if a[1] == a[2] { return a[1] }
        return -1
    }
    if op == O_INDEX and f.is_ci(a[0]) and f.is_ci(a[1]) {
        let i = f.vals[a[0]].imm
        let n = f.vals[a[1]].imm
        if i >= 0 and i < n { return a[0] }
        if i < 0 and i + n >= 0 { return f.ci(i + n) }
        return -1
    }
    if op == O_UCHK {
        let c = f.vals[a[0]]
        if c.op == O_CI and c.imm == 0 { return f.ci(0) }
        return -1
    }
    if op == O_FRND and v.ty == T_F32 {
        var w = f.vals[a[0]]
        if w.op == O_COPY { w = f.vals[w.args[0]] }
        if w.op == O_FEXT { return w.args[0] }
    }
    if not all_const { return _identity(f, v) }
    if op == O_I2F {
        let x = float(f.vals[a[0]].imm)
        return f.cf(x, float_bits(x))
    }
    if v.ty == T_F32 {
        let x = f.vals[a[0]].fimm
        var r = 0.0
        if op == O_FRND {
            r = x
        } elif op == O_FNEG {
            r = -x
        } elif op == O_FADD or op == O_FSUB or op == O_FMUL {
            let y = f.vals[a[1]].fimm
            r = if op == O_FADD { x + y } elif op == O_FSUB { x - y } else { x * y }
        } elif op == O_FDIV {
            let y = f.vals[a[1]].fimm
            if y == 0.0 { return -1 }
            r = x / y
        } else {
            return -1
        }
        r = __prim__.f32_round(r)
        if r != r { return -1 }
        return f.cf32(r, float_bits(r))
    }
    if op == O_FEXT {
        let x = f.vals[a[0]].fimm
        return f.cf(x, float_bits(x))
    }
    if v.ty == T_F64 and op != O_I2F {
        if op == O_FNEG {
            let x = -f.vals[a[0]].fimm
            return f.cf(x, float_bits(x))
        }
        if op == O_FADD or op == O_FSUB or op == O_FMUL {
            let x = f.vals[a[0]].fimm
            let y = f.vals[a[1]].fimm
            let r = if op == O_FADD { x + y } elif op == O_FSUB { x - y } else { x * y }
            if r != r { return -1 }
            return f.cf(r, float_bits(r))
        }
        if op == O_FDIV {
            let y = f.vals[a[1]].fimm
            if y == 0.0 { return -1 }
            let r = f.vals[a[0]].fimm / y
            if r != r { return -1 }
            return f.cf(r, float_bits(r))
        }
        return -1
    }
    if op == O_FCMP {
        let r = _float_cond(v.imm, f.vals[a[0]].fimm, f.vals[a[1]].fimm)
        return f.ci(if r { 1 } else { 0 }, T_BOOL)
    }
    if f.vals[a[0]].op != O_CI { return -1 }
    let x = f.vals[a[0]].imm
    if op == O_NOT { return f.ci(1 - x, T_BOOL) }
    if op == O_NEGO or op == O_INEG {
        if x == _MIN { return -1 }
        return f.ci(-x)
    }
    if op == O_ABSO {
        if x == _MIN { return -1 }
        return f.ci(if x < 0 { -x } else { x })
    }
    if a.len() < 2 or f.vals[a[1]].op != O_CI { return -1 }
    let y = f.vals[a[1]].imm
    if op == O_ICMP {
        let r = _int_cond(v.imm, x, y)
        return f.ci(if r { 1 } else { 0 }, T_BOOL)
    }
    if op == O_IAND { return f.ci(x & y, v.ty) }
    if op == O_IOR { return f.ci(x | y, v.ty) }
    if op == O_IXOR { return f.ci(x ^ y, v.ty) }
    if op == O_IADD or op == O_ADDO {
        if not _add_ok(x, y) { return -1 }
        return f.ci(x + y)
    }
    if op == O_ISUB or op == O_SUBO {
        if not _sub_ok(x, y) { return -1 }
        return f.ci(x - y)
    }
    if op == O_IMUL or op == O_MULO {
        if not _mul_ok(x, y) { return -1 }
        return f.ci(x * y)
    }
    if op == O_ISHL {
        if y < 0 or y > 62 { return -1 }
        let lim = _MAX >> y
        if x > lim or x < -lim { return -1 }
        return f.ci(x << y)
    }
    if op == O_ISHR {
        if y < 0 or y > 63 { return -1 }
        return f.ci(x >> y)
    }
    if op == O_IMIN { return f.ci(if y < x { y } else { x }) }
    if op == O_IMAX { return f.ci(if y > x { y } else { x }) }
    if op == O_DIVO or op == O_IDIVF {
        if y == 0 or x == _MIN and y == -1 { return -1 }
        return f.ci(x // y)
    }
    if op == O_MODO or op == O_IMODF {
        if y == 0 or x == _MIN and y == -1 { return -1 }
        return f.ci(x % y)
    }
    return -1
}

fn _identity(f: Func, v: Val) -> int {
    let op = v.op
    let a = v.args
    if a.len() != 2 { return -1 }
    let x = f.vals[a[0]]
    let y = f.vals[a[1]]
    if op == O_IADD or op == O_ADDO or op == O_IOR or op == O_IXOR {
        if y.op == O_CI and y.imm == 0 { return a[0] }
        if x.op == O_CI and x.imm == 0 { return a[1] }
    }
    if op == O_ISUB or op == O_SUBO or op == O_ISHL or op == O_ISHR {
        if y.op == O_CI and y.imm == 0 { return a[0] }
    }
    if op == O_IMUL or op == O_MULO {
        if y.op == O_CI and y.imm == 1 { return a[0] }
        if x.op == O_CI and x.imm == 1 { return a[1] }
        if y.op == O_CI and y.imm == 0 or x.op == O_CI and x.imm == 0 { return f.ci(0) }
    }
    if op == O_IAND and v.ty == T_BOOL {
        if y.op == O_CI { return if y.imm != 0 { a[0] } else { a[1] } }
        if x.op == O_CI { return if x.imm != 0 { a[1] } else { a[0] } }
    }
    if op == O_IOR and v.ty == T_BOOL {
        if y.op == O_CI { return if y.imm != 0 { a[1] } else { a[0] } }
    }
    if op == O_ICMP and a[0] == a[1] {
        let c = v.imm
        return f.ci(if c == C_EQ or c == C_LE or c == C_GE { 1 } else { 0 }, T_BOOL)
    }
    if (op == O_IMIN or op == O_IMAX) and a[0] == a[1] { return a[0] }
    return -1
}

#: Canonicalise: constants to the right of commutative int ops, `a - c` to `a + (-c)`,
#: and trapping int ops whose constant operands cannot overflow to plain ones.
pub fn canon(f: Func, id: int) -> void {
    let v = f.vals[id]
    let op = v.op
    if v.args.len() != 2 { return }
    let a = v.args[0]
    let b = v.args[1]
    let commutative = op == O_IADD or
        op == O_ADDO or
        op == O_IMUL or
        op == O_MULO or
        op == O_IAND or
        op == O_IOR or
        op == O_IXOR or
        op == O_FADD or
        op == O_FMUL or
        op == O_IMIN or
        op == O_IMAX
    if commutative and f.is_ci(a) and not f.is_ci(b) {
        v.args = [b, a]
        return
    }
    if op == O_ICMP and f.is_ci(a) and not f.is_ci(b) {
        v.args = [b, a]
        v.imm = _swap(v.imm)
    }
}

fn _swap(c: int) -> int {
    if c == C_LT { return C_GT }
    if c == C_GT { return C_LT }
    if c == C_LE { return C_GE }
    if c == C_GE { return C_LE }
    return c
}

#: Fold constants and identities everywhere until nothing changes; returns true if any did.
pub fn fold_all(f: Func) -> bool {
    var any = false
    var changed = true
    while changed {
        changed = false
        var fwd: list[int] = [-1] * f.vals.len()
        var hit = false
        for b in f.blocks {
            if b.dead { continue }
            var kept: list[int] = []
            for i in b.insts {
                canon(f, i)
                let r = fold(f, i)
                if r >= 0 and r != i {
                    while fwd.len() < f.vals.len() { fwd.push(-1) }
                    fwd[i] = r
                    hit = true
                    if f.vals[i].op == O_UCHK { continue }
                    if is_pinned(f.vals[i].op) and f.vals[i].op != O_INDEX { continue }
                    continue
                }
                kept.push(i)
            }
            b.insts = kept
        }
        if hit {
            while fwd.len() < f.vals.len() { fwd.push(-1) }
            f.apply_fwd(fwd)
            changed = true
            any = true
        }
        if fold_branches(f) {
            changed = true
            any = true
        }
    }
    return any
}

#: Turn branches on constants into jumps; returns true if any changed.
pub fn fold_branches(f: Func) -> bool {
    var changed = false
    for b in f.blocks {
        if b.dead or b.kind != K_BR { continue }
        let c = f.vals[b.cond]
        var keep = -1
        if c.op == O_CI {
            keep = if c.imm != 0 { 0 } else { 1 }
        } elif b.succ[0] == b.succ[1] and b.succ_args[0] == b.succ_args[1] {
            keep = 0
        }
        if keep < 0 { continue }
        b.kind = K_JMP
        b.succ = [b.succ[keep]]
        b.succ_args = [b.succ_args[keep]]
        b.cond = -1
        b.hint = 0
        changed = true
    }
    if changed { f.compute_rpo() }
    return changed
}

#: Drop block parameters that only ever receive themselves or one other value.
pub fn simplify_params(f: Func) -> bool {
    f.compute_preds()
    var any = false
    var changed = true
    while changed {
        changed = false
        var fwd: list[int] = [-1] * f.vals.len()
        var hit = false
        for b in f.blocks {
            if b.dead or b.id == 0 { continue }
            var k = b.params.len() - 1
            while k >= 0 {
                let p = b.params[k]
                var only = -1
                var trivial = true
                for src in b.preds {
                    let sb = f.blocks[src]
                    for (s, target) in sb.succ.enumerate() {
                        if target != b.id { continue }
                        let a = _res(fwd, sb.succ_args[s][k])
                        if a == p or a == only { continue }
                        if only < 0 { only = a } else { trivial = false }
                    }
                }
                if trivial and only >= 0 {
                    b.params.remove_at(k)
                    for src in b.preds {
                        let sb = f.blocks[src]
                        for (s, target) in sb.succ.enumerate() {
                            if target == b.id and sb.succ_args[s].len() > k {
                                sb.succ_args[s].remove_at(k)
                            }
                        }
                    }
                    fwd[p] = only
                    hit = true
                }
                k -= 1
            }
        }
        if hit {
            f.apply_fwd(fwd)
            changed = true
            any = true
        }
    }
    return any
}

fn _res(fwd: list[int], x: int) -> int {
    var y = x
    while y < fwd.len() and fwd[y] >= 0 and fwd[y] != y { y = fwd[y] }
    return y
}

#: Merge a block into its only predecessor when that predecessor only jumps to it, and
#: thread jumps through empty blocks.
pub fn simplify_cfg(f: Func) -> bool {
    var any = false
    var changed = true
    while changed {
        changed = false
        f.compute_rpo()
        var fwd: list[int] = [-1] * f.vals.len()
        var merged = false
        for b in f.blocks {
            while not b.dead and b.kind == K_JMP {
                let s = b.succ[0]
                if s == b.id or s == 0 { break }
                let t = f.blocks[s]
                if t.preds.len() != 1 { break }
                for (k, p) in t.params.enumerate() { fwd[p] = b.succ_args[0][k] }
                for i in t.insts {
                    b.insts.push(i)
                    f.vals[i].block = b.id
                }
                b.kind = t.kind
                b.cond = t.cond
                b.succ = t.succ
                b.succ_args = t.succ_args
                b.rets = t.rets
                b.hint = t.hint
                for n in b.succ {
                    let nb = f.blocks[n]
                    for (k, q) in nb.preds.enumerate() {
                        if q == t.id { nb.preds[k] = b.id }
                    }
                }
                t.dead = true
                t.insts = []
                t.params = []
                t.succ = []
                t.succ_args = []
                t.preds = []
                merged = true
            }
        }
        if merged {
            f.apply_fwd(fwd)
            changed = true
            any = true
            continue
        }
        for b in f.blocks {
            if b.dead { continue }
            for (k, s) in b.succ.enumerate() {
                let t = f.blocks[s]
                if t.insts.len() != 0 or t.params.len() != 0 or t.kind != K_JMP or t.succ[0] == s {
                    continue
                }
                if b.succ_args[k].len() != 0 { continue }
                let target = t.succ[0]
                if b.kind == K_BR and f.blocks[target].params.len() > 0 { continue }
                b.succ[k] = target
                b.succ_args[k] = t.succ_args[0].copy()
                changed = true
                any = true
            }
        }
        if changed { continue }
        if fold_branches(f) {
            changed = true
            any = true
        }
    }
    f.compute_rpo()
    return any
}

#: Remove values no effect, trap, branch or result depends on, including dead loop cycles.
pub fn dce(f: Func) -> void {
    let n = f.vals.len()
    var live: list[bool] = [false] * n
    var work: list[int] = []
    var param_at: list[int] = [-1] * n
    var param_k: list[int] = [-1] * n
    for blk in f.blocks {
        if blk.dead { continue }
        for (k, p) in blk.params.enumerate() {
            param_at[p] = blk.id
            param_k[p] = k
        }
        for i in blk.insts {
            let op = f.vals[i].op
            if is_pinned(op) and op != O_PARAM { work.push(i) }
            if op == O_ARG { work.push(i) }
        }
        if blk.cond >= 0 { work.push(blk.cond) }
        for r in blk.rets { work.push(r) }
    }
    f.compute_preds()
    while work.len() > 0 {
        let v = work.pop()
        if live[v] { continue }
        live[v] = true
        let val = f.vals[v]
        for a in val.args { work.push(a) }
        for (k, a) in val.flush.enumerate() {
            if k % 4 != 3 { work.push(a) }
        }
        let pb = param_at[v]
        if pb >= 0 {
            let k = param_k[v]
            for src in f.blocks[pb].preds {
                let sb = f.blocks[src]
                for (s, t) in sb.succ.enumerate() {
                    if t == pb { work.push(sb.succ_args[s][k]) }
                }
            }
        }
    }
    for blk in f.blocks {
        if blk.dead { continue }
        var kept: list[int] = []
        for i in blk.insts {
            if live[i] { kept.push(i) }
        }
        blk.insts = kept
        var k = blk.params.len() - 1
        while k >= 0 {
            if not live[blk.params[k]] {
                blk.params.remove_at(k)
                for src in blk.preds {
                    let sb = f.blocks[src]
                    for (s, t) in sb.succ.enumerate() {
                        if t == blk.id { sb.succ_args[s].remove_at(k) }
                    }
                }
            }
            k -= 1
        }
    }
}

#: Remove dead and unreachable code and tidy the CFG.
pub fn cleanup(f: Func) -> void {
    fold_all(f)
    simplify_cfg(f)
    simplify_params(f)
    dce(f)
    simplify_cfg(f)
}

fn _commutative(op: int) -> bool {
    return op == O_IADD or
        op == O_IMUL or
        op == O_IAND or
        op == O_IOR or
        op == O_IXOR or
        op == O_FADD or
        op == O_FMUL or
        op == O_ADDO or
        op == O_MULO
}

#: Global value numbering over the dominator tree: a pure op equal to one that dominates it
#: is replaced by that one. Returns true if anything changed.
pub fn gvn(f: Func) -> bool {
    f.analyze()
    let nb = f.blocks.len()
    var kids: list[list[int]] = []
    for _b in 0..nb { kids.push([]) }
    for b in f.rpo {
        if b != 0 and f.idom[b] >= 0 { kids[f.idom[b]].push(b) }
    }
    var table: dict[str, int] = {}
    var fwd: list[int] = [-1] * f.vals.len()
    var hit = false
    var stack: list[int] = [0]
    var added: list[list[str]] = []
    for _b in 0..nb { added.push([]) }
    var visited: list[bool] = [false] * nb
    while stack.len() > 0 {
        let top = stack[stack.len() - 1]
        if top < 0 {
            stack.pop()
            for key in added[-top - 1] { table.remove(key) }
            continue
        }
        stack.pop()
        if visited[top] { continue }
        visited[top] = true
        stack.push(-top - 1)
        let blk = f.blocks[top]
        var kept: list[int] = []
        for i in blk.insts {
            let v = f.vals[i]
            let dedup_trap = is_trap(v.op) and
                not is_effect(v.op) and
                not reads_mem(v.op) and
                v.flush.len() == 0
            if not is_pure(v.op) and not dedup_trap or
                v.op == O_CI or
                v.op == O_CF or
                v.ty == T_VOID {
                kept.push(i)
                continue
            }
            for (k, a) in v.args.enumerate() {
                if a < fwd.len() and fwd[a] >= 0 { v.args[k] = fwd[a] }
            }
            canon(f, i)
            if _commutative(v.op) and
                v.args.len() == 2 and
                v.args[0] > v.args[1] and
                not f.is_ci(v.args[1]) {
                v.args = [v.args[1], v.args[0]]
            }
            var key = f"{v.op}/{v.ty}/{v.imm}"
            for a in v.args { key += f",{a}" }
            let have = table.get(key, -1)
            if have >= 0 {
                fwd[i] = have
                hit = true
                continue
            }
            table[key] = i
            added[top].push(key)
            kept.push(i)
        }
        blk.insts = kept
        for c in kids[top] { stack.push(c) }
    }
    if hit { f.apply_fwd(fwd) }
    return hit
}

#: The preheader of loop `lp`: its only predecessor outside the loop, when that block only
#: jumps to the header. -1 when there is none.
pub fn preheader(f: Func, lp: Loop) -> int {
    var outside = -1
    for p in f.blocks[lp.header].preds {
        if p in lp.blocks { continue }
        if outside >= 0 { return -1 }
        outside = p
    }
    if outside < 0 or f.blocks[outside].kind != K_JMP { return -1 }
    return outside
}

#: Hoist loop-invariant pure ops (and loads from lists the loop does not store to) into
#: preheaders, innermost loops first. Returns true if anything moved.
pub fn licm(f: Func) -> bool {
    f.analyze()
    var any = false
    var order: list[int] = []
    for (k, _lp) in f.loops.enumerate() { order.push(k) }
    order.sort(|k| f.loops[k].blocks.len())
    for li in order {
        let lp = f.loops[li]
        let pre = preheader(f, lp)
        if pre < 0 { continue }
        var inside: set[int] = set()
        var stored: list[int] = []
        var calls = false
        for b in lp.blocks {
            let blk = f.blocks[b]
            for p in blk.params { inside.add(p) }
            for i in blk.insts {
                inside.add(i)
                let v = f.vals[i]
                if v.op == O_STORE and v.args[0] not in stored { stored.push(v.args[0]) }
                if v.op == O_CALL or v.op == O_GEMM { calls = true }
            }
        }
        var moved = true
        while moved {
            moved = false
            for b in f.rpo {
                if b not in lp.blocks { continue }
                let blk = f.blocks[b]
                var kept: list[int] = []
                for i in blk.insts {
                    let v = f.vals[i]
                    var ok = false
                    if is_pure(v.op) and v.op != O_ARG and v.op != O_PARAM and v.ty != T_VOID {
                        ok = true
                    } elif v.op == O_LOAD and not calls and f.vals[v.args[1]].op != O_INDEX {
                        ok = true
                        for q in stored {
                            if may_alias(f, v.args[0], q) { ok = false }
                        }
                    }
                    if ok {
                        for a in v.args {
                            if a in inside { ok = false }
                        }
                    }
                    if ok {
                        f.blocks[pre].insts.push(i)
                        v.block = pre
                        inside.remove(i)
                        moved = true
                        any = true
                    } else {
                        kept.push(i)
                    }
                }
                blk.insts = kept
            }
        }
    }
    return any
}

#: Multiply by a splatted scalar as a multiply by lane 0 of the scalar's register.
#: `@fast_math` contraction: an add or subtract and a multiply both built under it (imm 1),
#: the product used only there, become one O_FMA. The first operand is tried first, as clang does.
pub fn contract(f: Func) -> bool {
    let uses = f.use_counts()
    var any = false
    for b in f.blocks {
        if b.dead { continue }
        for i in b.insts {
            let v = f.vals[i]
            if v.op != O_FADD and v.op != O_FSUB or v.imm != 1 { continue }
            for k in [0, 1] {
                let m = f.vals[v.args[k]]
                if m.op != O_FMUL or m.imm != 1 or uses[m.id] != 1 { continue }
                let kind = if v.op == O_FADD { 0 } elif k == 1 { 1 } else { 2 }
                v.args = [m.args[0], m.args[1], v.args[1 - k]]
                v.op = O_FMA
                v.imm = kind
                any = true
                break
            }
        }
    }
    if any { dce(f) }
    return any
}

pub fn by_lane(f: Func) -> bool {
    var any = false
    for b in f.blocks {
        if b.dead { continue }
        for i in b.insts {
            let v = f.vals[i]
            if v.op != 94 { continue }
            for k in [1, 0] {
                let s = f.vals[v.args[k]]
                if s.op == 96 {
                    let other = v.args[1 - k]
                    v.op = 99
                    v.args = [other, s.args[0]]
                    v.imm = 0
                    any = true
                    break
                }
            }
        }
    }
    if any { dce(f) }
    return any
}
