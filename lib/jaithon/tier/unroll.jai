#: Loop transforms for the typed tier: counted-loop recognition, LCSSA for loop exits, and
#: full unrolling of short constant-trip loops under a size budget.
from .ir import Func, Val, Block, Loop, T_VOID, T_I64, O_PARAM, O_CI, O_IADD, O_ICMP
from .ir import K_JMP, K_BR, K_RET, C_LT
from .opt import preheader, cleanup

#: Largest constant trip count unrolled completely.
pub const UNROLL_TRIPS: int = 64
#: Most instructions a fully unrolled loop may grow to.
pub const UNROLL_BUDGET: int = 1200

#: A counted loop: `for iv in start..stop` in rotated form, with its single latch.
pub class Counted {
    pub var iv: int
    pub var index: int
    pub var start: int
    pub var stop: int
    pub var latch: int
    pub var next: int

    pub fn init(self, iv: int, index: int, start: int, stop: int, latch: int, next: int) {
        self.iv = iv
        self.index = index
        self.start = start
        self.stop = stop
        self.latch = latch
        self.next = next
    }
}

#: The counted-loop shape of `lp`, or null: one latch ending in `br next < stop, header, exit`
#: where `next = iv + 1` and `iv` is a header parameter.
pub fn counted(f: Func, lp: Loop) -> Counted? {
    if lp.latches.len() != 1 { return null }
    let latch = lp.latches[0]
    let lb = f.blocks[latch]
    if lb.kind != K_BR or lb.succ[0] != lp.header or lb.succ[1] in lp.blocks { return null }
    let c = f.vals[lb.cond]
    if c.op != O_ICMP or c.imm != C_LT { return null }
    let next = c.args[0]
    let stop = c.args[1]
    let nv = f.vals[next]
    if nv.op != O_IADD or not f.is_ci(nv.args[1]) or f.vals[nv.args[1]].imm != 1 { return null }
    let iv = nv.args[0]
    let h = f.blocks[lp.header]
    let k = if iv in h.params { h.params.index(iv) } else { -1 }
    if k < 0 { return null }
    if lb.succ_args[0][k] != next { return null }
    let sv = f.vals[stop]
    if sv.op != O_CI and sv.block in lp.blocks { return null }
    let pre = preheader(f, lp)
    if pre < 0 { return null }
    let start = f.blocks[pre].succ_args[0][k]
    return Counted(iv, k, start, stop, latch, next)
}

pub fn _uses_outside(f: Func, lp: Loop) -> list[tuple[int, int]] {
    var out: list[tuple[int, int]] = []
    var defined: set[int] = set()
    for b in lp.blocks {
        let blk = f.blocks[b]
        for p in blk.params { defined.add(p) }
        for i in blk.insts { defined.add(i) }
    }
    for blk in f.blocks {
        if blk.dead or blk.id in lp.blocks { continue }
        for i in blk.insts {
            let v = f.vals[i]
            for a in v.args {
                if a in defined { out.push((blk.id, a)) }
            }
            for (k, a) in v.flush.enumerate() {
                if k % 4 != 3 and a in defined { out.push((blk.id, a)) }
            }
        }
        if blk.cond >= 0 and blk.cond in defined { out.push((blk.id, blk.cond)) }
        for r in blk.rets {
            if r in defined { out.push((blk.id, r)) }
        }
        for args in blk.succ_args {
            for a in args {
                if a in defined { out.push((blk.id, a)) }
            }
        }
    }
    return out
}

#: Route every value `lp` defines and later code uses through parameters of its one exit
#: block. Returns false when the loop has uses outside that this cannot handle.
pub fn lcssa(f: Func, lp: Loop) -> bool {
    let uses = _uses_outside(f, lp)
    if uses.len() == 0 { return true }
    var exits: set[int] = set()
    for b in lp.blocks {
        for s in f.blocks[b].succ {
            if s not in lp.blocks { exits.add(s) }
        }
    }
    if exits.len() != 1 { return false }
    var e = -1
    for x in exits { e = x }
    let eb = f.blocks[e]
    for p in eb.preds {
        if p not in lp.blocks { return false }
    }
    for (b, _v) in uses {
        if not f.dominates(e, b) { return false }
    }
    var vals: list[int] = []
    for (_b, v) in uses {
        if v not in vals { vals.push(v) }
    }
    var fwd: list[int] = [-1] * f.vals.len()
    for v in vals {
        let p = f.add_param(e, f.vals[v].ty)
        for src in eb.preds {
            let sb = f.blocks[src]
            for (s, t) in sb.succ.enumerate() {
                if t == e { sb.succ_args[s].push(v) }
            }
        }
        while fwd.len() < f.vals.len() { fwd.push(-1) }
        fwd[v] = p
    }
    while fwd.len() < f.vals.len() { fwd.push(-1) }
    var outside: set[int] = set()
    for (b, _v) in uses { outside.add(b) }
    for b in outside {
        let blk = f.blocks[b]
        for i in blk.insts {
            let v = f.vals[i]
            for (k, a) in v.args.enumerate() {
                if a < fwd.len() and fwd[a] >= 0 { v.args[k] = fwd[a] }
            }
            for (k, a) in v.flush.enumerate() {
                if k % 4 != 3 and a < fwd.len() and fwd[a] >= 0 { v.flush[k] = fwd[a] }
            }
        }
        if blk.cond >= 0 and fwd[blk.cond] >= 0 { blk.cond = fwd[blk.cond] }
        for (k, r) in blk.rets.enumerate() {
            if fwd[r] >= 0 { blk.rets[k] = fwd[r] }
        }
        for args in blk.succ_args {
            for (k, a) in args.enumerate() {
                if a < fwd.len() and fwd[a] >= 0 { args[k] = fwd[a] }
            }
        }
    }
    return true
}

fn _size(f: Func, lp: Loop) -> int {
    var n = 0
    for b in lp.blocks { n += f.blocks[b].insts.len() + 1 }
    return n
}

#: Replace counted loop `lp` (trip count `trips`) by `trips` straight copies of its body.
fn _unroll(f: Func, lp: Loop, c: Counted, trips: int) -> void {
    let pre = preheader(f, lp)
    var order: list[int] = []
    for b in f.rpo {
        if b in lp.blocks { order.push(b) }
    }
    let header = f.blocks[lp.header]
    var incoming: list[int] = f.blocks[pre].succ_args[0].copy()
    var prev_block = pre
    var prev_slot = 0
    for k in 0..trips {
        var map: dict[int, int] = {}
        var bmap: dict[int, int] = {}
        for b in order { bmap[b] = f.new_block() }
        for (j, p) in header.params.enumerate() { map[p] = incoming[j] }
        let pb = f.blocks[prev_block]
        pb.succ[prev_slot] = bmap[lp.header]
        pb.succ_args[prev_slot] = []
        for b in order {
            let ob = f.blocks[b]
            let nb = f.blocks[bmap[b]]
            if b != lp.header {
                for p in ob.params {
                    let np = f.add_param(nb.id, f.vals[p].ty)
                    map[p] = np
                }
            }
        }
        for b in order {
            let ob = f.blocks[b]
            let nb = f.blocks[bmap[b]]
            for i in ob.insts {
                let v = f.vals[i]
                var args: list[int] = []
                for a in v.args { args.push(map.get(a, a)) }
                let ni = f.make(v.op, v.ty, args, v.imm, v.fimm, nb.id)
                var fl: list[int] = []
                for (j, a) in v.flush.enumerate() {
                    fl.push(if j % 4 == 3 { a } else { map.get(a, a) })
                }
                f.vals[ni].flush = fl
                f.vals[ni].elem = v.elem
                nb.insts.push(ni)
                map[i] = ni
            }
        }
        for b in order {
            let ob = f.blocks[b]
            let nb = f.blocks[bmap[b]]
            nb.kind = ob.kind
            nb.hint = ob.hint
            nb.cond = if ob.cond >= 0 { map.get(ob.cond, ob.cond) } else { -1 }
            var rs: list[int] = []
            for r in ob.rets { rs.push(map.get(r, r)) }
            nb.rets = rs
            var succ: list[int] = []
            var sargs: list[list[int]] = []
            for (s, t) in ob.succ.enumerate() {
                var args: list[int] = []
                for a in ob.succ_args[s] { args.push(map.get(a, a)) }
                if t == lp.header {
                    succ.push(-1)
                } else {
                    succ.push(bmap.get(t, t))
                }
                sargs.push(args)
            }
            nb.succ = succ
            nb.succ_args = sargs
        }
        let lb = f.blocks[bmap[c.latch]]
        incoming = lb.succ_args[0]
        if k == trips - 1 {
            lb.kind = K_JMP
            lb.cond = -1
            lb.succ = [lb.succ[1]]
            lb.succ_args = [lb.succ_args[1]]
            lb.hint = 0
        } else {
            lb.kind = K_JMP
            lb.cond = -1
            lb.succ = [-1]
            lb.succ_args = [[]]
            lb.hint = 0
            prev_block = lb.id
            prev_slot = 0
        }
        for b in order {
            let nb = f.blocks[bmap[b]]
            for (s, t) in nb.succ.enumerate() {
                if t == -1 and nb.id != lb.id {
                    throw ValueError("tier: a second back edge in an unrolled loop")
                }
            }
        }
    }
    for b in lp.blocks {
        let ob = f.blocks[b]
        ob.dead = true
        ob.insts = []
        ob.params = []
        ob.succ = []
        ob.succ_args = []
    }
}

#: Fully unroll counted loops with a small constant trip count, innermost first. Cleanup,
#: which folds the copies' induction values into the bounds of enclosing loops, runs only
#: when no loop qualifies without it. Returns true if any loop was unrolled.
pub fn unroll(f: Func) -> bool {
    var any = false
    var left = 64
    var clean = true
    while left > 0 {
        f.analyze()
        var done = false
        var order: list[int] = []
        for (k, _lp) in f.loops.enumerate() { order.push(k) }
        order.sort(|k| f.loops[k].blocks.len())
        for li in order {
            let lp = f.loops[li]
            let c = counted(f, lp)
            if c is null { continue }
            let cc = c ?? (throw ValueError("tier: counted"))
            if not f.is_ci(cc.start) or not f.is_ci(cc.stop) { continue }
            let trips = f.vals[cc.stop].imm - f.vals[cc.start].imm
            if trips < 1 or trips > UNROLL_TRIPS { continue }
            if _size(f, lp) * trips > UNROLL_BUDGET { continue }
            if not lcssa(f, lp) { continue }
            f.compute_preds()
            _unroll(f, lp, cc, trips)
            done = true
            any = true
            left -= 1
            break
        }
        if done {
            clean = false
            continue
        }
        if clean { break }
        cleanup(f)
        clean = true
    }
    if not clean { cleanup(f) }
    return any
}
