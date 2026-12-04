#: If-conversion for the typed tier: a branch whose arms only pick which values reach the join
#: becomes a jump with selects (csel/fcsel), as clang does for min/max and clamps.
from .ir import Func, Block, K_JMP, K_BR, T_V2, T_V4, O_SEL

fn _arm(f: Func, h: Block, k: int) -> tuple[int, list[int]] {
    let s = f.blocks[h.succ[k]]
    if s.preds.len() == 1 and
        s.kind == K_JMP and
        s.params.len() == 0 and
        s.insts.len() == 0 and
        s.succ[0] != s.id {
        return (s.succ[0], s.succ_args[0])
    }
    return (s.id, h.succ_args[k])
}

#: True when `v` is a parameter of the header of a loop holding block `b`: a select on it would
#: chain through every iteration, where a predicted branch does not wait.
fn _carried(f: Func, b: int, v: int) -> bool {
    var li = if b < f.loop_of.len() { f.loop_of[b] } else { -1 }
    while li >= 0 {
        if v in f.blocks[f.loops[li].header].params { return true }
        li = f.loops[li].parent
    }
    return false
}

#: Convert every such branch. Returns true if anything changed.
pub fn ifconv(f: Func) -> bool {
    f.analyze()
    var headers: set[int] = set()
    for lp in f.loops { headers.add(lp.header) }
    var changed = false
    for h in f.blocks {
        if h.dead or h.kind != K_BR or h.hint != 0 or f.is_ci(h.cond) or h.succ[0] == h.succ[1] {
            continue
        }
        let (j0, a0) = _arm(f, h, 0)
        let (j1, a1) = _arm(f, h, 1)
        if j0 != j1 or j0 == h.id or j0 in headers { continue }
        let j = f.blocks[j0]
        if a0.len() != j.params.len() or a1.len() != j.params.len() { continue }
        var bad = false
        for (k, p) in j.params.enumerate() {
            if a0[k] == a1[k] { continue }
            let ty = f.vals[p].ty
            if ty == T_V2 or ty == T_V4 or _carried(f, h.id, a0[k]) or _carried(f, h.id, a1[k]) {
                bad = true
            }
        }
        if bad { continue }
        var args: list[int] = []
        for k in 0..j.params.len() {
            if a0[k] == a1[k] {
                args.push(a0[k])
            } else {
                args.push(f.emit(h.id, O_SEL, f.vals[j.params[k]].ty, [h.cond, a0[k], a1[k]]))
            }
        }
        for k in 0..2 {
            let s = h.succ[k]
            if s != j0 { f.blocks[s].dead = true }
        }
        h.kind = K_JMP
        h.cond = -1
        h.succ = [j0]
        h.succ_args = [args]
        f.compute_preds()
        changed = true
    }
    if changed { f.compute_rpo() }
    return changed
}
