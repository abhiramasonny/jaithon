#: Jump threading for the typed tier: a block that only branches on one of its own boolean
#: parameters (what `and`, `or` and inlined predicates leave behind) is bypassed, so each
#: predecessor branches on the incoming value itself or jumps straight to the known side.
from .ir import Func, Block, K_JMP, K_BR

fn _subst(args: list[int], params: list[int], incoming: list[int]) -> list[int] {
    var out: list[int] = []
    for a in args {
        let k = if a in params { params.index(a) } else { -1 }
        out.push(if k >= 0 { incoming[k] } else { a })
    }
    return out
}

fn _local_params(f: Func, blk: Block, uses: list[int]) -> bool {
    for p in blk.params {
        var here = if blk.cond == p { 1 } else { 0 }
        for args in blk.succ_args {
            for a in args {
                if a == p { here += 1 }
            }
        }
        if uses[p] != here { return false }
    }
    return true
}

#: Thread every predecessor edge of such blocks. Returns true if any edge moved.
pub fn thread(f: Func) -> bool {
    f.analyze()
    var headers: set[int] = set()
    for lp in f.loops { headers.add(lp.header) }
    let uses = f.use_counts()
    var changed = false
    for blk in f.blocks {
        if blk.dead or blk.id == 0 or blk.id in headers or blk.kind != K_BR or blk.insts.len() > 0 {
            continue
        }
        if blk.cond not in blk.params or not _local_params(f, blk, uses) { continue }
        let k = blk.params.index(blk.cond)
        for p in blk.preds.copy() {
            let pb = f.blocks[p]
            for s in 0..pb.succ.len() {
                if pb.succ[s] != blk.id { continue }
                let incoming = pb.succ_args[s]
                let c = incoming[k]
                if f.is_ci(c) {
                    let t = if f.vals[c].imm != 0 { 0 } else { 1 }
                    pb.succ[s] = blk.succ[t]
                    pb.succ_args[s] = _subst(blk.succ_args[t], blk.params, incoming)
                    changed = true
                } elif pb.kind == K_JMP {
                    pb.kind = K_BR
                    pb.cond = c
                    pb.succ = blk.succ.copy()
                    pb.succ_args = [
                        _subst(blk.succ_args[0], blk.params, incoming),
                        _subst(blk.succ_args[1], blk.params, incoming),
                    ]
                    pb.hint = blk.hint
                    changed = true
                    break
                }
            }
        }
    }
    if changed { f.compute_rpo() }
    return changed
}
