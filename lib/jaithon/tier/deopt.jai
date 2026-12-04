#: Object checks that rerun a call interpreted (`S_DEOPT`) are sound only before the call's
#: first side effect; `deopt_ok` checks that every one of them is.
from .ir import Func, O_UCHK, O_SALLOC, S_DEOPT, is_effect

#: True when no path from the entry reaches an `S_DEOPT` check through a store or a call.
pub fn deopt_ok(f: Func) -> bool {
    var has = false
    for b in f.blocks {
        if b.dead { continue }
        for i in b.insts {
            let v = f.vals[i]
            if v.op == O_UCHK and v.imm == S_DEOPT { has = true }
        }
    }
    if not has { return true }
    f.compute_preds()
    let n = f.blocks.len()
    var dirty_out: list[bool] = [false] * n
    var changed = true
    var ok = true
    while changed {
        changed = false
        ok = true
        for b in f.blocks {
            if b.dead { continue }
            var dirty = false
            for p in b.preds {
                if dirty_out[p] { dirty = true }
            }
            for i in b.insts {
                let v = f.vals[i]
                if v.op == O_UCHK and v.imm == S_DEOPT and dirty { ok = false }
                if is_effect(v.op) and v.op != O_SALLOC { dirty = true }
            }
            if dirty and not dirty_out[b.id] {
                dirty_out[b.id] = true
                changed = true
            }
        }
    }
    return ok
}
