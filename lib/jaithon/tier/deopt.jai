#: Object checks that rerun a call interpreted (`S_DEOPT`) are sound only before the call's
#: first side effect; `deopt_ok` checks that every one of them is. `forward_objects` removes
#: repeated object field loads.
from .ir import Func, O_UCHK, O_SALLOC, O_CI, O_OLOAD, O_OSTORE, S_DEOPT, E_I64, E_F64, E_U8, is_effect, elem_width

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

fn _span(f: Func, idx: int, elem: int) -> tuple[bool, int, int] {
    let x = f.vals[idx]
    if x.op != O_CI { return (false, 0, 0) }
    let w = elem_width(elem)
    return (true, x.imm * w, x.imm * w + w)
}

#: Forward object field loads and stores within extended blocks: a load of the same base, index
#: and kind as an earlier load or 8-byte store reuses its value. Any store to another base, or to
#: bytes of the same base that may overlap, ends what is known. Returns true if anything changed.
pub fn forward_objects(f: Func) -> bool {
    var fwd: list[int] = [-1] * f.vals.len()
    var hit = false
    f.compute_rpo()
    var ends: dict[int, list[tuple[int, int, int, int]]] = {}
    for b in f.rpo {
        let blk = f.blocks[b]
        var avail: list[tuple[int, int, int, int]] = []
        if blk.preds.len() == 1 and blk.preds[0] in ends { avail = ends[blk.preds[0]].copy() }
        var kept: list[int] = []
        for i in blk.insts {
            let v = f.vals[i]
            if v.op == O_OLOAD {
                var found = -1
                for (p, x, e, val) in avail {
                    if p == v.args[0] and x == v.args[1] and e == v.imm and f.vals[val].ty == v.ty {
                        found = val
                    }
                }
                if found >= 0 {
                    fwd[i] = found
                    hit = true
                    continue
                }
                avail.push((v.args[0], v.args[1], v.imm, i))
            } elif v.op == O_OSTORE {
                let (known, lo, hi) = _span(f, v.args[1], v.imm)
                var keep: list[tuple[int, int, int, int]] = []
                for (p, x, e, val) in avail {
                    if p != v.args[0] or not known { continue }
                    let (k2, lo2, hi2) = _span(f, x, e)
                    if k2 and (hi2 <= lo or hi <= lo2) { keep.push((p, x, e, val)) }
                }
                if v.imm == E_I64 or v.imm == E_F64 or v.imm == E_U8 {
                    keep.push((v.args[0], v.args[1], v.imm, v.args[2]))
                }
                avail = keep
            } elif is_effect(v.op) {
                avail = []
            }
            kept.push(i)
        }
        blk.insts = kept
        ends[b] = avail
    }
    if hit { f.apply_fwd(fwd) }
    return hit
}
