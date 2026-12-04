#: 32-bit narrowing for the arm64 backend: `(a op b) & 0xFFFFFFFF` with op add, sub or mul
#: becomes op in w registers (marked by `elem` 32), which zero-extends its result for free.
from .ir import Func, T_I64, O_IAND, O_IADD, O_ISUB, O_IMUL, O_ROR, O_POPCNT, O_CI

fn _pow2(x: int) -> bool { return x > 0 and x & x - 1 == 0 }

#: Fold each mask of a single-use 32-bit-safe op into the op. Returns true if any changed.
pub fn narrow32(f: Func) -> bool {
    let uses = f.use_counts()
    var fwd: list[int] = [-1] * f.vals.len()
    var hit = false
    for blk in f.blocks {
        if blk.dead { continue }
        var kept: list[int] = []
        for i in blk.insts {
            let v = f.vals[i]
            if v.op == O_IAND and f.is_ci(v.args[1]) and f.vals[v.args[1]].imm == 0xFFFFFFFF {
                let x = f.vals[v.args[0]]
                var ok = x.ty == T_I64 and uses[x.id] == 1 and x.elem == 0 and x.block >= 0
                ok = ok and (x.op == O_IADD or x.op == O_ISUB or x.op == O_IMUL)
                if ok and x.op == O_IMUL and f.is_ci(x.args[1]) and _pow2(f.vals[x.args[1]].imm) {
                    ok = false
                }
                if ok and f.vals[x.args[0]].op == O_CI { ok = false }
                let ext = (x.op == O_ROR or x.op == O_POPCNT) and x.imm == 32
                if ok or ext {
                    if ok { x.elem = 32 }
                    fwd[i] = x.id
                    hit = true
                    continue
                }
            }
            kept.push(i)
        }
        blk.insts = kept
    }
    if hit { f.apply_fwd(fwd) }
    return hit
}
