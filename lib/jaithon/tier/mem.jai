#: List memory passes for the typed tier: store-to-load forwarding, scalar promotion of list
#: elements across single-block loops (stores sunk to the exit, flushed on traps), and the
#: entry guards that keep assumed-distinct lists apart.
from .ir import Func, Val, Block, Loop, T_VOID, T_I64, T_F64, T_BOOL, T_PTR
from .ir import O_GEMM, elem_width
from .ir import O_ARG, O_CI, O_LOAD, O_STORE, O_CALL, O_IADD, O_ISHL, O_ICMP, O_IOR, O_NOT
from .ir import O_UCHK, K_JMP, K_BR, E_U8, E_B8, C_LE, S_FALLBACK, is_trap, is_effect, may_alias
from .opt import preheader

fn _width_shift(elem: int) -> int { return if elem == E_U8 or elem == E_B8 { 0 } else { 3 } }

fn _base_off(f: Func, i: int) -> tuple[int, int] {
    let v = f.vals[i]
    if v.op == O_CI { return (-1, v.imm) }
    if v.op == O_IADD and f.is_ci(v.args[1]) { return (v.args[0], f.vals[v.args[1]].imm) }
    return (i, 0)
}

fn _may_equal(f: Func, i: int, j: int) -> bool {
    if i == j { return true }
    let (bi, ci) = _base_off(f, i)
    let (bj, cj) = _base_off(f, j)
    if bi == bj { return ci == cj }
    return true
}

#: Forward stored values to later loads of the same element and drop repeated loads, block
#: by block. Returns true if anything changed.
pub fn forward(f: Func) -> bool {
    var fwd: list[int] = [-1] * f.vals.len()
    var hit = false
    f.compute_rpo()
    var ends: dict[int, list[tuple[int, int, int]]] = {}
    for b in f.rpo {
        let blk = f.blocks[b]
        var avail: list[tuple[int, int, int]] = []
        if blk.preds.len() == 1 and blk.preds[0] in ends { avail = ends[blk.preds[0]].copy() }
        var kept: list[int] = []
        for i in blk.insts {
            let v = f.vals[i]
            if v.op == O_LOAD {
                let p = v.args[0]
                let x = v.args[1]
                var found = -1
                for (q, j, val) in avail {
                    if q == p and j == x { found = val }
                }
                if found >= 0 and f.vals[found].ty == v.ty {
                    fwd[i] = found
                    hit = true
                    continue
                }
                avail.push((p, x, i))
            } elif v.op == O_STORE {
                let p = v.args[0]
                let x = v.args[1]
                var keep: list[tuple[int, int, int]] = []
                for (q, j, val) in avail {
                    if q == p {
                        if not _may_equal(f, x, j) { keep.push((q, j, val)) }
                    } elif not may_alias(f, p, q) {
                        keep.push((q, j, val))
                    }
                }
                keep.push((p, x, v.args[2]))
                avail = keep
            } elif v.op == O_CALL or v.op == O_GEMM or is_effect(v.op) {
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

#: Keep the elements of lists a single-block loop touches only at invariant indices in
#: registers across the loop. Returns true if any loop changed.
pub fn promote(f: Func) -> bool {
    f.analyze()
    var any = false
    for lp in f.loops {
        if lp.blocks.len() != 1 { continue }
        if _promote_loop(f, lp) { any = true }
    }
    return any
}

class _Elem {
    pub var ptr: int
    pub var index: int
    pub var kind: int
    pub var ty: int
    pub var param: int
    pub var written: bool

    pub fn init(self, ptr: int, index: int, kind: int, ty: int) {
        self.ptr = ptr
        self.index = index
        self.kind = kind
        self.ty = ty
        self.param = -1
        self.written = false
    }
}

fn _promote_loop(f: Func, lp: Loop) -> bool {
    let h = f.blocks[lp.header]
    if h.kind != K_BR or h.succ[0] != h.id or h.succ[1] == h.id { return false }
    let pre = preheader(f, lp)
    if pre < 0 { return false }
    var inside: set[int] = set()
    for p in h.params { inside.add(p) }
    for i in h.insts { inside.add(i) }
    var ptrs: list[int] = []
    var bad: set[int] = set()
    for i in h.insts {
        let v = f.vals[i]
        if v.op == O_CALL or v.op == O_GEMM { return false }
        if v.op != O_LOAD and v.op != O_STORE { continue }
        let p = v.args[0]
        if p not in ptrs { ptrs.push(p) }
        if v.args[1] in inside { bad.add(p) }
    }
    var elems: list[_Elem] = []
    var cands: list[int] = []
    for p in ptrs {
        if p in bad or f.vals[p].op != O_ARG { continue }
        var idxs: list[int] = []
        for i in h.insts {
            let v = f.vals[i]
            if (v.op == O_LOAD or v.op == O_STORE) and v.args[0] == p and v.args[1] not in idxs {
                idxs.push(v.args[1])
            }
        }
        var clash = false
        for (a, x) in idxs.enumerate() {
            for y in idxs[a + 1:] {
                if _may_equal(f, x, y) { clash = true }
            }
        }
        if clash { continue }
        var apart = true
        for q in ptrs {
            if q != p and may_alias(f, p, q) { apart = false }
        }
        if not apart { continue }
        cands.push(p)
    }
    if cands.len() == 0 { return false }
    var at: dict[str, int] = {}
    for i in h.insts {
        let v = f.vals[i]
        if v.op != O_LOAD and v.op != O_STORE or v.args[0] not in cands { continue }
        let key = f"{v.args[0]}:{v.args[1]}"
        if key not in at {
            let ty = if v.op == O_LOAD { v.ty } else { f.vals[v.args[2]].ty }
            at[key] = elems.len()
            elems.push(_Elem(v.args[0], v.args[1], v.imm, ty))
        }
        if v.op == O_STORE { elems[at[key]].written = true }
    }
    if elems.len() > 64 { return false }
    let exit = h.succ[1]
    let x = f.new_block()
    let xb = f.blocks[x]
    xb.kind = K_JMP
    xb.succ = [exit]
    xb.succ_args = [h.succ_args[1]]
    h.succ[1] = x
    h.succ_args[1] = []
    let pb = f.blocks[pre]
    var cur: list[int] = []
    for e in elems {
        let init = f.make(O_LOAD, e.ty, [e.ptr, e.index], e.kind, 0.0, pre)
        pb.insts.push(init)
        e.param = f.add_param(h.id, e.ty)
        let (eb, ec) = _base_off(f, e.index)
        f.elem_params[e.param] = (e.ptr * 1000003 + eb, ec)
        pb.succ_args[0].push(init)
        cur.push(e.param)
    }
    var fwd: list[int] = [-1] * f.vals.len()
    var kept: list[int] = []
    for i in h.insts {
        let v = f.vals[i]
        if (v.op == O_LOAD or v.op == O_STORE) and v.args[0] in cands {
            let k = at[f"{v.args[0]}:{v.args[1]}"]
            if v.op == O_LOAD {
                fwd[i] = cur[k]
            } else {
                cur[k] = v.args[2]
            }
            continue
        }
        if is_trap(v.op) {
            for (k, e) in elems.enumerate() {
                if not e.written { continue }
                v.flush.push(e.ptr)
                v.flush.push(e.index)
                v.flush.push(cur[k])
                v.flush.push(e.kind)
            }
        }
        kept.push(i)
    }
    h.insts = kept
    for (k, e) in elems.enumerate() { h.succ_args[0].push(cur[k]) }
    for (k, e) in elems.enumerate() {
        if not e.written { continue }
        let st = f.make(O_STORE, T_VOID, [e.ptr, e.index, cur[k]], e.kind, 0.0, x)
        xb.insts.push(st)
    }
    while fwd.len() < f.vals.len() { fwd.push(-1) }
    f.apply_fwd(fwd)
    return true
}

#: Guard at entry every list pair the passes assumed apart: overlapping storage falls back.
pub fn guard_distinct(f: Func) -> void {
    if f.distinct.len() == 0 { return }
    let entry = f.blocks[0]
    var at = 0
    for (k, i) in entry.insts.enumerate() {
        if f.vals[i].op == O_ARG { at = k + 1 }
    }
    var code: list[int] = []
    fn mk(op: int, ty: int, args: list[int], imm: int = 0) -> int {
        let id = f.make(op, ty, args, imm, 0.0, 0)
        code.push(id)
        return id
    }
    for (p, q) in f.distinct {
        let lp = _len_of(f, p)
        let lq = _len_of(f, q)
        if lp < 0 or lq < 0 { continue }
        let end_p = mk(O_IADD, T_I64, [p, mk(O_ISHL, T_I64, [lp, f.ci(_shift_of(f, p))])])
        let end_q = mk(O_IADD, T_I64, [q, mk(O_ISHL, T_I64, [lq, f.ci(_shift_of(f, q))])])
        let below = mk(O_ICMP, T_BOOL, [end_p, q], C_LE)
        let above = mk(O_ICMP, T_BOOL, [end_q, p], C_LE)
        let apart = mk(O_IOR, T_BOOL, [below, above])
        let overlap = mk(O_NOT, T_BOOL, [apart])
        mk(O_UCHK, T_VOID, [overlap], S_FALLBACK)
    }
    var rebuilt: list[int] = entry.insts[:at]
    for c in code { rebuilt.push(c) }
    for i in entry.insts[at:] { rebuilt.push(i) }
    entry.insts = rebuilt
}

fn _shift_of(f: Func, p: int) -> int {
    for v in f.vals {
        if (v.op == O_LOAD or v.op == O_STORE) and v.args.len() > 0 and v.args[0] == p {
            let w = elem_width(if v.elem != 0 { v.elem } else { v.imm })
            if w == 1 { return 0 }
            if w == 4 { return 2 }
            return 3
        }
    }
    return 3
}

fn _len_of(f: Func, p: int) -> int {
    let entry = f.blocks[0]
    let k = entry.insts.index(p)
    if k + 1 >= entry.insts.len() { return -1 }
    let n = entry.insts[k + 1]
    if f.vals[n].op != O_ARG { return -1 }
    return n
}
