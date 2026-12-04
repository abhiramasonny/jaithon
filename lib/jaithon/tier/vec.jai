#: Loop vectorizer for the typed tier: single-block counted loops over float lists whose
#: accesses are contiguous in the induction variable run two double or four float32 lanes at a
#: time (unrolled twice), with the original loop as the remainder. Lane-wise, so bit-exact.
from .ir import Func, Val, Block, Loop, T_VOID, T_I64, T_F64, T_BOOL, T_V2, E_F64, T_F32, T_V4, E_F32
from .ir import O_ISUB
from .ir import O_PARAM, O_CI, O_CF, O_IADD, O_ICMP, O_LOAD, O_STORE, O_FADD, O_FSUB, O_FMUL
from .ir import O_FDIV, O_FNEG, O_FSQRT, O_VLOAD, O_VSTORE, O_VADD, O_VSUB, O_VMUL, O_VDIV
from .ir import O_VNEG, O_VSQRT, O_VSPLAT, K_JMP, K_BR, C_LT, may_alias
from .opt import preheader
from .unroll import counted, _uses_outside

#: Lanes per vector and vectors per iteration.
pub const VF: int = 2
pub const INTERLEAVE: int = 2

let _VOP: dict[int, int] = {
    O_FADD: O_VADD,
    O_FSUB: O_VSUB,
    O_FMUL: O_VMUL,
    O_FDIV: O_VDIV,
    O_FNEG: O_VNEG,
    O_FSQRT: O_VSQRT,
}

#: Vectorize every eligible innermost loop. Returns true if any changed.
pub fn vectorize(f: Func) -> bool {
    var any = false
    var guard = 0
    while guard < 32 {
        guard += 1
        f.analyze()
        var done = false
        for lp in f.loops {
            if lp.blocks.len() != 1 { continue }
            if _vectorize(f, lp) {
                done = true
                any = true
                break
            }
        }
        if not done { break }
    }
    return any
}

fn _vectorize(f: Func, lp: Loop) -> bool {
    let h = f.blocks[lp.header]
    if h.params.len() != 1 or h.hint == 7 { return false }
    let c = counted(f, lp)
    if c is null { return false }
    let cc = c ?? (throw ValueError("tier: counted"))
    if h.succ_args[1].len() != 0 { return false }
    if _uses_outside(f, lp).len() != 0 { return false }
    let iv = cc.iv
    var inside: set[int] = set()
    inside.add(iv)
    for i in h.insts { inside.add(i) }
    var lane_index: set[int] = set()
    lane_index.add(iv)
    var lanes: set[int] = set()
    var stores: list[int] = []
    var loads: list[int] = []
    var work = 0
    var single = -1
    fn kind(elem: int, ty: int) -> bool {
        let s = if elem == E_F64 and ty == T_F64 {
            0
        } elif elem == E_F32 and ty == T_F32 {
            1
        } else {
            -1
        }
        if s < 0 or single >= 0 and single != s { return false }
        single = s
        return true
    }
    for i in h.insts {
        let v = f.vals[i]
        let op = v.op
        if i == cc.next or i == h.cond { continue }
        if op == O_IADD or op == O_ISUB {
            let a = v.args[0]
            let b = v.args[1]
            if a in lane_index and b not in inside or
                op == O_IADD and b in lane_index and a not in inside and a != iv {
                if a in lane_index and b in lane_index { return false }
                lane_index.add(i)
                continue
            }
            return false
        }
        if op == O_LOAD {
            if not kind(v.imm, v.ty) or v.args[1] not in lane_index { return false }
            loads.push(i)
            lanes.add(i)
            continue
        }
        if op == O_STORE {
            if not kind(v.imm, f.vals[v.args[2]].ty) or v.args[1] not in lane_index { return false }
            stores.push(i)
            continue
        }
        if op in _VOP {
            if not kind(if v.ty == T_F32 { E_F32 } else { E_F64 }, v.ty) { return false }
            lanes.add(i)
            work += 1
            continue
        }
        return false
    }
    if stores.len() == 0 or single < 0 { return false }
    let vf = if single == 1 { 4 } else { VF }
    let vty = if single == 1 { T_V4 } else { T_V2 }
    let elem = if single == 1 { E_F32 } else { E_F64 }
    let shift = if single == 1 { 2 } else { 3 }
    for i in lane_index {
        if i == iv { continue }
        for j in h.insts {
            let v = f.vals[j]
            if v.op == O_LOAD or v.op == O_STORE {
                continue
            }
            if i in v.args and v.op != O_IADD and v.op != O_ISUB and j != cc.next { return false }
        }
    }
    for s in stores {
        let sv = f.vals[s]
        for l in loads {
            let lv = f.vals[l]
            if lv.args[0] == sv.args[0] {
                if lv.args[1] != sv.args[1] { return false }
            } elif may_alias(f, lv.args[0], sv.args[0]) {
                return false
            }
        }
        for s2 in stores {
            let v2 = f.vals[s2]
            if s2 != s and v2.args[0] != sv.args[0] and may_alias(f, v2.args[0], sv.args[0]) {
                return false
            }
            if s2 != s and v2.args[0] == sv.args[0] and v2.args[1] == sv.args[1] { return false }
        }
    }
    let pre = preheader(f, lp)
    if pre < 0 { return false }
    var lanes_per = if single == 1 and work <= 8 { 4 } else { INTERLEAVE }
    if f.is_ci(cc.start) and f.is_ci(cc.stop) and f.vals[cc.stop].imm - f.vals[cc.start].imm < 32 {
        lanes_per = 1
    }
    let step = vf * lanes_per
    let pb = f.blocks[pre]
    let start = pb.succ_args[0][0]
    let vg = f.new_block()
    let vh = f.new_block()
    let vx = f.new_block()
    let rg = f.new_block()
    pb.succ = [vg]
    pb.succ_args = [[]]
    let vgb = f.blocks[vg]
    let last0 = f.emit(vg, O_IADD, T_I64, [start, f.ci(step - 1)])
    let enter = f.emit(vg, O_ICMP, T_BOOL, [last0, cc.stop], C_LT)
    var splat: dict[int, int] = {}
    fn uniform(x: int) -> int {
        let have = splat.get(x, -1)
        if have >= 0 { return have }
        let sp = f.emit(vg, O_VSPLAT, vty, [x])
        splat[x] = sp
        return sp
    }
    vgb.kind = K_BR
    vgb.cond = enter
    vgb.succ = [vh, rg]
    let j = f.add_param(vh, T_I64)
    let vb = f.blocks[vh]
    var ptr_keys: list[str] = []
    var ptr_param: dict[str, int] = {}
    var entry_args: list[int] = [start]
    fn key_of(i: int) -> str {
        let v = f.vals[i]
        let idx = v.args[1]
        if idx == iv { return f"{v.args[0]}:-" }
        let x = f.vals[idx]
        if x.op == O_IADD and x.args[0] == iv and x.args[1] not in inside {
            return f"{v.args[0]}:{x.args[1]}"
        }
        if x.op == O_IADD and x.args[1] == iv and x.args[0] not in inside {
            return f"{v.args[0]}:{x.args[0]}"
        }
        return ""
    }
    for i in loads + stores {
        let k = key_of(i)
        if k == "" or k in ptr_param { continue }
        let v = f.vals[i]
        let inv_text = k.split(":")[1]
        var first = start
        if inv_text != "-" { first = f.emit(vg, O_IADD, T_I64, [int(inv_text), start]) }
        let scaled = f.emit(vg, 16, T_I64, [first, f.ci(shift)])
        let base = f.emit(vg, O_IADD, 4, [v.args[0], scaled])
        ptr_keys.push(k)
        ptr_param[k] = f.add_param(vh, 4)
        entry_args.push(base)
    }
    vgb.succ_args = [entry_args, [start]]
    for u in 0..lanes_per {
        let ju = if u == 0 { j } else { f.emit(vh, O_IADD, T_I64, [j, f.ci(u * vf)]) }
        var map: dict[int, int] = {}
        map[iv] = ju
        for i in h.insts {
            let v = f.vals[i]
            if i == cc.next or i == h.cond { continue }
            if v.op == O_IADD or v.op == O_ISUB {
                var args: list[int] = []
                for a in v.args { args.push(map.get(a, a)) }
                map[i] = f.emit(vh, v.op, T_I64, args)
            } elif v.op == O_LOAD {
                let k = key_of(i)
                if k != "" {
                    map[i] = f.emit(vh, O_VLOAD, vty, [ptr_param[k], f.ci(u * vf)], elem)
                } else {
                    map[i] = f.emit(vh, O_VLOAD, vty, [v.args[0], map[v.args[1]]], elem)
                }
            } elif v.op == O_STORE {
                let x = v.args[2]
                let val = if x in lanes { map[x] } else { uniform(x) }
                let k = key_of(i)
                if k != "" {
                    f.emit(vh, O_VSTORE, T_VOID, [ptr_param[k], f.ci(u * vf), val], elem)
                } else {
                    f.emit(vh, O_VSTORE, T_VOID, [v.args[0], map[v.args[1]], val], elem)
                }
            } else {
                var args: list[int] = []
                for a in v.args { args.push(if a in lanes { map[a] } else { uniform(a) }) }
                map[i] = f.emit(vh, _VOP[v.op], vty, args)
            }
        }
    }
    let jn = f.emit(vh, O_IADD, T_I64, [j, f.ci(step)])
    let last = f.emit(vh, O_IADD, T_I64, [jn, f.ci(step - 1)])
    let again = f.emit(vh, O_ICMP, T_BOOL, [last, cc.stop], C_LT)
    vb.kind = K_BR
    vb.cond = again
    vb.succ = [vh, vx]
    var back: list[int] = [jn]
    for k in ptr_keys { back.push(f.emit(vh, O_IADD, 4, [ptr_param[k], f.ci(step << shift)])) }
    vb.succ_args = [back, [jn]]
    vb.hint = 1
    let jx = f.add_param(vx, T_I64)
    let vxb = f.blocks[vx]
    vxb.kind = K_JMP
    vxb.succ = [rg]
    vxb.succ_args = [[jx]]
    let jr = f.add_param(rg, T_I64)
    let rgb = f.blocks[rg]
    let more = f.emit(rg, O_ICMP, T_BOOL, [jr, cc.stop], C_LT)
    rgb.kind = K_BR
    rgb.cond = more
    rgb.succ = [h.id, h.succ[1]]
    rgb.succ_args = [[jr], []]
    h.hint = 7
    return true
}
