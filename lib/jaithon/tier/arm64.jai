#: arm64 backend for the typed tier: address folding, liveness, linear-scan register
#: allocation with whole-interval spilling, parallel moves on edges, and encoding.
from .ir import Func, Val, Block, T_VOID, T_F64, T_BOOL, T_PTR, T_V2
from .ir import O_ARG, O_PARAM, O_CONST_I, O_CONST_F, O_IADD, O_ISUB, O_IMUL, O_IAND
from .ir import O_IOR, O_IXOR, O_INEG, O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FNEG, O_I2F
from .ir import O_ICMP, O_LOAD, O_STORE, O_GUARD, O_VLOAD, O_VSTORE, O_VFADD, O_VFMUL_S
from .ir import O_VFSUB, O_VFMUL, O_VZERO, O_VDUP, O_VLANE, O_VPACK, O_LDF, O_STF, O_ADDR, O_VLDF, O_VSTF
from .ir import K_JMP, K_RET
from .a64 import add_rr, sub_rr, add_ri, sub_ri, cmp_rr, cmp_ri, cmn_ri, mul_rr, lsl_ri
from .a64 import and_rr, orr_rr, eor_rr, and_low_mask, mov_rr, neg_r, mov_imm, scvtf
from .a64 import fadd, fsub, fmul, fdiv, fneg, fmov_dd, fmov_dx, fmov_xd, movi_d0, movz
from .a64 import ldr_d, str_d, ldr_q, str_q, ldr_x, str_x, b, b_cond, ret
from .a64 import vfadd, vfsub, vfmul, vfmul_elem, vmov, vzero, vdup, dup_lane, ins_hi
from jaithon.compile.jaic.bits import float_bits

let _XS0: int = 16
let _XS1: int = 17
let _DS0: int = 30
let _DS1: int = 31
let _GPR_POOL: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
let _FPR_POOL: list[int] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
]
let _SLOT: int = 1000

fn _is_fpr(ty: int) -> bool { return ty == T_F64 or ty == T_V2 }

fn _split(f: Func, idx: int) -> tuple[int, int] {
    let v = f.vals[idx]
    if v.op == O_CONST_I { return (-1, v.imm) }
    if v.op == O_IADD and f.vals[v.args[1]].op == O_CONST_I {
        return (v.args[0], f.vals[v.args[1]].imm)
    }
    return (idx, 0)
}

#: Fold `ptr[x + c]` into one `ptr + x*8` per block and a constant byte offset, and put
#: the entry block's arguments first.
fn _address(f: Func) -> void {
    for blk in f.blocks {
        var bases: dict[str, int] = {}
        var out: list[int] = []
        if blk.id == 0 {
            for i in blk.insts {
                if f.vals[i].op == O_ARG { out.push(i) }
            }
        }
        for i in blk.insts {
            let v = f.vals[i]
            if blk.id == 0 and v.op == O_ARG { continue }
            if v.op == O_LOAD or v.op == O_STORE or v.op == O_VLOAD or v.op == O_VSTORE {
                let ptr = v.args[0]
                let (x, c) = _split(f, v.args[1])
                var base = ptr
                if x >= 0 {
                    let key = f"{ptr}:{x}"
                    if key not in bases {
                        let a = f.make(O_ADDR, T_PTR, [ptr, x], 0, 0.0, blk.id)
                        out.push(a)
                        bases[key] = a
                    }
                    base = bases[key]
                }
                let width = 8
                v.imm = c * width
                if v.op == O_LOAD {
                    v.op = O_LDF
                    v.args = [base]
                } elif v.op == O_VLOAD {
                    v.op = O_VLDF
                    v.args = [base]
                } elif v.op == O_STORE {
                    v.op = O_STF
                    v.args = [base, v.args[2]]
                } else {
                    v.op = O_VSTF
                    v.args = [base, v.args[2]]
                }
            }
            out.push(i)
        }
        blk.insts = out
    }
    _drop_dead(f)
}

fn _drop_dead(f: Func) -> void {
    var changed = true
    while changed {
        changed = false
        let uses = f.use_counts()
        for blk in f.blocks {
            var kept: list[int] = []
            for i in blk.insts {
                let op = f.vals[i].op
                let effect = op == O_STF or op == O_VSTF or op == O_GUARD or op == O_ARG
                if uses[i] == 0 and not effect {
                    changed = true
                } else {
                    kept.push(i)
                }
            }
            blk.insts = kept
        }
    }
}

#: Where each value lives once allocation is done.
class _Alloc {
    pub var loc: list[int]
    pub var frame: int
    pub var saved: list[int]

    pub fn init(self, n: int) {
        self.loc = [-1] * n
        self.frame = 0
        self.saved = []
    }
}

fn _needs_loc(v: Val) -> bool {
    if v.ty == T_VOID or v.ty == T_BOOL { return false }
    return v.op != O_CONST_I
}

#: Live intervals as [start, end] per value, from block-level liveness.
fn _intervals(f: Func) -> tuple[list[int], list[int]] {
    let n = f.vals.len()
    var start: list[int] = [-1] * n
    var stop: list[int] = [-1] * n
    var bstart: list[int] = [0] * f.blocks.len()
    var bend: list[int] = [0] * f.blocks.len()
    var pos = 0
    var ipos: dict[int, int] = {}
    for blk in f.blocks {
        bstart[blk.id] = pos
        pos += 2
        for i in blk.insts {
            ipos[i] = pos
            pos += 2
        }
        bend[blk.id] = pos
        pos += 2
    }
    var use_sets: list[set[int]] = []
    var def_sets: list[set[int]] = []
    for blk in f.blocks {
        var uses: set[int] = set()
        var defs: set[int] = set()
        for p in blk.params { defs.add(p) }
        for i in blk.insts {
            for a in f.vals[i].args {
                if _needs_loc(f.vals[a]) and a not in defs { uses.add(a) }
            }
            defs.add(i)
        }
        if blk.ret >= 0 and _needs_loc(f.vals[blk.ret]) and blk.ret not in defs {
            uses.add(blk.ret)
        }
        for args in blk.succ_args {
            for a in args {
                if _needs_loc(f.vals[a]) and a not in defs { uses.add(a) }
            }
        }
        use_sets.push(uses)
        def_sets.push(defs)
    }
    var live_in: list[set[int]] = []
    var live_out: list[set[int]] = []
    for _blk in f.blocks {
        live_in.push(set())
        live_out.push(set())
    }
    var changed = true
    while changed {
        changed = false
        var k = f.blocks.len() - 1
        while k >= 0 {
            let blk = f.blocks[k]
            var out: set[int] = set()
            for s in blk.succ {
                for x in live_in[s] { out.add(x) }
            }
            var inn: set[int] = set()
            for x in use_sets[k] { inn.add(x) }
            for x in out {
                if x not in def_sets[k] { inn.add(x) }
            }
            if out.len() != live_out[k].len() or inn.len() != live_in[k].len() { changed = true }
            live_out[k] = out
            live_in[k] = inn
            k -= 1
        }
    }
    fn touch(v: int, p: int) -> void {
        if start[v] < 0 or p < start[v] { start[v] = p }
        if p > stop[v] { stop[v] = p }
    }
    for blk in f.blocks {
        for p in blk.params { touch(p, bstart[blk.id]) }
        for i in blk.insts {
            if _needs_loc(f.vals[i]) { touch(i, ipos[i]) }
            for a in f.vals[i].args {
                if _needs_loc(f.vals[a]) { touch(a, ipos[i]) }
            }
        }
        if blk.ret >= 0 and _needs_loc(f.vals[blk.ret]) { touch(blk.ret, bend[blk.id]) }
        for args in blk.succ_args {
            for a in args {
                if _needs_loc(f.vals[a]) { touch(a, bend[blk.id]) }
            }
        }
        for x in live_in[blk.id] { touch(x, bstart[blk.id]) }
        for x in live_out[blk.id] { touch(x, bend[blk.id]) }
    }
    return (start, stop)
}

fn _allocate(f: Func) -> _Alloc {
    let (start, stop) = _intervals(f)
    let alloc = _Alloc(f.vals.len())
    var order: list[int] = []
    for v in f.vals {
        if start[v.id] >= 0 and _needs_loc(v) { order.push(v.id) }
    }
    order.sort(|x| start[x] * 1000000 + x)
    var free_x: list[int] = []
    var free_d: list[int] = []
    var fixed_x: set[int] = set()
    var fixed_d: set[int] = set()
    for v in f.vals {
        if v.op == O_ARG and start[v.id] >= 0 {
            if v.imm >= 100 { fixed_d.add(v.imm - 100) } else { fixed_x.add(v.imm) }
        }
    }
    for r in _GPR_POOL {
        if r not in fixed_x { free_x.push(r) }
    }
    for r in _FPR_POOL {
        if r not in fixed_d { free_d.push(r) }
    }
    var active: list[int] = []
    var slots = 0
    var used_d: set[int] = set()
    for id in order {
        let v = f.vals[id]
        var keep: list[int] = []
        for a in active {
            if stop[a] <= start[id] {
                let r = alloc.loc[a]
                if _is_fpr(f.vals[a].ty) { free_d.insert(0, r) } else { free_x.insert(0, r) }
                if r < 0 { throw ValueError("tier: freed an unassigned register") }
            } else {
                keep.push(a)
            }
        }
        active = keep
        if v.op == O_ARG {
            alloc.loc[id] = if v.imm >= 100 { v.imm - 100 } else { v.imm }
            active.push(id)
            continue
        }
        let fpr = _is_fpr(v.ty)
        let pool = if fpr { free_d } else { free_x }
        if pool.len() > 0 {
            let r = pool.remove_at(0)
            alloc.loc[id] = r
            if fpr { used_d.add(r) }
            active.push(id)
            continue
        }
        var victim = id
        for a in active {
            if _is_fpr(f.vals[a].ty) == fpr and f.vals[a].op != O_ARG and stop[a] > stop[victim] {
                victim = a
            }
        }
        if victim != id {
            alloc.loc[id] = alloc.loc[victim]
            active.remove_at(active.index(victim))
            active.push(id)
        }
        if f.vals[victim].op == O_CONST_F {
            alloc.loc[victim] = -2
        } else {
            let width = if f.vals[victim].ty == T_V2 { 16 } else { 8 }
            slots = (slots + width - 1) // width * width
            alloc.loc[victim] = _SLOT + slots
            slots += width
        }
    }
    var saved: list[int] = []
    for r in [8, 9, 10, 11, 12, 13, 14, 15] {
        if r in used_d { saved.push(r) }
    }
    alloc.saved = saved
    let total = slots + saved.len() * 8
    alloc.frame = (total + 15) // 16 * 16
    return alloc
}

class _Fixup {
    pub var at: int
    pub var cond: int
    pub var target: int

    pub fn init(self, at: int, cond: int, target: int) {
        self.at = at
        self.cond = cond
        self.target = target
    }
}

#: Emits machine words for an allocated function.
class _Emitter {
    pub var f: Func
    pub var a: _Alloc
    pub var words: list[int]
    pub var labels: dict[int, int]
    pub var fixups: list[_Fixup]
    pub var flags_cond: int

    pub fn init(self, f: Func, a: _Alloc) {
        self.f = f
        self.a = a
        self.words = []
        self.labels = {}
        self.fixups = []
        self.flags_cond = -1
    }

    fn put(self, w: int) -> void { self.words.push(w & 0xFFFFFFFF) }

    fn slot_off(self, loc: int) -> int { return loc - _SLOT + self.a.saved.len() * 8 }

    fn const_d(self, v: Val, dst: int, temp: int = _XS1) -> void {
        let bits = float_bits(v.fimm)
        if bits == 0 {
            self.put(movi_d0(dst))
            return
        }
        for w in mov_imm(temp, bits) { self.put(w) }
        self.put(fmov_dx(dst, temp))
    }

    #: The x register holding `id`, loading or materialising into `scratch` when needed.
    fn gx(self, id: int, scratch: int) -> int {
        let v = self.f.vals[id]
        if v.op == O_CONST_I {
            for w in mov_imm(scratch, v.imm) { self.put(w) }
            return scratch
        }
        let loc = self.a.loc[id]
        if loc >= _SLOT {
            self.put(ldr_x(scratch, 31, self.slot_off(loc)))
            return scratch
        }
        return loc
    }

    fn gd(self, id: int, scratch: int) -> int {
        let v = self.f.vals[id]
        let loc = self.a.loc[id]
        if loc == -2 or loc < 0 and v.op == O_CONST_F {
            self.const_d(v, scratch)
            return scratch
        }
        if loc >= _SLOT {
            if v.ty == T_V2 {
                self.put(ldr_q(scratch, 31, self.slot_off(loc)))
            } else {
                self.put(ldr_d(scratch, 31, self.slot_off(loc)))
            }
            return scratch
        }
        return loc
    }

    fn dst(self, id: int) -> int {
        let loc = self.a.loc[id]
        if loc >= _SLOT or loc < 0 { return if _is_fpr(self.f.vals[id].ty) { _DS0 } else { _XS0 } }
        return loc
    }

    fn done(self, id: int, reg: int) -> void {
        let loc = self.a.loc[id]
        if loc < _SLOT { return }
        let ty = self.f.vals[id].ty
        if ty == T_V2 {
            self.put(str_q(reg, 31, self.slot_off(loc)))
        } elif ty == T_F64 {
            self.put(str_d(reg, 31, self.slot_off(loc)))
        } else {
            self.put(str_x(reg, 31, self.slot_off(loc)))
        }
    }

    pub fn prologue(self) -> void {
        if self.a.frame == 0 { return }
        self.put(sub_ri(31, 31, self.a.frame))
        for (k, r) in self.a.saved.enumerate() { self.put(str_d(r, 31, k * 8)) }
    }

    fn epilogue(self) -> void {
        if self.a.frame == 0 { return }
        for (k, r) in self.a.saved.enumerate() { self.put(ldr_d(r, 31, k * 8)) }
        self.put(add_ri(31, 31, self.a.frame))
    }

    fn branch(self, cond: int, target: int) -> void {
        self.fixups.push(_Fixup(self.words.len(), cond, target))
        self.put(0)
    }

    fn inst(self, id: int) -> void {
        let f = self.f
        let v = f.vals[id]
        let op = v.op
        let args = v.args
        if op == O_CONST_I or op == O_PARAM { return }
        if op == O_ARG {
            let loc = self.a.loc[id]
            if loc >= _SLOT { self.done(id, if v.imm >= 100 { v.imm - 100 } else { v.imm }) }
            return
        }
        if op == O_CONST_F {
            if self.a.loc[id] == -2 { return }
            let d = self.dst(id)
            self.const_d(v, d)
            self.done(id, d)
            return
        }
        if op == O_ICMP {
            let x = self.gx(args[0], _XS0)
            let rhs = f.vals[args[1]]
            if rhs.op == O_CONST_I and rhs.imm >= 0 and rhs.imm < 4096 {
                self.put(cmp_ri(x, rhs.imm))
            } elif rhs.op == O_CONST_I and rhs.imm < 0 and rhs.imm > -4096 {
                self.put(cmn_ri(x, -rhs.imm))
            } else {
                self.put(cmp_rr(x, self.gx(args[1], _XS1)))
            }
            self.flags_cond = v.imm
            return
        }
        if op == O_GUARD {
            self.branch(self.flags_cond ^ 1, -1)
            return
        }
        if op == O_STF {
            let base = self.gx(args[0], _XS0)
            self.put(str_d(self.gd(args[1], _DS1), base, v.imm))
            return
        }
        if op == O_VSTF {
            let base = self.gx(args[0], _XS0)
            self.put(str_q(self.gd(args[1], _DS1), base, v.imm))
            return
        }
        let d = self.dst(id)
        if op == O_LDF {
            self.put(ldr_d(d, self.gx(args[0], _XS0), v.imm))
        } elif op == O_VLDF {
            self.put(ldr_q(d, self.gx(args[0], _XS0), v.imm))
        } elif op == O_ADDR {
            self.put(add_rr(d, self.gx(args[0], _XS0), self.gx(args[1], _XS1), 3))
        } elif op == O_IADD or op == O_ISUB {
            let x = self.gx(args[0], _XS0)
            let rhs = f.vals[args[1]]
            var c = if rhs.op == O_CONST_I { rhs.imm } else { 1 << 20 }
            if op == O_ISUB { c = -c }
            if c >= 0 and c < 4096 {
                self.put(add_ri(d, x, c))
            } elif c < 0 and c > -4096 {
                self.put(sub_ri(d, x, -c))
            } elif op == O_IADD {
                self.put(add_rr(d, x, self.gx(args[1], _XS1)))
            } else {
                self.put(sub_rr(d, x, self.gx(args[1], _XS1)))
            }
        } elif op == O_IMUL {
            let x = self.gx(args[0], _XS0)
            let rhs = f.vals[args[1]]
            let sh = if rhs.op == O_CONST_I { _log2(rhs.imm) } else { -1 }
            if sh >= 0 {
                self.put(lsl_ri(d, x, sh))
            } else {
                self.put(mul_rr(d, x, self.gx(args[1], _XS1)))
            }
        } elif op == O_IAND {
            let x = self.gx(args[0], _XS0)
            let rhs = f.vals[args[1]]
            let ones = if rhs.op == O_CONST_I { _log2(rhs.imm + 1) } else { -1 }
            if ones > 0 and ones < 64 {
                self.put(and_low_mask(d, x, ones))
            } else {
                self.put(and_rr(d, x, self.gx(args[1], _XS1)))
            }
        } elif op == O_IOR {
            self.put(orr_rr(d, self.gx(args[0], _XS0), self.gx(args[1], _XS1)))
        } elif op == O_IXOR {
            self.put(eor_rr(d, self.gx(args[0], _XS0), self.gx(args[1], _XS1)))
        } elif op == O_INEG {
            self.put(neg_r(d, self.gx(args[0], _XS0)))
        } elif op == O_I2F {
            self.put(scvtf(d, self.gx(args[0], _XS0)))
        } elif op == O_FADD {
            self.put(fadd(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_FSUB {
            self.put(fsub(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_FMUL {
            self.put(fmul(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_FDIV {
            self.put(fdiv(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_FNEG {
            self.put(fneg(d, self.gd(args[0], _DS0)))
        } elif op == O_VFADD {
            self.put(vfadd(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_VFSUB {
            self.put(vfsub(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_VFMUL {
            self.put(vfmul(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1)))
        } elif op == O_VFMUL_S {
            self.put(vfmul_elem(d, self.gd(args[0], _DS0), self.gd(args[1], _DS1), 0))
        } elif op == O_VZERO {
            self.put(vzero(d))
        } elif op == O_VDUP {
            self.put(vdup(d, self.gd(args[0], _DS0)))
        } elif op == O_VLANE {
            self.put(dup_lane(d, self.gd(args[0], _DS0), v.imm))
        } elif op == O_VPACK {
            let lo = self.gd(args[0], _DS0)
            let hi = self.gd(args[1], _DS1)
            if d == hi {
                self.put(fmov_dd(_DS1, hi))
                self.put(fmov_dd(d, lo))
                self.put(ins_hi(d, _DS1))
            } else {
                self.put(fmov_dd(d, lo))
                self.put(ins_hi(d, hi))
            }
        } else {
            throw ValueError(f"tier: no arm64 lowering for op {op}")
        }
        self.done(id, d)
    }

    #: Copy every argument into its block parameter as one parallel move.
    fn moves(self, target: int, args: list[int]) -> void {
        let f = self.f
        let params = f.blocks[target].params
        var dsts: list[int] = []
        var srcs: list[int] = []
        var vals: list[int] = []
        for (k, p) in params.enumerate() {
            let a = args[k]
            let sl = if f.vals[a].op == O_CONST_I or self.a.loc[a] == -2 {
                -100 - a
            } else {
                self.a.loc[a]
            }
            if sl == self.a.loc[p] { continue }
            dsts.push(self.a.loc[p])
            srcs.push(sl)
            vals.push(p)
        }
        while dsts.len() > 0 {
            var pick = -1
            for (k, dl) in dsts.enumerate() {
                var blocked = false
                for (j, sl) in srcs.enumerate() {
                    if j != k and sl == dl and self._same_class(vals[j], vals[k]) { blocked = true }
                }
                if not blocked {
                    pick = k
                    break
                }
            }
            if pick >= 0 {
                self.move1(vals[pick], dsts[pick], srcs[pick])
                dsts.remove_at(pick)
                srcs.remove_at(pick)
                vals.remove_at(pick)
                continue
            }
            let p = vals[0]
            let fpr = _is_fpr(f.vals[p].ty)
            let scratch = if fpr { -50 } else { -51 }
            let held = dsts[0]
            self.move1(p, scratch, held)
            for (j, sl) in srcs.enumerate() {
                if sl == held and self._same_class(vals[j], p) { srcs[j] = scratch }
            }
        }
    }

    fn _same_class(self, a: int, b2: int) -> bool {
        return _is_fpr(self.f.vals[a].ty) == _is_fpr(self.f.vals[b2].ty)
    }

    fn move1(self, p: int, dl: int, sl: int) -> void {
        let ty = self.f.vals[p].ty
        let fpr = _is_fpr(ty)
        var src = -1
        if sl <= -100 {
            let cv = self.f.vals[-100 - sl]
            src = if fpr { _DS0 } else { _XS0 }
            if fpr {
                self.const_d(cv, src, _XS0)
            } else {
                for w in mov_imm(src, cv.imm) { self.put(w) }
            }
        } elif sl == -50 {
            src = _DS1
        } elif sl == -51 {
            src = _XS1
        } elif sl >= _SLOT {
            src = if fpr { _DS0 } else { _XS0 }
            if ty == T_V2 {
                self.put(ldr_q(src, 31, self.slot_off(sl)))
            } elif fpr {
                self.put(ldr_d(src, 31, self.slot_off(sl)))
            } else {
                self.put(ldr_x(src, 31, self.slot_off(sl)))
            }
        } else {
            src = sl
        }
        if dl == -50 {
            self.put(vmov(_DS1, src))
            return
        }
        if dl == -51 {
            self._reg_move(ty, _XS1, src)
            return
        }
        if dl >= _SLOT {
            if ty == T_V2 {
                self.put(str_q(src, 31, self.slot_off(dl)))
            } elif fpr {
                self.put(str_d(src, 31, self.slot_off(dl)))
            } else {
                self.put(str_x(src, 31, self.slot_off(dl)))
            }
            return
        }
        self._reg_move(ty, dl, src)
    }

    fn _reg_move(self, ty: int, dst: int, src: int) -> void {
        if dst == src { return }
        if ty == T_V2 {
            self.put(vmov(dst, src))
        } elif ty == T_F64 {
            self.put(fmov_dd(dst, src))
        } else {
            self.put(mov_rr(dst, src))
        }
    }

    pub fn block(self, blk: Block, next: int) -> void {
        self.labels[blk.id] = self.words.len()
        for i in blk.insts { self.inst(i) }
        if blk.kind == K_RET {
            if blk.ret >= 0 {
                let rv = self.f.vals[blk.ret]
                if rv.ty == T_F64 {
                    self.put(fmov_xd(1, self.gd(blk.ret, _DS0)))
                } else {
                    let r = self.gx(blk.ret, _XS0)
                    if r != 1 { self.put(mov_rr(1, r)) }
                }
            }
            self.put(movz(0, 0, 0))
            self.epilogue()
            self.put(ret())
        } elif blk.kind == K_JMP {
            self.moves(blk.succ[0], blk.succ_args[0])
            if blk.succ[0] != next { self.branch(-1, blk.succ[0]) }
        } else {
            let cond = self.flags_cond
            if blk.succ[0] == next {
                self.branch(cond ^ 1, blk.succ[1])
            } else {
                self.branch(cond, blk.succ[0])
                if blk.succ[1] != next { self.branch(-1, blk.succ[1]) }
            }
        }
    }

    pub fn finish(self) -> list[int] {
        self.labels[-1] = self.words.len()
        self.put(movz(0, 1, 0))
        self.epilogue()
        self.put(ret())
        for fx in self.fixups {
            let off = self.labels[fx.target] - fx.at
            self.words[fx.at] = if fx.cond < 0 { b(off) } else { b_cond(fx.cond, off) }
        }
        return self.words
    }
}

fn _log2(x: int) -> int {
    if x <= 0 or x & x - 1 != 0 { return -1 }
    var n = 0
    while 1 << n < x { n += 1 }
    return n
}

#: Machine words for `f`, following the tier calling convention: int and pointer
#: arguments in x0-x7, floats in d0-d7, status in x0 and the result bits in x1.
pub fn lower_arm64(f: Func) -> list[int] {
    _address(f)
    let alloc = _allocate(f)
    let e = _Emitter(f, alloc)
    e.prologue()
    for (k, blk) in f.blocks.enumerate() {
        let next = if k + 1 < f.blocks.len() { f.blocks[k + 1].id } else { -2 }
        e.block(blk, next)
    }
    return e.finish()
}
