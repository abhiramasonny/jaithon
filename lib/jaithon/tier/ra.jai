#: Linear-scan register allocation for the typed tier: block liveness, live intervals with
#: holes, hints that coalesce block-parameter moves, splitting at calls and spilling.
from .ir import Func, Val, Block, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, T_V2, T_F32, T_V4
from .ir import O_ARG, O_PARAM, O_CI, O_CF, O_CALL, O_NOP, O_CCALL, O_ADDO, O_SUBO, O_NEGO, O_INDEX, O_GEMM, is_trap

#: Registers are numbered 0-31 for x0-x30 and 32-63 for v0-v31; spill slots from 1000.
pub const FPR: int = 32
pub const SLOT: int = 1000

let _GPR_CALLER: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
let _GPR_CALLEE: list[int] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
let _FPR_CALLER: list[int] = [
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
]
let _FPR_CALLEE: list[int] = [40, 41, 42, 43, 44, 45, 46, 47]

#: True when values of type `ty` live in v registers.
pub fn is_fpr(ty: int) -> bool { return ty == T_F64 or ty == T_V2 or ty == T_F32 or ty == T_V4 }

#: True when value `v` needs a register or slot of its own.
pub fn needs_loc(v: Val) -> bool {
    if v.ty == T_VOID { return false }
    if v.op == O_CI or v.op == O_CF { return false }
    return true
}

fn _nl(f: Func, x: int) -> bool { return needs_loc(f.vals[x]) and x not in f.fused }

#: The allocation result: a location per value, the frame shape and the saved registers.
pub class Alloc {
    pub var loc: list[int]
    pub var slots: int
    pub var saved: list[int]
    pub var pos: list[int]
    pub var bstart: list[int]
    pub var bend: list[int]
    pub var order: list[int]

    pub fn init(self, n: int) {
        self.loc = [-1] * n
        self.slots = 0
        self.saved = []
        self.pos = [-1] * n
        self.bstart = []
        self.bend = []
        self.order = []
    }
}

class _Interval {
    pub var v: int
    pub var ranges: list[int]
    pub var uses: list[int]
    pub var fpr: bool
    pub var wide: bool
    pub var cross: bool
    pub var hint: int
    pub var hint_from: int
    pub var reg: int
    pub var weight: float

    pub fn init(self, v: int, fpr: bool, wide: bool) {
        self.v = v
        self.ranges = []
        self.uses = []
        self.fpr = fpr
        self.wide = wide
        self.cross = false
        self.hint = -1
        self.hint_from = -1
        self.reg = -1
        self.weight = 0.0
    }

    pub fn start(self) -> int { return self.ranges[0] }

    pub fn end(self) -> int { return self.ranges[self.ranges.len() - 1] }

    pub fn covers(self, p: int) -> bool {
        var k = 0
        while k < self.ranges.len() {
            if p >= self.ranges[k] and p < self.ranges[k + 1] { return true }
            if p < self.ranges[k] { return false }
            k += 2
        }
        return false
    }

    #: Record [s, e); `normalize` sorts and merges once every range is in.
    pub fn add(self, s: int, e: int) -> void {
        self.ranges.push(s)
        self.ranges.push(e)
    }

    #: Start the ranges that begin at block start `bs` at the definition `d` instead.
    pub fn define(self, bs: int, d: int) -> void {
        var hit = false
        var k = 0
        while k < self.ranges.len() {
            if self.ranges[k] == bs and self.ranges[k + 1] > d {
                self.ranges[k] = d
                hit = true
            }
            k += 2
        }
        if not hit { self.add(d, d + 1) }
    }

    #: Sort and merge the ranges and the uses.
    pub fn normalize(self) -> void {
        var pairs: list[tuple[int, int]] = []
        var k = 0
        while k < self.ranges.len() {
            if self.ranges[k] < self.ranges[k + 1] {
                pairs.push((self.ranges[k], self.ranges[k + 1]))
            }
            k += 2
        }
        pairs.sort(|pr| pr[0])
        var out: list[int] = []
        for (s, e) in pairs {
            let m = out.len()
            if m > 0 and s <= out[m - 1] {
                if e > out[m - 1] { out[m - 1] = e }
            } else {
                out.push(s)
                out.push(e)
            }
        }
        self.ranges = out
        self.uses.sort()
    }

    #: First position at or after `p` where this interval and `o` both are live, or -1.
    pub fn intersect(self, o: _Interval, p: int) -> int {
        var i = 0
        var j = 0
        while i < self.ranges.len() and j < o.ranges.len() {
            let s1 = self.ranges[i]
            let e1 = self.ranges[i + 1]
            let s2 = o.ranges[j]
            let e2 = o.ranges[j + 1]
            let s = if s1 > s2 { s1 } else { s2 }
            let e = if e1 < e2 { e1 } else { e2 }
            if s < e and e > p { return if s > p { s } else { p } }
            if e1 <= e2 { i += 2 } else { j += 2 }
        }
        return -1
    }

    #: The first use at or after `p`, or a large number.
    pub fn next_use(self, p: int) -> int {
        for u in self.uses {
            if u >= p { return u }
        }
        return 1 << 40
    }
}

#: Block order for code layout: reverse postorder with each loop kept contiguous.
pub fn layout(f: Func) -> list[int] {
    var order: list[int] = []
    var placed: set[int] = set()
    fn place(b: int) -> void {
        if b in placed { return }
        placed.add(b)
        order.push(b)
    }
    for b in f.rpo {
        if b in placed { continue }
        let li = if b < f.loop_of.len() { f.loop_of[b] } else { -1 }
        if li >= 0 and f.loops[li].header == b {
            var outer = li
            while f.loops[outer].parent >= 0 and f.loops[f.loops[outer].parent].header == b {
                outer = f.loops[outer].parent
            }
            let members = f.loops[outer].blocks
            for x in f.rpo {
                if x in members { place(x) }
            }
        } else {
            place(b)
        }
    }
    return order
}

#: Allocate registers for `f` with block order `order`; `call_pos` collects call positions.
pub fn allocate(f: Func, order: list[int]) -> Alloc {
    let n = f.vals.len()
    let al = Alloc(n)
    al.order = order
    let nb = f.blocks.len()
    var bstart: list[int] = [0] * nb
    var bend: list[int] = [0] * nb
    var p = 0
    var calls: list[int] = []
    for b in order {
        let blk = f.blocks[b]
        bstart[b] = p
        p += 2
        for i in blk.insts {
            al.pos[i] = p
            if f.vals[i].op == O_CALL or f.vals[i].op == O_CCALL or f.vals[i].op == O_GEMM {
                calls.push(p)
            }
            p += 2
        }
        bend[b] = p
        p += 2
    }
    al.bstart = bstart
    al.bend = bend
    var live_in: list[set[int]] = []
    for _b in 0..nb { live_in.push(set()) }
    var changed = true
    var rev: list[int] = order.copy()
    rev.reverse()
    while changed {
        changed = false
        for b in rev {
            let blk = f.blocks[b]
            var live: set[int] = set()
            for (k, s) in blk.succ.enumerate() {
                let sb = f.blocks[s]
                for x in live_in[s] {
                    if x not in sb.params { live.add(x) }
                }
                for a in blk.succ_args[k] {
                    if _nl(f, a) { live.add(a) }
                }
            }
            for r in blk.rets {
                if _nl(f, r) { live.add(r) }
            }
            if blk.cond >= 0 and _nl(f, blk.cond) { live.add(blk.cond) }
            var k = blk.insts.len() - 1
            while k >= 0 {
                let v = f.vals[blk.insts[k]]
                if v.id in live { live.remove(v.id) }
                for a in v.args {
                    if _nl(f, a) { live.add(a) }
                }
                for (j, a) in v.flush.enumerate() {
                    if j % 4 != 3 and _nl(f, a) { live.add(a) }
                }
                k -= 1
            }
            for prm in blk.params {
                if prm in live { live.remove(prm) }
            }
            if live.len() != live_in[b].len() {
                live_in[b] = live
                changed = true
            } else {
                for x in live {
                    if x not in live_in[b] {
                        live_in[b] = live
                        changed = true
                        break
                    }
                }
            }
        }
    }
    var ivs: list[_Interval?] = [null] * n
    fn iv(x: int) -> _Interval {
        let have = ivs[x]
        if have is not null { return have ?? (throw ValueError("tier: interval")) }
        let ty = f.vals[x].ty
        let made = _Interval(x, is_fpr(ty), ty == T_V2 or ty == T_V4)
        ivs[x] = made
        return made
    }
    for b in rev {
        let blk = f.blocks[b]
        let bs = bstart[b]
        let be = bend[b]
        let freq = _freq(f, b)
        var live: set[int] = set()
        for (k, s) in blk.succ.enumerate() {
            let sb = f.blocks[s]
            for x in live_in[s] {
                if x not in sb.params { live.add(x) }
            }
            for (j, a) in blk.succ_args[k].enumerate() {
                if _nl(f, a) {
                    live.add(a)
                    iv(a).uses.push(be)
                    iv(a).weight += freq
                    let prm = sb.params[j]
                    if iv(a).hint_from < 0 { iv(a).hint_from = prm }
                }
            }
        }
        for r in blk.rets {
            if _nl(f, r) {
                live.add(r)
                iv(r).uses.push(be)
                iv(r).weight += freq
            }
        }
        if blk.cond >= 0 and _nl(f, blk.cond) {
            live.add(blk.cond)
            iv(blk.cond).uses.push(be)
            iv(blk.cond).weight += freq
        }
        for x in live { iv(x).add(bs, be + 1) }
        var k = blk.insts.len() - 1
        while k >= 0 {
            let i = blk.insts[k]
            let v = f.vals[i]
            let ip = al.pos[i]
            if _nl(f, i) {
                let me = iv(i)
                me.define(bs, if v.op == O_ARG {
                    bs
                } elif is_trap(v.op) and not _reuses_operand(v) {
                    ip
                } else {
                    ip + 1
                })
                me.weight += freq
                if i in live { live.remove(i) }
                if v.op == O_ARG and v.imm < 8 { me.hint = v.imm }
                if v.op == O_ARG and v.imm >= 1000 and v.imm < 1008 { me.hint = FPR + v.imm - 1000 }
            }
            var used: list[int] = v.args.copy()
            for (j, a) in v.flush.enumerate() {
                if j % 4 != 3 { used.push(a) }
            }
            for a in used {
                if not _nl(f, a) { continue }
                let it = iv(a)
                it.add(bs, ip + 1)
                it.uses.push(ip)
                it.weight += freq
                live.add(a)
            }
            if v.args.len() > 0 and _nl(f, i) {
                let a0 = v.args[0]
                if _nl(f, a0) and is_fpr(f.vals[a0].ty) == is_fpr(v.ty) and iv(i).hint_from < 0 {
                    iv(i).hint_from = a0
                }
            }
            k -= 1
        }
        for prm in blk.params {
            let it = iv(prm)
            it.define(bs, bs)
            if prm in live { live.remove(prm) }
        }
        let li = if b < f.loop_of.len() { f.loop_of[b] } else { -1 }
        if li >= 0 and f.loops[li].header == b {
            var loop_end = be
            for m in f.loops[li].blocks {
                if bend[m] > loop_end { loop_end = bend[m] }
            }
            for x in live { iv(x).add(bs, loop_end + 1) }
        }
    }
    var list_ivs: list[_Interval] = []
    for x in ivs {
        if x is not null {
            let it = x ?? (throw ValueError("tier: interval"))
            it.normalize()
            if it.ranges.len() == 0 { continue }
            for c in calls {
                if it.covers(c) and it.covers(c + 1) and it.start() < c { it.cross = true }
            }
            list_ivs.push(it)
        }
    }
    list_ivs.sort(|it| it.start() * 4096 + (it.v & 4095))
    _scan(f, al, list_ivs)
    return al
}

fn _freq(f: Func, b: int) -> float {
    var li = if b < f.loop_of.len() { f.loop_of[b] } else { -1 }
    var w = 1.0
    while li >= 0 {
        w *= 8.0
        li = f.loops[li].parent
    }
    return w
}

fn _density(it: _Interval) -> float { return it.weight / float(it.end() - it.start() + 8) }

fn _reuses_operand(v: Val) -> bool {
    if v.op != O_ADDO and v.op != O_SUBO and v.op != O_NEGO and v.op != O_INDEX { return false }
    for a in v.args {
        if a in v.flush { return false }
    }
    return true
}

fn _scan(f: Func, al: Alloc, ivs: list[_Interval]) -> void {
    var active: list[_Interval] = []
    var inactive: list[_Interval] = []
    var by_v: dict[int, _Interval] = {}
    var hinted_by: dict[int, list[_Interval]] = {}
    for it in ivs {
        by_v[it.v] = it
        if it.hint_from >= 0 {
            if it.hint_from not in hinted_by { hinted_by[it.hint_from] = [] }
            hinted_by[it.hint_from].push(it)
        }
    }
    var used_regs: set[int] = set()
    var slot_free: list[int] = []
    for cur in ivs {
        let pos = cur.start()
        var na: list[_Interval] = []
        for it in active {
            if it.end() <= pos {
                continue
            } elif not it.covers(pos) {
                inactive.push(it)
            } else {
                na.push(it)
            }
        }
        active = na
        var ni: list[_Interval] = []
        for it in inactive {
            if it.end() <= pos {
                continue
            } elif it.covers(pos) {
                active.push(it)
            } else {
                ni.push(it)
            }
        }
        inactive = ni
        let pool = _pool(cur)
        var free_until: dict[int, int] = {}
        for r in pool { free_until[r] = 1 << 40 }
        for it in active {
            if it.reg >= 0 and it.reg in free_until { free_until[it.reg] = 0 }
        }
        for it in inactive {
            if it.reg >= 0 and it.reg in free_until and free_until[it.reg] > 0 {
                let x = it.intersect(cur, pos)
                if x >= 0 and x < free_until[it.reg] { free_until[it.reg] = x }
            }
        }
        var want = cur.hint
        if want < 0 and cur.hint_from >= 0 {
            let h = by_v.get(cur.hint_from, null)
            if h is not null {
                let hh = h ?? (throw ValueError("tier: hint"))
                if hh.reg >= 0 and hh.reg < SLOT { want = hh.reg }
            }
        }
        if want < 0 {
            for it in hinted_by.get(cur.v, []) {
                if it.reg >= 0 and it.reg < SLOT {
                    want = it.reg
                    break
                }
            }
        }
        var best = -1
        var best_until = -1
        let end = cur.end()
        if want >= 0 and want in free_until and free_until[want] >= end { best = want }
        if best < 0 {
            for r in pool {
                let u = free_until[r]
                if u >= end {
                    best = r
                    break
                }
                if u > best_until and u > pos {
                    best_until = u
                }
            }
        }
        if best >= 0 {
            cur.reg = best
            al.loc[cur.v] = best
            used_regs.add(best)
            active.push(cur)
            continue
        }
        var cands: list[_Interval] = []
        for it in active {
            if it.reg >= SLOT or it.reg < 0 or it.reg not in free_until { continue }
            if f.vals[it.v].op == O_ARG and it.start() == 0 and pos == 0 { continue }
            if _density(it) >= _density(cur) { continue }
            cands.push(it)
        }
        cands.sort(|it| _density(it))
        var took = false
        for vi in cands {
            var clash = false
            for it in inactive {
                if it.reg == vi.reg and it.intersect(cur, pos) >= 0 { clash = true }
            }
            if clash { continue }
            cur.reg = vi.reg
            al.loc[cur.v] = vi.reg
            _spill(al, vi)
            active.remove_at(active.index(vi))
            active.push(cur)
            took = true
            break
        }
        if took { continue }
        _spill(al, cur)
    }
    var saved: list[int] = []
    for r in _GPR_CALLEE {
        if r in used_regs { saved.push(r) }
    }
    for r in _FPR_CALLEE {
        if r in used_regs { saved.push(r) }
    }
    al.saved = saved
}

fn _pool(it: _Interval) -> list[int] {
    if it.fpr {
        if it.cross {
            if it.wide { return [] }
            return _FPR_CALLEE
        }
        return _FPR_CALLER + _FPR_CALLEE
    }
    if it.cross { return _GPR_CALLEE }
    return _GPR_CALLER + _GPR_CALLEE
}

fn _spill(al: Alloc, it: _Interval) -> void {
    let width = if it.wide { 16 } else { 8 }
    al.slots = (al.slots + width - 1) // width * width
    it.reg = SLOT + al.slots
    al.loc[it.v] = it.reg
    al.slots += width
}
