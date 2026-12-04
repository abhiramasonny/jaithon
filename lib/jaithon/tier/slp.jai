#: Straight-line SLP for the typed tier: pairs neighbouring list elements kept in loop
#: registers into two-lane NEON values and packs the computations that feed them, lane for
#: lane, so the results are bit-exact. Scalars still needed elsewhere are read back by lane.
from .ir import Func, Val, Block, Loop, T_VOID, T_F64, T_V2, E_F64
from .ir import O_PARAM, O_CF, O_LOAD, O_STORE, O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FNEG
from .ir import O_VLOAD, O_VADD, O_VSUB, O_VMUL, O_VDIV, O_VNEG, O_VSPLAT, O_VPACK, O_VLANE
from .ir import K_BR, is_effect, may_alias
from .opt import preheader

let _VOP: dict[int, int] = {O_FADD: O_VADD, O_FSUB: O_VSUB, O_FMUL: O_VMUL, O_FDIV: O_VDIV}

class _Packer {
    pub var f: Func
    pub var pre: int
    pub var h: int
    pub var pos: dict[int, int]
    pub var memo: dict[str, int]
    pub var after: dict[int, list[int]]
    pub var head: list[int]
    pub var pre_head: list[int]
    pub var vparam: dict[int, tuple[int, int]]
    pub var dry: bool
    pub var ops: int
    pub var packs: int
    pub var lane_of: dict[int, tuple[int, int]]
    pub var counter: int

    pub fn init(self, f: Func, pre: int, h: int, dry: bool) {
        self.f = f
        self.pre = pre
        self.h = h
        self.pos = {}
        self.memo = {}
        self.after = {}
        self.head = []
        self.pre_head = []
        self.vparam = {}
        self.dry = dry
        self.ops = 0
        self.packs = 0
        self.lane_of = {}
        self.counter = 0
        for b in [pre, h] {
            for (k, i) in f.blocks[b].insts.enumerate() { self.pos[i] = k }
        }
    }

    fn rank(self, x: int) -> int {
        let v = self.f.vals[x]
        if v.block == self.h and x in self.pos { return 2000000 + self.pos[x] }
        if v.block == self.h { return 1000000 }
        if v.block == self.pre and x in self.pos { return 1000 + self.pos[x] }
        return 0
    }

    fn place(self, x: int, y: int, op: int, args: list[int], imm: int = 0) -> int {
        if self.dry {
            self.counter += 1
            return -1000000 - self.counter
        }
        let rx = self.rank(x)
        let ry = self.rank(y)
        let anchor = if rx >= ry { x } else { y }
        let ra = if rx >= ry { rx } else { ry }
        let blk = if ra >= 1000000 { self.h } else { self.pre }
        let id = self.f.make(op, T_V2, args, imm, 0.0, blk)
        if ra >= 2000000 or ra >= 1000 and ra < 1000000 {
            if anchor not in self.after { self.after[anchor] = [] }
            self.after[anchor].push(id)
        } elif ra == 1000000 {
            self.head.push(id)
        } else {
            self.pre_head.push(id)
        }
        return id
    }

    fn split(self, i: int) -> tuple[int, int] {
        let v = self.f.vals[i]
        if v.op == 3 { return (-1, v.imm) }
        if v.op == 10 and self.f.is_ci(v.args[1]) { return (v.args[0], self.f.vals[v.args[1]].imm) }
        return (i, 0)
    }

    fn adjacent(self, x: Val, y: Val) -> bool {
        if x.args[0] != y.args[0] or x.imm != E_F64 or y.imm != E_F64 { return false }
        let (ba, ca) = self.split(x.args[1])
        let (bb, cb) = self.split(y.args[1])
        return ba == bb and cb == ca + 1
    }

    fn quiet_between(self, x: int, y: int) -> bool {
        let f = self.f
        let vx = f.vals[x]
        if vx.block != f.vals[y].block { return false }
        let blk = f.blocks[vx.block]
        let px = self.pos.get(x, -1)
        let py = self.pos.get(y, -1)
        if px < 0 or py < 0 { return false }
        let lo = if px < py { px } else { py }
        let hi = if px < py { py } else { px }
        for k in lo + 1..hi {
            let w = f.vals[blk.insts[k]]
            if w.op == O_STORE and may_alias(f, w.args[0], vx.args[0]) { return false }
            if w.op == 62 { return false }
        }
        return true
    }

    #: A two-lane value with `x` in lane 0 and `y` in lane 1.
    pub fn pack(self, x: int, y: int) -> int {
        let key = f"{x},{y}"
        if key in self.memo { return self.memo[key] }
        let out = self._pack(x, y)
        self.memo[key] = out
        if not self.dry and out >= 0 {
            if x not in self.lane_of { self.lane_of[x] = (out, 0) }
            if y not in self.lane_of { self.lane_of[y] = (out, 1) }
        }
        return out
    }

    fn _pack(self, x: int, y: int) -> int {
        let f = self.f
        let vx = f.vals[x]
        let vy = f.vals[y]
        if x == y {
            self.ops += 1
            return self.place(x, y, O_VSPLAT, [x])
        }
        if x in self.vparam and y in self.vparam {
            let (px, lx) = self.vparam[x]
            let (py, ly) = self.vparam[y]
            if px == py and lx == 0 and ly == 1 { return px }
        }
        let same_block = vx.block == vy.block and vx.block >= 0
        if same_block and
            vx.op == O_LOAD and
            vy.op == O_LOAD and
            self.adjacent(vx, vy) and
            self.quiet_between(x, y) {
            self.ops += 1
            return self.place(x, y, O_VLOAD, [vx.args[0], vx.args[1]])
        }
        if same_block and vx.op == vy.op and vx.op in _VOP {
            let op = _VOP[vx.op]
            if vx.op == O_FMUL or vx.op == O_FADD {
                if vx.args[0] == vy.args[1] and vx.args[1] != vy.args[0] {
                    let l = self.pack(vx.args[0], vy.args[1])
                    let r = self.pack(vx.args[1], vy.args[0])
                    self.ops += 1
                    return self.place(x, y, op, [l, r])
                }
                if vx.args[1] == vy.args[0] and vx.args[0] != vy.args[1] {
                    let l = self.pack(vx.args[0], vy.args[1])
                    let r = self.pack(vx.args[1], vy.args[0])
                    self.ops += 1
                    return self.place(x, y, op, [l, r])
                }
            }
            let l = self.pack(vx.args[0], vy.args[0])
            let r = self.pack(vx.args[1], vy.args[1])
            self.ops += 1
            return self.place(x, y, op, [l, r])
        }
        if same_block and vx.op == O_FNEG and vy.op == O_FNEG {
            let a = self.pack(vx.args[0], vy.args[0])
            self.ops += 1
            return self.place(x, y, O_VNEG, [a])
        }
        self.packs += 1
        return self.place(x, y, O_VPACK, [x, y])
    }
}

#: Pair promoted neighbouring float elements of single-block loops. Returns true if any loop
#: was vectorized.
pub fn slp(f: Func) -> bool {
    f.analyze()
    var any = false
    for lp in f.loops {
        if lp.blocks.len() != 1 { continue }
        if _slp_loop(f, lp) { any = true }
    }
    return any
}

fn _pairs(f: Func, h: Block) -> list[tuple[int, int]] {
    var by_ptr: dict[int, list[tuple[int, int]]] = {}
    for p in h.params {
        if p not in f.elem_params or f.vals[p].ty != T_F64 { continue }
        let (ptr, c) = f.elem_params[p]
        if ptr not in by_ptr { by_ptr[ptr] = [] }
        by_ptr[ptr].push((c, p))
    }
    var out: list[tuple[int, int]] = []
    for (_ptr, items) in by_ptr.items() {
        var sorted = items.copy()
        sorted.sort(|it| it[0])
        var k = 0
        while k + 1 < sorted.len() {
            let (c0, p0) = sorted[k]
            let (c1, p1) = sorted[k + 1]
            if c1 == c0 + 1 {
                out.push((p0, p1))
                k += 2
            } else {
                k += 1
            }
        }
    }
    return out
}

fn _slp_loop(f: Func, lp: Loop) -> bool {
    let h = f.blocks[lp.header]
    if h.kind != K_BR or h.succ[0] != h.id { return false }
    let pre = preheader(f, lp)
    if pre < 0 { return false }
    let pairs = _pairs(f, h)
    if pairs.len() < 2 { return false }
    let pb = f.blocks[pre]
    var index: dict[int, int] = {}
    for (k, p) in h.params.enumerate() { index[p] = k }
    let dry = _Packer(f, pre, h.id, true)
    for (k, (a, b)) in pairs.enumerate() {
        dry.vparam[a] = (-1 - k, 0)
        dry.vparam[b] = (-1 - k, 1)
    }
    for (a, b) in pairs {
        dry.pack(h.succ_args[0][index[a]], h.succ_args[0][index[b]])
        dry.pack(pb.succ_args[0][index[a]], pb.succ_args[0][index[b]])
    }
    if (__prim__.os_env("JAITHON_TIER_SLPDEBUG") ?? "") != "" {
        print(f"slp {f.name}: {pairs.len()} pairs, {dry.ops} ops, {dry.packs} packs")
    }
    if dry.packs * 12 > dry.ops { return false }
    let pk = _Packer(f, pre, h.id, false)
    var vps: list[int] = []
    for (a, b) in pairs {
        let vp = f.add_param(h.id, T_V2)
        vps.push(vp)
        pk.vparam[a] = (vp, 0)
        pk.vparam[b] = (vp, 1)
    }
    var lanes: list[int] = []
    for (k, (a, b)) in pairs.enumerate() {
        let vp = vps[k]
        let la = f.make(O_VLANE, T_F64, [vp], 0, 0.0, h.id)
        let lb = f.make(O_VLANE, T_F64, [vp], 1, 0.0, h.id)
        lanes.push(la)
        lanes.push(lb)
    }
    var init: list[int] = []
    var back: list[int] = []
    for (a, b) in pairs {
        init.push(pk.pack(pb.succ_args[0][index[a]], pb.succ_args[0][index[b]]))
        back.push(pk.pack(h.succ_args[0][index[a]], h.succ_args[0][index[b]]))
    }
    var fwd: list[int] = [-1] * f.vals.len()
    for (k, (a, b)) in pairs.enumerate() {
        fwd[a] = lanes[2 * k]
        fwd[b] = lanes[2 * k + 1]
    }
    var vec_users: set[int] = set()
    for (x, (v, l)) in pk.lane_of.items() { vec_users.add(v) }
    var replace: dict[int, int] = {}
    var extra_after: dict[int, list[int]] = {}
    for (x, (v, l)) in pk.lane_of.items() {
        let xv = f.vals[x]
        if xv.block != h.id or xv.op == O_PARAM { continue }
        let rd = f.make(O_VLANE, T_F64, [v], l, 0.0, h.id)
        if v not in extra_after { extra_after[v] = [] }
        extra_after[v].push(rd)
        replace[x] = rd
    }
    var out: list[int] = []
    for l in lanes { out.push(l) }
    for i in pk.head { out.push(i) }
    var seen_vec: set[int] = set()
    for i in h.insts {
        out.push(i)
        for vid in pk.after.get(i, []) {
            out.push(vid)
            seen_vec.add(vid)
            for rd in extra_after.get(vid, []) { out.push(rd) }
        }
    }
    var pre_out: list[int] = []
    for i in pk.pre_head { pre_out.push(i) }
    for i in pb.insts {
        pre_out.push(i)
        for vid in pk.after.get(i, []) { pre_out.push(vid) }
    }
    pb.insts = pre_out
    var outside_lanes: list[tuple[int, int]] = []
    var position: dict[int, int] = {}
    for (k, i) in out.enumerate() { position[i] = k }
    for (x, rd) in replace.items() {
        let at = position[rd]
        for (k, i) in out.enumerate() {
            if k <= at { continue }
            let v = f.vals[i]
            if v.op == O_VLANE and v.args[0] == rd { continue }
            for (j, arg) in v.args.enumerate() {
                if arg == x and not v.op == O_VPACK { v.args[j] = rd }
            }
            for (j, arg) in v.flush.enumerate() {
                if j % 4 != 3 and arg == x { v.flush[j] = rd }
            }
        }
        let (vec, lane) = pk.lane_of[x]
        for blk in f.blocks {
            if blk.dead or blk.id == h.id { continue }
            var local = -1
            for i in blk.insts {
                let v = f.vals[i]
                for (j, arg) in v.args.enumerate() {
                    if arg == x {
                        if local < 0 {
                            local = f.make(O_VLANE, T_F64, [vec], lane, 0.0, blk.id)
                            outside_lanes.push((blk.id, local))
                        }
                        v.args[j] = local
                    }
                }
            }
        }
        for (j, arg) in h.succ_args[1].enumerate() {
            if arg == x { h.succ_args[1][j] = rd }
        }
    }
    h.insts = out
    for (bid, ln) in outside_lanes { f.blocks[bid].insts.insert(0, ln) }
    for (k, (a, b)) in pairs.enumerate() {
        pb.succ_args[0].push(init[k])
        h.succ_args[0].push(back[k])
    }
    while fwd.len() < f.vals.len() { fwd.push(-1) }
    f.apply_fwd(fwd)
    return true
}
