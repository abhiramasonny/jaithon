#: Straight-line SLP for the typed tier: pairs adjacent f64 lanes (stores to neighbouring
#: elements, promoted loop-carried elements) into two-lane NEON operations, lane for lane.
from .ir import Func, Val, Block, T_VOID, T_V2
from .ir import O_PARAM, O_CONST_F, O_IADD, O_CONST_I, O_FADD, O_FSUB, O_FMUL, O_LOAD, O_STORE
from .ir import O_VLOAD, O_VSTORE, O_VFADD, O_VFSUB, O_VFMUL, O_VFMUL_S, O_VZERO, O_VPACK

#: Pairs scalar values into vectors and remembers where each vector op goes.
class _Slp {
    pub var f: Func
    pub var packs: dict[str, int]
    pub var after: dict[int, list[int]]
    pub var pos: dict[int, int]
    pub var elem: dict[int, tuple[int, int]]
    pub var pending: list[tuple[int, int, int, int, int]]

    pub fn init(self, f: Func, elem: dict[int, tuple[int, int]]) {
        self.f = f
        self.packs = {}
        self.after = {}
        self.pos = {}
        self.elem = elem
        self.pending = []
        for blk in f.blocks {
            for (k, p) in blk.params.enumerate() { self.pos[p] = -1 }
            for (k, i) in blk.insts.enumerate() { self.pos[i] = k }
        }
    }

    pub fn place(self, anchor: int, id: int) -> int {
        if anchor not in self.after { self.after[anchor] = [] }
        self.after[anchor].push(id)
        return id
    }

    pub fn later(self, x: int, y: int) -> int {
        let bx = self.f.vals[x].block
        let by = self.f.vals[y].block
        if bx != by { return if by > bx { y } else { x } }
        let px = self.pos.get(x, -1)
        let py = self.pos.get(y, -1)
        return if py > px { y } else { x }
    }

    pub fn adjacent(self, x: Val, y: Val) -> bool {
        if x.args[0] != y.args[0] { return false }
        let (bx, ox) = self.split(x.args[1])
        let (by, oy) = self.split(y.args[1])
        return bx == by and oy == ox + 1
    }

    pub fn split(self, idx: int) -> tuple[int, int] {
        let v = self.f.vals[idx]
        if v.op == O_CONST_I { return (-1, v.imm) }
        if v.op == O_IADD and self.f.vals[v.args[1]].op == O_CONST_I {
            return (v.args[0], self.f.vals[v.args[1]].imm)
        }
        return (idx, 0)
    }

    pub fn vec(self, op: int, args: list[int], anchor: int) -> int {
        return self.place(anchor, self.f.make(op, T_V2, args, 0, 0.0, self.f.vals[anchor].block))
    }

    #: The vector holding `x` in lane 0 and `y` in lane 1.
    pub fn pack(self, x: int, y: int) -> int {
        let key = f"{x},{y}"
        if key in self.packs { return self.packs[key] }
        let f = self.f
        let vx = f.vals[x]
        let vy = f.vals[y]
        var out = -1
        let same_block = vx.block == vy.block
        if vx.op == O_CONST_F and
            vy.op == O_CONST_F and
            vx.fimm == 0.0 and
            vy.fimm == 0.0 and
            x == y {
            out = self.vec(O_VZERO, [], self.later(x, y))
        } elif vx.op == O_PARAM and
            vy.op == O_PARAM and
            x in self.elem and
            y in self.elem and
            vx.block == vy.block {
            out = self.param_pair(x, y)
        } elif same_block and
            vx.op == O_LOAD and
            vy.op == O_LOAD and
            self.adjacent(vx, vy) and
            not _between_access(f, f.blocks[vx.block], x, y) {
            out = self.vec(O_VLOAD, [vx.args[0], vx.args[1]], self.later(x, y))
        } elif same_block and vx.op == vy.op and (vx.op == O_FADD or vx.op == O_FSUB) {
            let l = self.pack(vx.args[0], vy.args[0])
            let r = self.pack(vx.args[1], vy.args[1])
            out = self.vec(if vx.op == O_FADD {
                O_VFADD
            } else {
                O_VFSUB
            }, [l, r], self.later(x, y))
        } elif same_block and vx.op == O_FMUL and vy.op == O_FMUL {
            if vx.args[0] == vy.args[0] {
                out = self.vec(
                    O_VFMUL_S,
                    [self.pack(vx.args[1], vy.args[1]), vx.args[0]],
                    self.later(x, y)
                )
            } elif vx.args[1] == vy.args[1] {
                out = self.vec(
                    O_VFMUL_S,
                    [self.pack(vx.args[0], vy.args[0]), vx.args[1]],
                    self.later(x, y)
                )
            } else {
                let l = self.pack(vx.args[0], vy.args[0])
                let r = self.pack(vx.args[1], vy.args[1])
                out = self.vec(O_VFMUL, [l, r], self.later(x, y))
            }
        } else {
            out = self.vec(O_VPACK, [x, y], self.later(x, y))
        }
        self.packs[key] = out
        return out
    }

    pub fn param_pair(self, x: int, y: int) -> int {
        let f = self.f
        let header = f.blocks[f.vals[x].block]
        let kx = header.params.index(x)
        let ky = header.params.index(y)
        let p = f.make(O_PARAM, T_V2, [], header.id, 0.0, header.id)
        header.params.push(p)
        self.pos[p] = -1
        for src in f.blocks {
            for (s, target) in src.succ.enumerate() {
                if target == header.id {
                    src.succ_args[s].push(-1)
                    self.pending.push((src.id, s, kx, ky, src.succ_args[s].len() - 1))
                }
            }
        }
        return p
    }

    #: Fill in the arguments of vector block parameters created while packing.
    pub fn settle(self) -> void {
        while self.pending.len() > 0 {
            let (src_id, s, kx, ky, slot) = self.pending.pop()
            let args = self.f.blocks[src_id].succ_args[s]
            args[slot] = self.pack(args[kx], args[ky])
        }
    }
}

#: Vectorise `f` in place. `elem` maps a loop-carried parameter to the list element
#: `(pointer, index)` it promotes, which is how neighbouring lanes are recognised.
pub fn slp(f: Func, elem: dict[int, tuple[int, int]]) -> void {
    let s = _Slp(f, elem)
    var paired: set[int] = set()
    for blk in f.blocks {
        var stores: list[int] = []
        for i in blk.insts {
            if f.vals[i].op == O_STORE { stores.push(i) }
        }
        for x in stores {
            if x in paired { continue }
            for y in stores {
                if y == x or y in paired { continue }
                let vx = f.vals[x]
                let vy = f.vals[y]
                if not s.adjacent(vx, vy) { continue }
                let (_bx, ox) = s.split(vx.args[1])
                if ox % 2 != 0 or _between_access(f, blk, x, y) { continue }
                let v = s.pack(vx.args[2], vy.args[2])
                let anchor = s.later(x, y)
                s.place(
                    anchor,
                    f.make(O_VSTORE, T_VOID, [vx.args[0], vx.args[1], v], 0, 0.0, blk.id)
                )
                paired.add(x)
                paired.add(y)
                break
            }
        }
    }
    for blk in f.blocks {
        for (s_k, target) in blk.succ.enumerate() {
            let header = f.blocks[target]
            let n = blk.succ_args[s_k].len()
            for k in 0..n {
                let p = header.params[k]
                if p not in elem { continue }
                let (ptr, c) = elem[p]
                if c % 2 != 0 { continue }
                for j in 0..n {
                    let q = header.params[j]
                    if q in elem and elem[q] == (ptr, c + 1) { s.pack(p, q) }
                }
            }
        }
    }
    s.settle()
    for blk in f.blocks {
        var out: list[int] = []
        for p in blk.params {
            if p in s.after {
                for v in s.after[p] { out.push(v) }
            }
        }
        for i in blk.insts {
            if i not in paired { out.push(i) }
            if i in s.after {
                for v in s.after[i] { out.push(v) }
            }
        }
        blk.insts = out
    }
}

fn _between_access(f: Func, blk: Block, x: int, y: int) -> bool {
    let ptr = f.vals[x].args[0]
    if x not in blk.insts or y not in blk.insts { return true }
    let ix = blk.insts.index(x)
    let iy = blk.insts.index(y)
    let lo = min(ix, iy)
    let hi = max(ix, iy)
    for k in lo + 1..hi {
        let v = f.vals[blk.insts[k]]
        if v.args.len() == 0 or v.args[0] != ptr { continue }
        if v.op == O_LOAD and f.vals[x].op == O_STORE { return true }
        if v.op == O_STORE {
            let idx = f.vals[v.args[1]]
            if idx.op != O_CONST_I { return true }
            for z in [x, y] {
                let zi = f.vals[f.vals[z].args[1]]
                if zi.op != O_CONST_I or zi.imm == idx.imm { return true }
            }
        }
    }
    return false
}
