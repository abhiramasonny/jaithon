#: Range analysis for the typed tier: integer intervals and float sign facts, used to drop
#: overflow, division, shift and bounds checks by proof, plus entry guards that let more go.
from .ir import Func, Val, Block, Loop, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, O_FEXT, O_FRND, is_float_ty
from .ir import O_ARG, O_PARAM, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR, O_IXOR
from .ir import O_ISHL, O_ISHR, O_INEG, O_IMIN, O_IMAX, O_IDIVF, O_IMODF, O_FADD, O_FSUB
from .ir import O_FMUL, O_FDIV, O_FABS, O_FSQRT, O_FMAX, O_FMIN, O_I2F, O_ICMP, O_FCMP, O_NOT
from .ir import O_SEL, O_LOAD, O_STORE, O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO
from .ir import O_INDEX, O_UCHK, O_ABSO, O_F2I, K_JMP, K_BR, K_RET
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, S_FALLBACK, E_B8, O_POPCNT, O_CLZ, O_CTZ
from .opt import fold

let _MAX: int = 9223372036854775807
let _MIN: int = -9223372036854775807 - 1
#: Int arguments are assumed to lie in [-ARG_BOUND, ARG_BOUND] when that removes a check;
#: an entry guard then sends anything else to the ordinary function.
pub const ARG_BOUND: int = 1 << 31
let _MASK_GUARD: int = 1 << 16

fn _sat_add(x: int, y: int) -> int {
    if y > 0 and x > _MAX - y { return _MAX }
    if y < 0 and x < _MIN - y { return _MIN }
    return x + y
}

fn _sat_mul(x: int, y: int) -> int {
    if x == 0 or y == 0 { return 0 }
    let lim = 3037000499
    if x > -lim and x < lim and y > -lim and y < lim { return x * y }
    let neg = (x < 0) != (y < 0)
    if x == _MIN or y == _MIN {
        if y == 1 { return x }
        if x == 1 { return y }
        return if neg { _MIN } else { _MAX }
    }
    let ax = if x == _MIN { _MAX } elif x < 0 { -x } else { x }
    let ay = if y == _MIN { _MAX } elif y < 0 { -y } else { y }
    if ax > _MAX // ay { return if neg { _MIN } else { _MAX } }
    return x * y
}

fn _neg(x: int) -> int {
    if x == _MIN { return _MAX }
    return -x
}

#: Interval facts for one function.
pub class Ranges {
    pub var f: Func
    pub var lo: list[int]
    pub var hi: list[int]
    pub var known: list[bool]
    pub var nonneg: list[bool]
    pub var pos: list[bool]
    pub var deps: list[int]
    pub var assume: bool
    pub var iv_start: dict[int, int]
    pub var iv_stop: dict[int, int]
    pub var len_args: set[int]

    pub fn init(self, f: Func, assume: bool) {
        self.f = f
        let n = f.vals.len()
        self.lo = [_MIN] * n
        self.hi = [_MAX] * n
        self.known = [false] * n
        self.nonneg = [false] * n
        self.pos = [false] * n
        self.deps = [0] * n
        self.assume = assume
        self.iv_start = {}
        self.iv_stop = {}
        self.len_args = set()
    }

    pub fn grow(self) -> void {
        while self.lo.len() < self.f.vals.len() {
            self.lo.push(_MIN)
            self.hi.push(_MAX)
            self.known.push(false)
            self.nonneg.push(false)
            self.pos.push(false)
            self.deps.push(0)
        }
    }

    #: The interval of `v`; constants are exact.
    pub fn get(self, v: int) -> tuple[int, int] {
        let x = self.f.vals[v]
        if x.op == O_CI { return (x.imm, x.imm) }
        if v >= self.lo.len() or not self.known[v] { return (_MIN, _MAX) }
        return (self.lo[v], self.hi[v])
    }

    #: True when the exact interval of `v` lies strictly inside int64 (no saturation).
    pub fn exact(self, v: int) -> bool {
        let (l, h) = self.get(v)
        return l > _MIN and h < _MAX
    }

    fn set(self, v: int, l: int, h: int, d: int) -> bool {
        if self.known[v] and self.lo[v] == l and self.hi[v] == h and self.deps[v] == d {
            return false
        }
        self.known[v] = true
        self.lo[v] = l
        self.hi[v] = h
        self.deps[v] = d
        return true
    }

    pub fn dep(self, v: int) -> int {
        if v >= self.deps.len() { return 0 }
        return self.deps[v]
    }

    #: Detect `for`-loop induction variables: a header parameter entered with `start`, stepped
    #: by `+1` on the back edge, which is taken only while the stepped value is below `stop`.
    pub fn find_ivs(self) -> void {
        let f = self.f
        for lp in f.loops {
            let h = f.blocks[lp.header]
            for (k, p) in h.params.enumerate() {
                var start = -1
                var step_ok = true
                var stop = -1
                for src in h.preds {
                    let sb = f.blocks[src]
                    for (s, t) in sb.succ.enumerate() {
                        if t != h.id { continue }
                        let a = sb.succ_args[s][k]
                        if src in lp.blocks {
                            let av = f.vals[a]
                            if av.op != O_IADD or
                                av.args[0] != p or
                                not f.is_ci(av.args[1]) or
                                f.vals[av.args[1]].imm != 1 {
                                step_ok = false
                                continue
                            }
                            if sb.kind != K_BR or s != 0 {
                                step_ok = false
                                continue
                            }
                            let c = f.vals[sb.cond]
                            if c.op != O_ICMP or c.imm != C_LT or c.args[0] != a {
                                step_ok = false
                                continue
                            }
                            let st = c.args[1]
                            if f.vals[st].block >= 0 and
                                f.vals[st].block in lp.blocks and
                                f.vals[st].op != O_CI {
                                step_ok = false
                                continue
                            }
                            if stop >= 0 and stop != st { step_ok = false }
                            stop = st
                        } else {
                            if start >= 0 and start != a { step_ok = false }
                            start = a
                        }
                    }
                }
                if step_ok and start >= 0 and stop >= 0 {
                    self.iv_start[p] = start
                    self.iv_stop[p] = stop
                }
            }
        }
    }

    #: Compute intervals to a fixpoint over the CFG in reverse postorder.
    pub fn run(self) -> void {
        let f = self.f
        self.grow()
        self.find_ivs()
        var arg_index: dict[int, int] = {}
        var k_arg = 0
        for i in f.blocks[0].insts {
            let v = f.vals[i]
            if v.op == O_ARG {
                arg_index[i] = k_arg
                k_arg += 1
            }
        }
        for i in f.blocks[0].insts {
            let v = f.vals[i]
            if v.op == O_ARG and v.ty == T_PTR {
                let pos_ptr = f.blocks[0].insts.index(i)
                let next = f.blocks[0].insts[pos_ptr + 1]
                self.len_args.add(next)
            }
        }
        var rounds = 0
        var changed = true
        while changed {
            if rounds >= 24 {
                self.known = [false] * self.known.len()
                self.nonneg = [false] * self.known.len()
                self.pos = [false] * self.known.len()
                return
            }
            changed = false
            rounds += 1
            for b in f.rpo {
                let blk = f.blocks[b]
                for p in blk.params {
                    if self._param(p, b, rounds > 3, arg_index) { changed = true }
                }
                for i in blk.insts {
                    if self._inst(i, arg_index) { changed = true }
                }
            }
        }
    }

    fn _param(self, p: int, b: int, widen: bool, arg_index: dict[int, int]) -> bool {
        let f = self.f
        let v = f.vals[p]
        if is_float_ty(v.ty) {
            var nn = true
            var ps = true
            var any = false
            for src in f.blocks[b].preds {
                let sb = f.blocks[src]
                for (s, t) in sb.succ.enumerate() {
                    if t != b { continue }
                    let a = sb.succ_args[s][f.blocks[b].params.index(p)]
                    if a == p { continue }
                    any = true
                    if not self._fnn(a) { nn = false }
                    if not self._fpos(a) { ps = false }
                }
            }
            let nn2 = any and nn
            let ps2 = any and ps
            if self.nonneg[p] == nn2 and self.pos[p] == ps2 { return false }
            if self.known[p] and (self.nonneg[p] and not nn2 or self.pos[p] and not ps2) {
                self.nonneg[p] = nn2
                self.pos[p] = ps2
                return true
            }
            if not self.known[p] {
                self.known[p] = true
                self.nonneg[p] = nn2
                self.pos[p] = ps2
                return true
            }
            return false
        }
        if v.ty != T_I64 { return false }
        if p in self.iv_start {
            let (sl, _sh) = self.get(self.iv_start[p])
            let (_tl, th) = self.get(self.iv_stop[p])
            let h = if th == _MAX { _MAX } else { th - 1 }
            let d = self.dep(self.iv_start[p]) | self.dep(self.iv_stop[p])
            return self.set(p, sl, if h < sl { sl } else { h }, d)
        }
        var l = _MAX
        var h = _MIN
        var d = 0
        var any = false
        let k = f.blocks[b].params.index(p)
        for src in f.blocks[b].preds {
            let sb = f.blocks[src]
            for (s, t) in sb.succ.enumerate() {
                if t != b { continue }
                let a = sb.succ_args[s][k]
                if a == p { continue }
                let av = f.vals[a]
                if av.op != O_CI and (a >= self.known.len() or not self.known[a]) {
                    if av.block >= 0 and av.op != O_ARG { continue }
                }
                let (al, ah) = self.get(a)
                any = true
                if al < l { l = al }
                if ah > h { h = ah }
                d = d | self.dep(a)
            }
        }
        if not any { return false }
        if widen and self.known[p] {
            if l < self.lo[p] { l = _MIN }
            if h > self.hi[p] { h = _MAX }
        }
        if self.known[p] {
            if self.lo[p] < l { l = self.lo[p] }
            if self.hi[p] > h { h = self.hi[p] }
        }
        return self.set(p, l, h, d)
    }

    fn _fnn(self, v: int) -> bool {
        let x = self.f.vals[v]
        if x.op == O_CF { return not x.fimm < 0.0 }
        if v >= self.nonneg.len() { return false }
        return self.nonneg[v]
    }

    fn _fpos(self, v: int) -> bool {
        let x = self.f.vals[v]
        if x.op == O_CF { return x.fimm > 0.0 }
        if v >= self.pos.len() { return false }
        return self.pos[v]
    }

    pub fn _inst(self, i: int, arg_index: dict[int, int]) -> bool {
        let f = self.f
        let v = f.vals[i]
        let op = v.op
        if is_float_ty(v.ty) {
            var nn = false
            var ps = false
            let a = v.args
            if op == O_FMUL {
                nn = a[0] == a[1] or self._fnn(a[0]) and self._fnn(a[1])
            } elif op == O_FADD {
                nn = self._fnn(a[0]) and self._fnn(a[1])
                ps = self._fpos(a[0]) and self._fnn(a[1]) or self._fpos(a[1]) and self._fnn(a[0])
            } elif op == O_FDIV {
                nn = self._fnn(a[0]) and self._fnn(a[1])
            } elif op == O_FSQRT {
                nn = true
                ps = self._fpos(a[0])
            } elif op == O_FABS {
                nn = true
            } elif op == O_FMAX {
                nn = self._fnn(a[0]) or self._fnn(a[1])
                ps = self._fpos(a[0]) and self._fpos(a[1])
            } elif op == O_FMIN {
                nn = self._fnn(a[0]) and self._fnn(a[1])
                ps = self._fpos(a[0]) and self._fpos(a[1])
            } elif op == O_FEXT {
                nn = self._fnn(a[0])
                ps = self._fpos(a[0])
            } elif op == O_FRND {
                nn = self._fnn(a[0])
            } elif op == O_I2F {
                let (l, h) = self.get(a[0])
                nn = l >= 0
                ps = l > 0
            }
            if self.known[i] and self.nonneg[i] == nn and self.pos[i] == ps { return false }
            self.known[i] = true
            self.nonneg[i] = nn
            self.pos[i] = ps
            return true
        }
        if v.ty != T_I64 { return false }
        if op == O_ARG {
            if i in self.len_args { return self.set(i, 0, 2147483647, 0) }
            if self.assume {
                let bit = 1 << (arg_index.get(i, 0) & 62)
                return self.set(i, -ARG_BOUND, ARG_BOUND, bit)
            }
            return self.set(i, _MIN, _MAX, 0)
        }
        if op == O_LOAD and v.imm == E_B8 { return self.set(i, 0, 255, 0) }
        if op == O_POPCNT or op == O_CLZ or op == O_CTZ { return self.set(i, 0, 64, 0) }
        let a = v.args
        if a.len() == 0 { return false }
        let (al, ah) = self.get(a[0])
        var d = self.dep(a[0])
        var bl = 0
        var bh = 0
        if a.len() > 1 {
            let r = self.get(a[1])
            bl = r[0]
            bh = r[1]
            d = d | self.dep(a[1])
        }
        var l = _MIN
        var h = _MAX
        if op == O_IADD or op == O_ADDO {
            l = _sat_add(al, bl)
            h = _sat_add(ah, bh)
        } elif op == O_ISUB or op == O_SUBO {
            l = _sat_add(al, _neg(bh))
            h = _sat_add(ah, _neg(bl))
            if bh == _MIN or bl == _MIN {
                l = _MIN
                h = _MAX
            }
        } elif op == O_IMUL or op == O_MULO {
            let p1 = _sat_mul(al, bl)
            let p2 = _sat_mul(al, bh)
            let p3 = _sat_mul(ah, bl)
            let p4 = _sat_mul(ah, bh)
            l = min(min(p1, p2), min(p3, p4))
            h = max(max(p1, p2), max(p3, p4))
        } elif op == O_INEG or op == O_NEGO {
            l = _neg(ah)
            h = _neg(al)
            if al == _MIN { h = _MAX }
        } elif op == O_ABSO {
            l = 0
            h = max(_neg(al), ah)
            if al < 0 and ah > 0 {
            } elif al >= 0 {
                l = al
            } else {
                l = _neg(ah)
            }
        } elif op == O_IAND {
            if bl >= 0 and bh >= 0 {
                l = 0
                h = if al >= 0 { min(ah, bh) } else { bh }
            } elif al >= 0 {
                l = 0
                h = ah
            }
        } elif op == O_IOR or op == O_IXOR {
            if al >= 0 and bl >= 0 {
                l = 0
                var m = 1
                while m <= ah or m <= bh {
                    if m > 1 << 61 {
                        m = _MAX
                        break
                    }
                    m = m * 2
                }
                h = if m == _MAX { _MAX } else { m - 1 }
            }
        } elif op == O_ISHL {
            if f.is_ci(a[1]) and bl >= 0 and bl < 62 {
                l = _sat_mul(al, 1 << bl)
                h = _sat_mul(ah, 1 << bl)
            }
        } elif op == O_ISHR {
            if f.is_ci(a[1]) and bl >= 0 and bl < 64 {
                l = al >> bl
                h = ah >> bl
            } elif al >= 0 {
                l = 0
                h = ah
            }
        } elif op == O_IDIVF or op == O_DIVO {
            if bl > 0 and bl == bh {
                l = if al == _MIN { _MIN } else { al // bl }
                h = if ah == _MAX { _MAX } else { ah // bl }
            } elif bl > 0 and al >= 0 {
                l = 0
                h = ah
            }
        } elif op == O_IMODF or op == O_MODO {
            if bl > 0 {
                l = 0
                h = bh - 1
                if al >= 0 and ah < bl { h = ah }
            } elif op == O_MODO and bl == 0 and bh > 0 {
                l = 0
                h = bh - 1
            }
        } elif op == O_IMIN {
            l = min(al, bl)
            h = min(ah, bh)
        } elif op == O_IMAX {
            l = max(al, bl)
            h = max(ah, bh)
        } elif op == O_INDEX {
            l = 0
            h = if bh == _MAX { _MAX } else { bh - 1 }
            if al >= 0 {
                l = al
                if ah < h { h = ah }
            }
        } elif op == O_SEL {
            let (cl, ch) = self.get(a[2])
            l = min(bl, cl)
            h = max(bh, ch)
            d = d | self.dep(a[2])
        } else {
            d = 0
        }
        let wraps = op == O_IADD or op == O_ISUB or op == O_IMUL or op == O_ISHL or op == O_INEG
        if wraps and (l == _MIN or h == _MAX) {
            l = _MIN
            h = _MAX
        }
        return self.set(i, l, h, d)
    }

    #: True when `c`, an int compare, is decided by the intervals; the second item is its value.
    pub fn decide(self, c: Val) -> tuple[bool, bool] {
        let (al, ah) = self.get(c.args[0])
        let (bl, bh) = self.get(c.args[1])
        let cond = c.imm
        if cond == C_LT {
            if ah < bl { return (true, true) }
            if al >= bh { return (true, false) }
        } elif cond == C_LE {
            if ah <= bl { return (true, true) }
            if al > bh { return (true, false) }
        } elif cond == C_GT {
            if al > bh { return (true, true) }
            if ah <= bl { return (true, false) }
        } elif cond == C_GE {
            if al >= bh { return (true, true) }
            if ah < bl { return (true, false) }
        } elif cond == C_EQ {
            if al == ah and bl == bh and al == bl { return (true, true) }
            if ah < bl or al > bh { return (true, false) }
        } elif cond == C_NE {
            if al == ah and bl == bh and al == bl { return (true, false) }
            if ah < bl or al > bh { return (true, true) }
        }
        return (false, false)
    }

    pub fn fnn(self, v: int) -> bool { return self._fnn(v) }

    pub fn fpos(self, v: int) -> bool { return self._fpos(v) }
}

#: Builds entry-computable bounds of index expressions, in a guard block at function entry.
class _Sym {
    pub var f: Func
    pub var r: Ranges
    pub var at: list[int]
    pub var memo: dict[str, int]
    pub var deps: int
    pub var nonneg: list[int]

    pub fn init(self, f: Func, r: Ranges) {
        self.f = f
        self.r = r
        self.at = []
        self.memo = {}
        self.deps = 0
        self.nonneg = []
    }

    #: A copy of `v` computed at entry, when it is a pure int function of arguments.
    pub fn exact(self, v: int) -> int {
        let key = f"{v}="
        if key in self.memo { return self.memo[key] }
        let out = self._exact(v)
        self.memo[key] = out
        return out
    }

    fn _exact(self, v: int) -> int {
        let f = self.f
        let x = f.vals[v]
        if x.op == O_CI { return v }
        if x.op == O_ARG {
            if x.ty != T_I64 { return -1 }
            self.deps = self.deps | self.r.dep(v)
            return v
        }
        let op = x.op
        var plain = -1
        if op == O_IADD or op == O_ADDO { plain = O_IADD }
        if op == O_ISUB or op == O_SUBO { plain = O_ISUB }
        if op == O_IMUL or op == O_MULO { plain = O_IMUL }
        if op == O_ISHL or op == O_ISHR or op == O_IAND or op == O_IOR or op == O_IXOR {
            plain = op
        }
        if op == O_IDIVF or op == O_IMODF { plain = op }
        if plain < 0 or x.args.len() != 2 { return -1 }
        let p = self.exact(x.args[0])
        let q = self.exact(x.args[1])
        if p < 0 or q < 0 { return -1 }
        return self.emit(plain, [p, q])
    }

    fn nonneg_factor(self, v: int) -> bool {
        let (l, _h) = self.r.get(v)
        if l >= 0 { return true }
        let e = self.exact(v)
        if e < 0 { return false }
        self.nonneg.push(e)
        return true
    }

    pub fn emit(self, op: int, args: list[int], imm: int = 0) -> int {
        let id = self.f.make(op, T_I64, args, imm, 0.0, 0)
        let folded = fold(self.f, id)
        if folded >= 0 and self.f.is_ci(folded) { return folded }
        self.at.push(id)
        return id
    }

    #: The bound of `v` (its maximum when `up`), as an entry value, or -1.
    pub fn bound(self, v: int, up: bool) -> int {
        let key = f"{v}{if up { "+" } else { "-" }}"
        if key in self.memo { return self.memo[key] }
        let out = self._bound(v, up)
        self.memo[key] = out
        return out
    }

    fn _bound(self, v: int, up: bool) -> int {
        let f = self.f
        let x = f.vals[v]
        let r = self.r
        if x.op == O_CI or x.op == O_ARG {
            self.deps = self.deps | r.dep(v)
            return v
        }
        if x.op != O_PARAM {
            let e = self.exact(v)
            if e >= 0 { return e }
        }
        if x.op == O_PARAM and v in r.iv_start {
            if up {
                let s = self.bound(r.iv_stop[v], true)
                if s < 0 { return -1 }
                return self.emit(O_IADD, [s, f.ci(-1)])
            }
            return self.bound(r.iv_start[v], false)
        }
        let a = x.args
        let op = x.op
        if op == O_IADD or op == O_ADDO {
            let p = self.bound(a[0], up)
            let q = self.bound(a[1], up)
            if p < 0 or q < 0 { return -1 }
            return self.emit(O_IADD, [p, q])
        }
        if op == O_ISUB or op == O_SUBO {
            let p = self.bound(a[0], up)
            let q = self.bound(a[1], not up)
            if p < 0 or q < 0 { return -1 }
            return self.emit(O_ISUB, [p, q])
        }
        if op == O_IMUL or op == O_MULO {
            if f.is_ci(a[1]) {
                let c = f.vals[a[1]].imm
                let p = self.bound(a[0], if c >= 0 { up } else { not up })
                if p < 0 { return -1 }
                return self.emit(O_IMUL, [p, a[1]])
            }
            if not self.nonneg_factor(a[0]) or not self.nonneg_factor(a[1]) { return -1 }
            let p = self.bound(a[0], up)
            let q = self.bound(a[1], up)
            if p < 0 or q < 0 { return -1 }
            return self.emit(O_IMUL, [p, q])
        }
        if op == O_ISHL and f.is_ci(a[1]) {
            let p = self.bound(a[0], up)
            if p < 0 { return -1 }
            return self.emit(O_ISHL, [p, a[1]])
        }
        if op == O_ISHR and f.is_ci(a[1]) {
            let p = self.bound(a[0], up)
            if p < 0 { return -1 }
            return self.emit(O_ISHR, [p, a[1]])
        }
        if (op == O_IDIVF or op == O_DIVO) and f.is_ci(a[1]) and f.vals[a[1]].imm > 0 {
            let p = self.bound(a[0], up)
            if p < 0 { return -1 }
            return self.emit(O_IDIVF, [p, a[1]])
        }
        if op == O_IAND and
            f.is_ci(a[1]) and
            f.vals[a[1]].imm >= 0 and
            f.vals[a[1]].imm < _MASK_GUARD {
            return if up { a[1] } else { f.ci(0) }
        }
        if (op == O_IMODF or op == O_MODO) and self.nonneg_factor(a[1]) {
            if not up { return f.ci(0) }
            let m = self.bound(a[1], true)
            if m < 0 { return -1 }
            return self.emit(O_IADD, [m, f.ci(-1)])
        }
        return -1
    }
}

#: Drop checks the intervals prove, then (unless `strict`) guard the remaining index
#: checks at entry where their bounds are computable there. Returns true if anything changed.
pub fn check_elim(f: Func, strict: bool) -> bool {
    f.analyze()
    let r = Ranges(f, not strict)
    r.run()
    var changed = false
    var needed = 0
    var uppers: list[tuple[int, int]] = []
    var lowers: list[int] = []
    let sym = _Sym(f, r)
    for b in f.rpo {
        let blk = f.blocks[b]
        for i in blk.insts.copy() {
            let v = f.vals[i]
            let op = v.op
            if op == O_ADDO or op == O_SUBO or op == O_MULO or op == O_NEGO {
                if r.exact(i) {
                    v.op = if op == O_ADDO {
                        O_IADD
                    } elif op == O_SUBO {
                        O_ISUB
                    } elif op == O_MULO {
                        O_IMUL
                    } else {
                        O_INEG
                    }
                    v.imm = 0
                    needed = needed | r.dep(i)
                    changed = true
                }
            } elif op == O_ABSO {
                let (l, _h) = r.get(v.args[0])
                if l > _MIN {
                    v.op = O_IMAX
                    let n = f.make(O_INEG, T_I64, [v.args[0]], 0, 0.0, b)
                    blk.insts.insert(blk.insts.index(i), n)
                    v.args = [v.args[0], n]
                    needed = needed | r.dep(v.args[0])
                    changed = true
                }
            } elif op == O_DIVO or op == O_MODO {
                let (yl, yh) = r.get(v.args[1])
                let (xl, _xh) = r.get(v.args[0])
                let nonzero = yl > 0 or yh < 0
                let safe = xl > _MIN or yl > -1 or yh < -1
                if nonzero and safe {
                    v.op = if op == O_DIVO { O_IDIVF } else { O_IMODF }
                    needed = needed | r.dep(v.args[1]) | r.dep(v.args[0])
                    changed = true
                }
            } elif op == O_ICMP {
                let (ok, value) = r.decide(v)
                if ok {
                    needed = needed | r.dep(v.args[0]) | r.dep(v.args[1])
                    v.op = O_CI
                    v.imm = if value { 1 } else { 0 }
                    v.args = []
                    changed = true
                }
            } elif op == O_FCMP and v.imm == 6 {
                if _never_nan(f, v.args[0], 0) and _never_nan(f, v.args[1], 0) {
                    v.op = O_CI
                    v.imm = 0
                    v.args = []
                    changed = true
                }
            } elif op == O_FCMP {
                let z = f.vals[v.args[1]]
                if z.op == O_CF and z.imm == 0 {
                    if v.imm == C_LT and r.fnn(v.args[0]) {
                        needed = needed | _fdeps(f, r, v.args[0], 0)
                        v.op = O_CI
                        v.imm = 0
                        v.args = []
                        changed = true
                    } elif v.imm == C_EQ and r.fpos(v.args[0]) {
                        needed = needed | _fdeps(f, r, v.args[0], 0)
                        v.op = O_CI
                        v.imm = 0
                        v.args = []
                        changed = true
                    }
                }
            } elif op == O_INDEX {
                let (il, ih) = r.get(v.args[0])
                let (nl, _nh) = r.get(v.args[1])
                if il >= 0 and ih < nl {
                    v.op = O_IADD
                    v.args = [v.args[0], f.ci(0)]
                    needed = needed | r.dep(v.args[0])
                    changed = true
                    continue
                }
                if strict {
                    if il >= 0 and v.imm == 0 {
                        v.imm = 1
                        changed = true
                    }
                    continue
                }
                if il >= 0 and ih < _MASK_GUARD and f.vals[v.args[1]].op == O_ARG {
                    needed = needed | r.dep(v.args[0])
                    uppers.push((f.ci(ih), v.args[1]))
                    v.op = O_IADD
                    v.args = [v.args[0], f.ci(0)]
                    changed = true
                    continue
                }
                if not _every_pass(f, b) and not (f.is_ci(v.args[0]) and f.vals[v.args[0]].imm >= 0) {
                    if il >= 0 and v.imm == 0 {
                        v.imm = 1
                        changed = true
                    }
                    continue
                }
                let save = sym.at.len()
                let save_nn = sym.nonneg.len()
                sym.deps = 0
                let up = sym.bound(v.args[0], true)
                let dn = sym.bound(v.args[0], false)
                let lenv = v.args[1]
                if up < 0 or dn < 0 or f.vals[lenv].op != O_ARG {
                    while sym.at.len() > save { sym.at.pop() }
                    while sym.nonneg.len() > save_nn { sym.nonneg.pop() }
                    sym.memo = {}
                    if il >= 0 and v.imm == 0 {
                        v.imm = 1
                        changed = true
                    }
                    continue
                }
                r.grow()
                var exact = true
                for g in sym.at[save:] {
                    r._inst(g, {})
                    if not r.exact(g) { exact = false }
                }
                if not exact {
                    while sym.at.len() > save { sym.at.pop() }
                    while sym.nonneg.len() > save_nn { sym.nonneg.pop() }
                    sym.memo = {}
                    if il >= 0 and v.imm == 0 {
                        v.imm = 1
                        changed = true
                    }
                    continue
                }
                needed = needed | sym.deps
                if ih < 0 {
                    let low = sym.emit(O_IADD, [dn, lenv])
                    lowers.push(low)
                    v.op = O_IADD
                    v.args = [v.args[0], lenv]
                    changed = true
                    continue
                }
                uppers.push((up, lenv))
                lowers.push(dn)
                v.op = O_IADD
                v.args = [v.args[0], f.ci(0)]
                changed = true
            }
        }
    }
    if strict or needed == 0 and uppers.len() == 0 and lowers.len() == 0 {
        if changed { _place_guards(f, sym.at, []) }
        return changed
    }
    var checks: list[int] = []
    var guarded: set[str] = set()
    fn guard(c: int) -> void {
        let cv = f.vals[c]
        let key = f"{cv.args[0]}:{cv.args[1]}:{cv.imm}"
        if key in guarded { return }
        guarded.add(key)
        checks.push(c)
        checks.push(f.make(O_UCHK, T_VOID, [c], S_FALLBACK, 0.0, 0))
    }
    var k_arg = 0
    for i in f.blocks[0].insts {
        let v = f.vals[i]
        if v.op != O_ARG { continue }
        let bit = 1 << (k_arg & 62)
        k_arg += 1
        if v.ty != T_I64 or i in r.len_args or needed & bit == 0 { continue }
        guard(f.make(O_ICMP, T_BOOL, [i, f.ci(-ARG_BOUND)], C_LT, 0.0, 0))
        guard(f.make(O_ICMP, T_BOOL, [i, f.ci(ARG_BOUND)], C_GT, 0.0, 0))
    }
    for e in sym.nonneg { guard(f.make(O_ICMP, T_BOOL, [e, f.ci(0)], C_LT, 0.0, 0)) }
    var const_max: dict[int, int] = {}
    var seen: set[str] = set()
    for (up, lenv) in uppers {
        if f.is_ci(up) {
            let c = f.vals[up].imm
            if c > const_max.get(lenv, -1) { const_max[lenv] = c }
            continue
        }
        let key = f"{up}:{lenv}"
        if key in seen { continue }
        seen.add(key)
        guard(f.make(O_ICMP, T_BOOL, [up, lenv], C_GE, 0.0, 0))
    }
    for (lenv, c) in const_max.items() {
        guard(f.make(O_ICMP, T_BOOL, [lenv, f.ci(c)], C_LE, 0.0, 0))
    }
    var seen_low: set[int] = set()
    for dn in lowers {
        if f.is_ci(dn) and f.vals[dn].imm >= 0 { continue }
        if dn in seen_low { continue }
        seen_low.add(dn)
        guard(f.make(O_ICMP, T_BOOL, [dn, f.ci(0)], C_LT, 0.0, 0))
    }
    _place_guards(f, sym.at, checks)
    return true
}

fn _every_pass(f: Func, b: int) -> bool {
    let li = if b < f.loop_of.len() { f.loop_of[b] } else { -1 }
    if li >= 0 {
        for l in f.loops[li].latches {
            if not f.dominates(b, l) { return false }
        }
        return true
    }
    for blk in f.blocks {
        if not blk.dead and blk.kind == K_RET and not f.dominates(b, blk.id) { return false }
    }
    return true
}

fn _fdeps(f: Func, r: Ranges, v: int, depth: int) -> int {
    let x = f.vals[v]
    if x.op == O_I2F { return r.dep(x.args[0]) }
    if depth > 12 or x.op == O_PARAM { return 0 }
    var d = 0
    for a in x.args {
        if is_float_ty(f.vals[a].ty) { d = d | _fdeps(f, r, a, depth + 1) }
    }
    return d
}

fn _never_nan(f: Func, v: int, depth: int) -> bool {
    let x = f.vals[v]
    if x.op == O_CF { return x.fimm == x.fimm }
    if x.op == O_I2F { return true }
    if depth > 4 { return false }
    if x.op == O_FABS or x.op == 34 { return _never_nan(f, x.args[0], depth + 1) }
    return false
}

fn _place_guards(f: Func, computed: list[int], checks: list[int]) -> void {
    let entry = f.blocks[0]
    var at = 0
    for (k, i) in entry.insts.enumerate() {
        if f.vals[i].op == O_ARG { at = k + 1 }
    }
    var rebuilt: list[int] = entry.insts[:at]
    for g in computed {
        f.vals[g].block = 0
        rebuilt.push(g)
    }
    for g in checks {
        f.vals[g].block = 0
        rebuilt.push(g)
    }
    for i in entry.insts[at:] { rebuilt.push(i) }
    entry.insts = rebuilt
}
