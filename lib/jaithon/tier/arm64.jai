#: arm64 backend for the typed tier: lowering (edge splitting, addressing, fused compares,
#: constant hoisting), then emission over the allocation with frames, calls and trap stubs.
from .ir import Func, Val, Block, T_VOID, T_I64, T_F64, T_BOOL, T_PTR, T_V2, T_F32, T_V4
from .ir import O_FEXT, is_float_ty
from .f32 import f32_bits
from .ir import O_NOP, O_ARG, O_PARAM, O_CI, O_CF, O_IADD, O_ISUB, O_IMUL, O_IAND, O_IOR
from .ir import O_IXOR, O_ISHL, O_ISHR, O_INEG, O_IMIN, O_IMAX, O_IDIVF, O_IMODF
from .ir import O_FADD, O_FSUB, O_FMUL, O_FDIV, O_FNEG, O_FABS, O_FSQRT, O_FMIN, O_FMAX
from .ir import O_FFLOOR, O_FCEIL, O_FTRUNC, O_I2F, O_ICMP, O_FCMP, O_NOT, O_SEL
from .ir import O_LOAD, O_STORE, O_CALL, O_ADDO, O_SUBO, O_MULO, O_NEGO, O_DIVO, O_MODO
from .ir import O_INDEX, O_F2I, O_ABSO, O_UCHK, O_ADDR, O_LDX, O_STX, O_VLDX, O_VSTX, O_COPY
from .ir import O_OLOAD, O_OSTORE
from .ir import O_VLOAD, O_VSTORE, O_VADD, O_VSUB, O_VMUL, O_VDIV, O_VSPLAT, O_VPACK, O_VLANE
from .ir import O_VMULL, O_VNEG, O_VSQRT, O_FRND, O_EXT, O_F2IS, O_ISHRU, O_GEMM, O_FMA
from .ir import E_F32, E_I32, E_U32, E_B8, elem_width
from .ir import C_EQ, C_NE, C_GE, C_LT, C_GT, C_LE, K_JMP, K_BR, K_RET
from .ir import S_INDEX, S_OVERFLOW, S_IDIV0, S_F2I, OV_ADD, OV_SUB, OV_MUL, OV_FLOORDIV
from .ir import OV_NEG
from .ra import Alloc, allocate, layout, is_fpr, needs_loc, FPR, SLOT
from .a64 import add_rr, sub_rr, adds_rr, subs_rr, add_ri, sub_ri, adds_ri, subs_ri, cmp_rr
from .a64 import cmp_asr, cmp_ri, cmn_ri, mul_rr, smulh, sdiv, msub, lsl_ri, asr_ri, lslv
from .a64 import asrv, and_rr, orr_rr, eor_rr, logical_imm, and_ri, eor_ri, mov_rr, mov_sp
from .a64 import neg_r, negs_r, movz, mov_imm, csel, cset, ccmp_ri, scvtf, fcvtzs, fadd, fsub
from .a64 import fmul, fdiv, fneg, fabs_d, fsqrt, frintm, frintp, frintz, fmov_dd, fmov_dx
from .a64 import fmov_xd, fmov_imm, movi_d0, fcmp, fcmp_zero, fcsel, ldr_d, str_d, ldr_q
from .a64 import str_q, ldr_x, str_x, ldrb, strb, ldr_x_rr, str_x_rr, ldr_d_rr, str_d_rr
from .a64 import ldrb_rr, strb_rr, stp_x_pre, ldp_x_post, b, bl, b_cond, cbz, cbnz, tbz, tbnz
from .a64 import ldr_s, str_s, ldr_w, str_w, ldrsw, ldr_s_rr, str_s_rr, ldr_w_rr, str_w_rr
from .a64 import ldrsw_rr, fcvt_sd, fcvt_ds, ext_bits, fcvtzs_w, fcvtzu_w, lsrv, lsr_ri
from .a64 import ret, vfadd, vfsub, vfmul, vfdiv, vfneg, vfsqrt, vfmul_elem, vmov, vzero, vdup
from .a64 import dup_lane, ins_hi, ins_lo, tst_rr
from .ir import O_CCALL, O_POPCNT, O_CLZ, O_CTZ, O_ROR, O_SALLOC
from .a64x import ldr_lit_x, blr, clz_x, clz_w, rbit_x, rbit_w, rorv_x, rorv_w, ror_ri_x, ror_ri_w
from .a64x import mov_w, cnt_8b, addv_8b, stp_zero, stp_zero_post, add_sp_x
from .narrow import narrow32
from .opt import dce
from .a64 import fmadd
from .sme import gemm_kernel

const _STACK_IN: int = 1 << 40

let _X15: int = 15
let _X16: int = 16
let _X17: int = 17
let _V30: int = 30
let _V31: int = 31

fn _width(ty: int) -> int {
    if ty == T_BOOL { return 1 }
    if ty == T_V2 or ty == T_V4 { return 16 }
    return 8
}

#: The single-precision form of a scalar double-precision FP instruction word (ftype 01 to 00).
fn _sp(w: int) -> int { return w & ~(1 << 22) }

#: `w` in single precision when `ty` is float32.
fn _fp(ty: int, w: int) -> int { return if ty == T_F32 { _sp(w) } else { w } }

#: A two-lane double vector instruction `w` as four float32 lanes when `ty` is `T_V4` (sz 1 to 0).
fn _vp(ty: int, w: int) -> int { return if ty == T_V4 { _sp(w) } else { w } }

fn _shift(w: int) -> int {
    if w == 1 { return 0 }
    if w == 4 { return 2 }
    if w == 16 { return 4 }
    return 3
}

#: Split edges that carry arguments out of a conditional branch, so every move sits on a
#: jump; then fold list addressing and place fusable compares right before their user.
pub fn prepare(f: Func) -> void {
    f.compute_rpo()
    let nb = f.blocks.len()
    for bi in 0..nb {
        let blk = f.blocks[bi]
        if blk.dead or blk.kind != K_BR { continue }
        for k in 0..2 {
            let s = blk.succ[k]
            if blk.succ_args[k].len() == 0 and f.blocks[s].params.len() == 0 { continue }
            let e = f.new_block()
            let eb = f.blocks[e]
            eb.kind = K_JMP
            eb.succ = [s]
            eb.succ_args = [blk.succ_args[k]]
            blk.succ[k] = e
            blk.succ_args[k] = []
        }
    }
    f.analyze()
    narrow32(f)
    _addressing(f)
    dce(f)
    _hoist_consts(f)
    _fuse(f)
}

fn _split_index(f: Func, idx: int) -> tuple[int, int] {
    let v = f.vals[idx]
    if v.op == O_CI { return (-1, v.imm) }
    if v.op == O_IADD and f.vals[v.args[1]].op == O_CI { return (v.args[0], f.vals[v.args[1]].imm) }
    return (idx, 0)
}

fn _addressing(f: Func) -> void {
    for blk in f.blocks {
        if blk.dead { continue }
        var bases: dict[str, int] = {}
        var out: list[int] = []
        for i in blk.insts {
            let v = f.vals[i]
            if v.op == O_OLOAD { v.op = O_LOAD }
            if v.op == O_OSTORE { v.op = O_STORE }
            let op = v.op
            if op != O_LOAD and op != O_STORE and op != O_VLOAD and op != O_VSTORE {
                out.push(i)
                continue
            }
            let ptr = v.args[0]
            v.elem = v.imm
            let w = if op == O_VLOAD or op == O_VSTORE {
                if v.elem == E_F32 {
                    4
                } else {
                    8
                }
            } elif elem_width(v.elem) == 4 {
                4
            } elif v.elem == E_B8 {
                1
            } elif op == O_LOAD {
                _width(v.ty)
            } else {
                _width(f.vals[v.args[2]].ty)
            }
            var (x, c) = _split_index(f, v.args[1])
            if c > 1 << 40 or c < -(1 << 40) {
                x = v.args[1]
                c = 0
            }
            var base = ptr
            var off = c * w
            var reg_index = -1
            let vec0 = op == O_VLOAD or op == O_VSTORE
            let fits = if vec0 {
                off >= -256 and off < 256 or off >= 0 and off % 16 == 0 and off < 65520
            } else {
                off >= -256 and off < (if w == 4 {
                    16380
                } else {
                    32760
                })
            }
            if x >= 0 and fits and c != 0 {
                let key = f"{ptr}:{x}"
                if key not in bases {
                    let a = f.make(O_ADDR, T_PTR, [ptr, x], _shift(w), 0.0, blk.id)
                    out.push(a)
                    bases[key] = a
                }
                base = bases[key]
            } elif x >= 0 {
                reg_index = v.args[1]
                off = 0
            } elif not fits {
                reg_index = v.args[1]
                off = 0
            }
            let vec = op == O_VLOAD or op == O_VSTORE
            if vec and reg_index >= 0 {
                let a = f.make(O_ADDR, T_PTR, [ptr, reg_index], _shift(w), 0.0, blk.id)
                out.push(a)
                base = a
                reg_index = -1
            }
            v.imm = off
            if op == O_LOAD or op == O_VLOAD {
                v.op = if vec { O_VLDX } else { O_LDX }
                v.args = if reg_index >= 0 { [base, reg_index] } else { [base] }
            } else {
                let value = v.args[2]
                v.op = if vec { O_VSTX } else { O_STX }
                v.args = if reg_index >= 0 { [base, value, reg_index] } else { [base, value] }
            }
            out.push(i)
        }
        blk.insts = out
    }
}

fn _imm_ok(f: Func, user: Val, k: int, c: Val) -> bool {
    if c.op == O_CF {
        if c.fimm == 0.0 and c.imm == 0 and (user.op == O_FCMP or user.op == O_UCHK) { return true }
        return false
    }
    let x = c.imm
    let op = user.op
    if op == O_IADD or op == O_ISUB or op == O_ADDO or op == O_SUBO or op == O_ICMP {
        return k == 1 and x > -4096 and x < 4096
    }
    if op == O_IMUL or op == O_MULO { return k == 1 and x > 0 and x & x - 1 == 0 }
    if op == O_IAND or op == O_IOR or op == O_IXOR { return k == 1 and logical_imm(x) >= 0 }
    if op == O_ISHL or op == O_ISHR { return k == 1 }
    if op == O_DIVO or op == O_MODO or op == O_IDIVF or op == O_IMODF { return k == 1 and x > 0 }
    if op == O_INDEX or op == O_LDX or op == O_STX { return true }
    if op == O_UCHK or op == O_CALL or op == O_SEL { return x >= 0 and x < 65536 }
    return x == 0
}

#: Give each loop a register copy of the constants its body cannot encode as immediates.
fn _hoist_consts(f: Func) -> void {
    if f.loops.len() == 0 { return }
    var pre_of: dict[int, int] = {}
    for (li, lp) in f.loops.enumerate() {
        var outside: list[int] = []
        for p in f.blocks[lp.header].preds {
            if p not in lp.blocks { outside.push(p) }
        }
        if outside.len() == 1 and f.blocks[outside[0]].kind == K_JMP { pre_of[li] = outside[0] }
    }
    var copies: dict[str, int] = {}
    for blk in f.blocks {
        if blk.dead { continue }
        let li0 = f.loop_of[blk.id]
        if li0 < 0 { continue }
        var li = li0
        while f.loops[li].parent >= 0 and f.loops[li].parent in pre_of { li = f.loops[li].parent }
        if li not in pre_of { continue }
        let pre = pre_of[li]
        for i in blk.insts {
            let v = f.vals[i]
            for (k, a) in v.args.enumerate() {
                let c = f.vals[a]
                if c.op != O_CI and c.op != O_CF { continue }
                if _imm_ok(f, v, k, c) { continue }
                let key = f"{li}:{a}"
                var cp = copies.get(key, -1)
                if cp < 0 {
                    cp = f.make(O_COPY, c.ty, [a], 0, 0.0, pre)
                    f.blocks[pre].insts.push(cp)
                    copies[key] = cp
                }
                v.args[k] = cp
            }
        }
    }
}

fn _fuse(f: Func) -> void {
    let uses = f.use_counts()
    for blk in f.blocks {
        if blk.dead { continue }
        if blk.kind == K_BR {
            let c = blk.cond
            let cv = f.vals[c]
            if (cv.op == O_ICMP or cv.op == O_FCMP) and cv.block == blk.id and uses[c] == 1 {
                let at = blk.insts.index(c)
                blk.insts.remove_at(at)
                blk.insts.push(c)
                f.fused.add(c)
            }
        }
        var k = 0
        while k < blk.insts.len() {
            let i = blk.insts[k]
            let v = f.vals[i]
            if v.op == O_UCHK or v.op == O_SEL {
                let c = v.args[0]
                let cv = f.vals[c]
                if (cv.op == O_ICMP or cv.op == O_FCMP) and cv.block == blk.id and uses[c] == 1 {
                    let at = blk.insts.index(c)
                    if at < k {
                        blk.insts.remove_at(at)
                        blk.insts.insert(k - 1, c)
                        f.fused.add(c)
                    }
                }
            }
            k += 1
        }
    }
}

class _Fix {
    pub var at: int
    pub var kind: int
    pub var cond: int
    pub var target: int
    pub var reg: int

    pub fn init(self, at: int, kind: int, cond: int, target: int, reg: int) {
        self.at = at
        self.kind = kind
        self.cond = cond
        self.target = target
        self.reg = reg
    }
}

class _Stub {
    pub var label: int
    pub var status: int
    pub var xs: list[int]
    pub var ds: list[int]
    pub var flush: list[int]
    pub var back: int
    pub var index_from: int
    pub var index_len: int
    pub var index_dst: int
    pub var propagate: bool
    pub var code: int

    pub fn init(self, label: int, status: int) {
        self.label = label
        self.status = status
        self.xs = []
        self.ds = []
        self.flush = []
        self.back = -1
        self.index_from = -1
        self.index_len = -1
        self.index_dst = -1
        self.propagate = false
        self.code = -1
    }
}

let _FCOND: list[int] = [0, 1, 0, 0, 0, 0, 6, 11, 13, 8, 10, 4, 12, 9]

#: Emits one function's code into a shared word list.
pub class Emitter {
    pub var words: list[int]
    pub var fixes: list[_Fix]
    pub var labels: dict[int, int]
    pub var next_label: int
    pub var calls: list[tuple[int, int]]
    pub var f: Func
    pub var a: Alloc
    pub var stubs: list[_Stub]
    pub var frame: int
    pub var out_size: int
    pub var save_at: int
    pub var link: bool
    pub var exit_label: int
    pub var flags_cond: int
    pub var forward: dict[int, int]
    pub var last_fcmp: tuple[int, int, int]
    #: Literal slots to patch at load: `(word index, helper)` pairs, flattened.
    pub var relocs: list[int]
    pub var pool: list[tuple[int, int]]
    pub var arrays: dict[int, int]
    #: The label of each SME kernel variant the unit calls, by gemm immediate.
    pub var gemm_labels: dict[int, int]

    pub fn init(self) {
        self.words = []
        self.fixes = []
        self.labels = {}
        self.next_label = 1000000
        self.calls = []
        self.f = Func("")
        self.a = Alloc(0)
        self.stubs = []
        self.frame = 0
        self.out_size = 0
        self.save_at = 0
        self.link = false
        self.exit_label = -1
        self.flags_cond = -1
        self.forward = {}
        self.last_fcmp = (-9, -1, -1)
        self.relocs = []
        self.pool = []
        self.arrays = {}
        self.gemm_labels = {}
    }

    pub fn put(self, w: int) -> void {
        if w < 0 or w > 0xFFFFFFFF { throw ValueError(f"tier: bad instruction word {w}") }
        self.words.push(w)
    }

    pub fn label(self) -> int {
        self.next_label += 1
        return self.next_label
    }

    pub fn here(self, lbl: int) -> void { self.labels[lbl] = self.words.len() }

    #: A branch to `lbl`: `cond` -1 is unconditional, kind 1 cbz/cbnz, kind 2 tbz/tbnz.
    pub fn jump(self, lbl: int, cond: int = -1, kind: int = 0, reg: int = 0) -> void {
        self.fixes.push(_Fix(self.words.len(), kind, cond, lbl, reg))
        self.put(0)
    }

    pub fn resolve(self) -> void {
        for fx in self.fixes {
            let off = self.labels[fx.target] - fx.at
            var w = 0
            if fx.kind == 0 {
                w = if fx.cond < 0 { b(off) } else { b_cond(fx.cond, off) }
            } elif fx.kind == 1 {
                w = if fx.cond == 0 { cbz(fx.reg, off) } else { cbnz(fx.reg, off) }
            } else {
                let bit = fx.reg >> 8
                let r = fx.reg & 255
                w = if fx.cond == 0 { tbz(r, bit, off) } else { tbnz(r, bit, off) }
            }
            self.words[fx.at] = w & 0xFFFFFFFF
        }
        self.fixes = []
    }

    fn slot_off(self, loc: int) -> int { return self.out_size + loc - SLOT }

    fn imm_mov(self, rd: int, value: int) -> void {
        for w in mov_imm(rd, value) { self.put(w) }
    }

    fn fconst(self, rd: int, v: Val) -> void {
        if v.imm == 0 {
            self.put(movi_d0(rd))
            return
        }
        let w = fmov_imm(rd, v.imm)
        if w >= 0 {
            self.put(_fp(v.ty, w))
            return
        }
        if v.ty == T_F32 {
            self.imm_mov(_X15, f32_bits(v.fimm))
            self.put(0x1E270000 | _X15 << 5 | rd)
            return
        }
        self.imm_mov(_X15, v.imm)
        self.put(fmov_dx(rd, _X15))
    }

    #: The condition a select tests: the flags of a fused compare, else a test of the bool.
    fn sel_cond(self, c: int) -> int {
        if c in self.f.fused { return self.flags_cond }
        let r = self.gx(c, _X16)
        self.put(tst_rr(r, r))
        return C_NE
    }

    #: The constant a spilled copy of a constant stands for, rebuilt at each use, or -1.
    fn remat(self, id: int) -> int {
        let v = self.f.vals[id]
        if v.op != O_COPY or self.a.loc[id] < SLOT { return -1 }
        let c = self.f.vals[v.args[0]]
        if c.op == O_CI and mov_imm(0, c.imm).len() == 1 { return c.id }
        if c.op == O_CF and (c.imm == 0 or fmov_imm(0, c.imm) >= 0) { return c.id }
        return -1
    }

    #: The x register holding `id`, materialising or reloading into `scratch` when needed.
    fn gx(self, id0: int, scratch: int) -> int {
        let r = self.remat(id0)
        let id = if r >= 0 { r } else { id0 }
        let v = self.f.vals[id]
        if v.op == O_CI {
            if v.imm == 0 { return 31 }
            self.imm_mov(scratch, v.imm)
            return scratch
        }
        let loc = self.a.loc[id]
        if loc >= SLOT {
            self.put(ldr_x(scratch, 31, self.slot_off(loc)))
            return scratch
        }
        if loc < 0 { throw ValueError(f"tier: v{id} has no location") }
        return loc
    }

    #: The v register holding `id` (as a number 0-31).
    fn gd(self, id0: int, scratch: int) -> int {
        let r = self.remat(id0)
        let id = if r >= 0 { r } else { id0 }
        let v = self.f.vals[id]
        if v.op == O_CF {
            self.fconst(scratch, v)
            return scratch
        }
        let loc = self.a.loc[id]
        if loc >= SLOT {
            if v.ty == T_V2 or v.ty == T_V4 {
                self.put(ldr_q(scratch, 31, self.slot_off(loc)))
            } else {
                self.put(ldr_d(scratch, 31, self.slot_off(loc)))
            }
            return scratch
        }
        if loc < 0 { throw ValueError(f"tier: v{id} has no location") }
        return loc - FPR
    }

    fn dx(self, id: int) -> int {
        let loc = self.a.loc[id]
        if loc >= SLOT or loc < 0 { return _X16 }
        return loc
    }

    fn dd(self, id: int) -> int {
        let loc = self.a.loc[id]
        if loc >= SLOT or loc < 0 { return _V30 }
        return loc - FPR
    }

    #: Store a result computed in its scratch register back to its spill slot.
    fn done(self, id: int, reg: int) -> void {
        let loc = self.a.loc[id]
        if loc < SLOT { return }
        let ty = self.f.vals[id].ty
        if ty == T_V2 or ty == T_V4 {
            self.put(str_q(reg, 31, self.slot_off(loc)))
        } elif is_float_ty(ty) {
            self.put(str_d(reg, 31, self.slot_off(loc)))
        } else {
            self.put(str_x(reg, 31, self.slot_off(loc)))
        }
    }

    fn sp_adjust(self, sub: bool, amount: int) -> void {
        var left = amount
        while left > 0 {
            let step = if left > 4095 { 4095 & ~15 } else { left }
            self.put(if sub { sub_ri(31, 31, step) } else { add_ri(31, 31, step) })
            left -= step
        }
    }

    #: Lay out the frame: outgoing arguments, spill slots, then saved registers.
    fn setup_frame(self) -> void {
        let f = self.f
        var out_words = 0
        for b in f.blocks {
            if b.dead { continue }
            for i in b.insts {
                let v = f.vals[i]
                if v.op != O_CALL { continue }
                var ni = 0
                var nf = 0
                for x in v.args {
                    if is_fpr(f.vals[x].ty) { nf += 1 } else { ni += 1 }
                }
                let extra = (if ni > 8 { ni - 8 } else { 0 }) + (if nf > 8 { nf - 8 } else { 0 })
                if extra > out_words { out_words = extra }
            }
        }
        self.out_size = (out_words * 8 + 15) // 16 * 16
        self.save_at = self.out_size + (self.a.slots + 15) // 16 * 16
        let total = self.save_at + self.a.saved.len() * 8
        self.frame = (total + 15) // 16 * 16
        self.link = f.calls
        self.arrays = {}
        for b in f.blocks {
            if b.dead { continue }
            for i in b.insts {
                if f.vals[i].op != O_SALLOC { continue }
                self.arrays[i] = self.frame
                self.frame += (f.vals[i].imm * 8 + 15) // 16 * 16
            }
        }
    }

    fn prologue(self) -> void {
        if self.link {
            self.put(stp_x_pre(29, 30, 31, -16))
            self.put(mov_sp(29, 31))
        }
        self.sp_adjust(true, self.frame)
        for (k, r) in self.a.saved.enumerate() {
            if r >= FPR {
                self.put(str_d(r - FPR, 31, self.save_at + k * 8))
            } else {
                self.put(str_x(r, 31, self.save_at + k * 8))
            }
        }
        var dsts: list[int] = []
        var srcs: list[int] = []
        var tys: list[int] = []
        let f = self.f
        let incoming = self.frame + (if self.link { 16 } else { 0 })
        var nint = 0
        var nflt = 0
        for i in f.blocks[0].insts {
            let v = f.vals[i]
            if v.op != O_ARG { continue }
            if v.imm >= 1000 { nflt += 1 } else { nint += 1 }
        }
        for i in f.blocks[0].insts {
            let v = f.vals[i]
            if v.op != O_ARG { continue }
            let loc = self.a.loc[i]
            if loc < 0 { continue }
            var src = -1
            if v.imm >= 1000 {
                let k = v.imm - 1000
                if k < 8 {
                    src = FPR + k
                } else {
                    let over_i = if nint > 8 { nint - 8 } else { 0 }
                    src = -(_STACK_IN + incoming + (over_i + k - 8) * 8)
                }
            } else {
                if v.imm < 8 {
                    src = v.imm
                } else {
                    src = -(_STACK_IN + incoming + (v.imm - 8) * 8)
                }
            }
            dsts.push(loc)
            srcs.push(src)
            tys.push(v.ty)
        }
        self.parallel(dsts, srcs, tys)
    }

    fn epilogue(self) -> void {
        for (k, r) in self.a.saved.enumerate() {
            if r >= FPR {
                self.put(ldr_d(r - FPR, 31, self.save_at + k * 8))
            } else {
                self.put(ldr_x(r, 31, self.save_at + k * 8))
            }
        }
        self.sp_adjust(false, self.frame)
        if self.link { self.put(ldp_x_post(29, 30, 31, 16)) }
        self.put(ret())
    }

    #: Move `srcs` into `dsts` as one parallel copy. Sources at or below -_STACK_IN are incoming
    #: stack arguments, -100 - id are constants; destinations are registers or slots.
    fn parallel(self, dsts: list[int], srcs: list[int], tys: list[int]) -> void {
        var d = dsts.copy()
        var s = srcs.copy()
        var t = tys.copy()
        var k = d.len() - 1
        while k >= 0 {
            if d[k] == s[k] {
                d.remove_at(k)
                s.remove_at(k)
                t.remove_at(k)
            }
            k -= 1
        }
        while d.len() > 0 {
            var pick = -1
            for (i, dl) in d.enumerate() {
                var blocked = false
                for (j, sl) in s.enumerate() {
                    if j != i and sl == dl { blocked = true }
                }
                if not blocked {
                    pick = i
                    break
                }
            }
            if pick >= 0 {
                self.move1(d[pick], s[pick], t[pick])
                d.remove_at(pick)
                s.remove_at(pick)
                t.remove_at(pick)
                continue
            }
            let held = d[0]
            let fpr = is_fpr(t[0])
            let tmp = if fpr { -60 } else { -61 }
            self.move1(tmp, held, t[0])
            for (j, sl) in s.enumerate() {
                if sl == held { s[j] = tmp }
            }
        }
    }

    fn move1(self, dl: int, sl: int, ty: int) -> void {
        let fpr = is_fpr(ty)
        var src = -1
        if sl <= -_STACK_IN {
            let off = -sl - _STACK_IN
            src = if fpr { _V31 } else { _X17 }
            if fpr { self.put(ldr_d(src, 31, off)) } else { self.put(ldr_x(src, 31, off)) }
        } elif sl <= -100 {
            let cv = self.f.vals[-100 - sl]
            src = if fpr { _V31 } else { _X17 }
            if dl >= 0 and dl < SLOT {
                src = if fpr { dl - FPR } else { dl }
            }
            if fpr { self.fconst(src, cv) } else { self.imm_mov(src, cv.imm) }
        } elif sl == -60 {
            src = _V30
        } elif sl == -61 {
            src = _X16
        } elif sl >= SLOT {
            src = if fpr { _V31 } else { _X17 }
            let off = self.slot_off(sl)
            if ty == T_V2 or ty == T_V4 {
                self.put(ldr_q(src, 31, off))
            } elif fpr {
                self.put(ldr_d(src, 31, off))
            } else {
                self.put(ldr_x(src, 31, off))
            }
        } else {
            src = if fpr { sl - FPR } else { sl }
        }
        if dl == -60 {
            self.reg_move(ty, _V30, src)
            return
        }
        if dl == -61 {
            self.reg_move(ty, _X16, src)
            return
        }
        if dl >= SLOT {
            let off = self.slot_off(dl)
            if ty == T_V2 or ty == T_V4 {
                self.put(str_q(src, 31, off))
            } elif fpr {
                self.put(str_d(src, 31, off))
            } else {
                self.put(str_x(src, 31, off))
            }
            return
        }
        if dl <= -20000 {
            let off = -dl - 20000
            if fpr { self.put(str_d(src, 31, off)) } else { self.put(str_x(src, 31, off)) }
            return
        }
        self.reg_move(ty, if fpr { dl - FPR } else { dl }, src)
    }

    fn reg_move(self, ty: int, dst: int, src: int) -> void {
        if dst == src { return }
        if ty == T_V2 or ty == T_V4 {
            self.put(vmov(dst, src))
        } elif is_fpr(ty) {
            self.put(fmov_dd(dst, src))
        } else {
            self.put(mov_rr(dst, src))
        }
    }

    fn src_of(self, id: int) -> int {
        let v = self.f.vals[id]
        if v.op == O_CI or v.op == O_CF { return -100 - id }
        let r = self.remat(id)
        if r >= 0 { return -100 - r }
        return self.a.loc[id]
    }

    fn moves_needed(self, target: int, args: list[int]) -> bool {
        for (k, p) in self.f.blocks[target].params.enumerate() {
            let dl = self.a.loc[p]
            if dl < 0 { continue }
            if self.src_of(args[k]) != dl { return true }
        }
        return false
    }

    fn dest(self, b: int) -> int {
        var x = b
        var guard = 0
        while x in self.forward and guard < 64 {
            x = self.forward[x]
            guard += 1
        }
        return x
    }

    fn edge(self, target: int, args: list[int]) -> void {
        let params = self.f.blocks[target].params
        var dsts: list[int] = []
        var srcs: list[int] = []
        var tys: list[int] = []
        for (k, p) in params.enumerate() {
            let dl = self.a.loc[p]
            if dl < 0 { continue }
            dsts.push(dl)
            srcs.push(self.src_of(args[k]))
            tys.push(self.f.vals[p].ty)
        }
        self.parallel(dsts, srcs, tys)
    }

    fn stub(self, status: int) -> _Stub {
        let s = _Stub(self.label(), status)
        self.stubs.push(s)
        return s
    }

    fn trap_with_flush(self, v: Val, status: int) -> _Stub {
        let s = self.stub(status)
        s.flush = v.flush
        return s
    }

    #: Emit function `f` with allocation `a`; `fn_labels` maps unit indices to labels.
    pub fn function(self, f: Func, a: Alloc, entry_label: int) -> void {
        self.f = f
        self.a = a
        self.stubs = []
        self.setup_frame()
        self.here(entry_label)
        self.prologue()
        self.exit_label = self.label()
        self.forward = {}
        for bid in a.order {
            let blk = f.blocks[bid]
            if bid == 0 or
                blk.insts.len() > 0 or
                blk.kind != K_JMP or
                self.moves_needed(blk.succ[0], blk.succ_args[0]) {
                continue
            }
            self.forward[bid] = blk.succ[0]
        }
        var order: list[int] = []
        for bid in a.order {
            if bid not in self.forward { order.push(bid) }
        }
        for (k, bid) in order.enumerate() {
            let next = if k + 1 < order.len() { order[k + 1] } else { -1 }
            self.block(f.blocks[bid], next)
        }
        for s in self.stubs { self.emit_stub(s) }
        self.here(self.exit_label)
        self.epilogue()
        self.emit_pool()
        var global: list[_Fix] = []
        var local: list[_Fix] = []
        for fx in self.fixes {
            if fx.kind == 3 { global.push(fx) } else { local.push(fx) }
        }
        self.fixes = local
        self.resolve()
        self.fixes = global
        for bid in order {
            if bid in self.labels { self.labels.remove(bid) }
        }
    }

    fn emit_stub(self, s: _Stub) -> void {
        self.here(s.label)
        let f = self.f
        if s.index_from >= 0 {
            let x = self.gx(s.index_from, _X16)
            let n = self.gx(s.index_len, _X17)
            let fail = self.label()
            self.jump(fail, 0, 2, x | 63 << 8)
            self.put(add_rr(_X17, x, n))
            self.jump(fail, 1, 2, _X17 | 63 << 8)
            let dst = self.dx(s.index_dst)
            self.put(mov_rr(dst, _X17))
            self.done(s.index_dst, dst)
            self.jump(s.back)
            self.here(fail)
        }
        var k = 0
        while k < s.flush.len() {
            let ptr = s.flush[k]
            let idx = s.flush[k + 1]
            let val = s.flush[k + 2]
            let ty = f.vals[val].ty
            let kind = s.flush[k + 3]
            let w = if elem_width(kind) == 4 { 4 } else { _width(ty) }
            let p = self.gx(ptr, _X16)
            if p != _X16 { self.put(mov_rr(_X16, p)) }
            let iv = f.vals[idx]
            if iv.op == O_CI {
                self.imm_mov(_X17, iv.imm * w)
                self.put(add_rr(_X16, _X16, _X17))
            } else {
                let i = self.gx(idx, _X17)
                self.put(add_rr(_X16, _X16, i, _shift(w)))
            }
            if kind == E_F32 and ty == T_F32 {
                self.put(str_s(self.gd(val, _V31), _X16, 0))
            } elif kind == E_F32 {
                self.put(fcvt_sd(_V31, self.gd(val, _V31)))
                self.put(str_s(_V31, _X16, 0))
            } elif kind == E_I32 or kind == E_U32 {
                self.put(str_w(self.gx(val, _X17), _X16, 0))
            } elif ty == T_F32 {
                self.put(fcvt_ds(_V31, self.gd(val, _V31)))
                self.put(str_d(_V31, _X16, 0))
            } elif ty == T_F64 {
                self.put(str_d(self.gd(val, _V31), _X16, 0))
            } elif ty == T_BOOL {
                self.put(strb(self.gx(val, _X17), _X16, 0))
            } else {
                self.put(str_x(self.gx(val, _X17), _X16, 0))
            }
            k += 4
        }
        if s.propagate {
            self.jump(self.exit_label)
            return
        }
        if s.ds.len() > 0 {
            let r = self.gd(s.ds[0], _V31)
            if r != 0 { self.put(fmov_dd(0, r)) }
        }
        if s.xs.len() > 1 {
            let r1 = self.gx(s.xs[0], _X16)
            if r1 != _X16 { self.put(mov_rr(_X16, r1)) }
            let r2 = self.gx(s.xs[1], _X17)
            self.put(mov_rr(2, r2))
            self.put(mov_rr(1, _X16))
            if s.xs.len() > 2 {
                let r3 = self.gx(s.xs[2], 3)
                if r3 != 3 { self.put(mov_rr(3, r3)) }
            }
        } elif s.xs.len() == 1 {
            let r1 = self.gx(s.xs[0], _X16)
            self.put(mov_rr(1, r1))
        }
        if s.code >= 0 { self.imm_mov(1, s.code) }
        self.imm_mov(0, s.status)
        self.jump(self.exit_label)
    }

    fn block(self, blk: Block, next: int) -> void {
        let f = self.f
        self.here(blk.id)
        for i in blk.insts { self.inst(i) }
        if blk.kind == K_RET {
            var ints: list[int] = []
            var flts: list[int] = []
            for r in blk.rets {
                if is_fpr(f.vals[r].ty) { flts.push(r) } else { ints.push(r) }
            }
            var dsts: list[int] = []
            var srcs: list[int] = []
            var tys: list[int] = []
            for (k, r) in ints.enumerate() {
                dsts.push(1 + k)
                srcs.push(self.src_of(r))
                tys.push(f.vals[r].ty)
            }
            for (k, r) in flts.enumerate() {
                dsts.push(FPR + k)
                srcs.push(self.src_of(r))
                tys.push(T_F64)
            }
            self.parallel(dsts, srcs, tys)
            self.put(movz(0, 0, 0))
            if next == -1 and self.stubs.len() == 0 {
                self.jump(self.exit_label)
            } else {
                self.jump(self.exit_label)
            }
            return
        }
        if blk.kind == K_JMP {
            self.edge(blk.succ[0], blk.succ_args[0])
            let to = self.dest(blk.succ[0])
            if to != next { self.jump(to) }
            return
        }
        let c = blk.cond
        var cond = -1
        if c in f.fused {
            cond = self.flags_cond
        } else {
            let r = self.gx(c, _X16)
            let t = self.dest(blk.succ[0])
            let e = self.dest(blk.succ[1])
            if t == next {
                self.jump(e, 0, 1, r)
            } else {
                self.jump(t, 1, 1, r)
                if e != next { self.jump(e) }
            }
            return
        }
        let t = self.dest(blk.succ[0])
        let e = self.dest(blk.succ[1])
        if t == next {
            self.jump(e, cond ^ 1)
        } else {
            self.jump(t, cond)
            if e != next { self.jump(e) }
        }
    }

    fn compare(self, v: Val) -> int {
        let f = self.f
        if v.op == O_FCMP {
            let ty = f.vals[v.args[0]].ty
            let a = self.gd(v.args[0], _V30)
            let bv = f.vals[v.args[1]]
            let b2 = if bv.op == O_CF and bv.imm == 0 { -1 } else { self.gd(v.args[1], _V31) }
            let (at, pa, pb) = self.last_fcmp
            let key_b = if ty == T_F32 { b2 + 1000 } else { b2 }
            if at == self.words.len() - 2 and
                pa == a and
                pb == key_b and
                a != _V30 and
                b2 != _V31 and
                b2 != _V30 {
                return _FCOND[v.imm]
            }
            self.last_fcmp = (self.words.len(), a, key_b)
            if b2 < 0 {
                self.put(_fp(ty, fcmp_zero(a)))
            } else {
                self.put(_fp(ty, fcmp(a, b2)))
            }
            return _FCOND[v.imm]
        }
        let x = self.gx(v.args[0], _X16)
        let rhs = f.vals[v.args[1]]
        if rhs.op == O_CI and rhs.imm >= 0 and rhs.imm < 4096 {
            self.put(cmp_ri(x, rhs.imm))
        } elif rhs.op == O_CI and rhs.imm < 0 and rhs.imm > -4096 {
            self.put(cmn_ri(x, -rhs.imm))
        } else {
            self.put(cmp_rr(x, self.gx(v.args[1], _X17)))
        }
        return v.imm
    }

    fn ov_stub(self, v: Val, code: int) -> _Stub {
        let s = self.trap_with_flush(v, S_OVERFLOW)
        s.code = code
        return s
    }

    fn addsub(self, v: Val, sub: bool, checked: bool) -> void {
        let f = self.f
        let d = self.dx(v.id)
        let x = self.gx(v.args[0], _X16)
        let rhs = f.vals[v.args[1]]
        var c = 1 << 20
        let sf = if v.elem == 32 { 0x7FFFFFFF } else { 0xFFFFFFFF }
        if rhs.op == O_CI and rhs.imm > -4096 and rhs.imm < 4096 {
            c = if sub { -rhs.imm } else { rhs.imm }
        }
        if rhs.op == O_CI and c >= 0 and c < 4096 {
            self.put(if checked { adds_ri(d, x, c) } else { add_ri(d, x, c) & sf })
        } elif rhs.op == O_CI and c < 0 and c > -4096 {
            self.put(if checked { subs_ri(d, x, -c) } else { sub_ri(d, x, -c) & sf })
        } else {
            let y = self.gx(v.args[1], _X17)
            if sub {
                self.put(if checked { subs_rr(d, x, y) } else { sub_rr(d, x, y) & sf })
            } else {
                self.put(if checked { adds_rr(d, x, y) } else { add_rr(d, x, y) & sf })
            }
        }
        if checked {
            let s = self.ov_stub(v, if sub { OV_SUB } else { OV_ADD })
            self.jump(s.label, 6)
        }
        self.done(v.id, d)
    }

    fn inst(self, id: int) -> void {
        let f = self.f
        let v = f.vals[id]
        let op = v.op
        let args = v.args
        if op == O_CI or op == O_CF or op == O_PARAM or op == O_ARG or op == O_NOP { return }
        if self.remat(id) >= 0 { return }
        if op == O_ICMP or op == O_FCMP {
            let cond = self.compare(v)
            if id in f.fused {
                self.flags_cond = cond
                return
            }
            let d = self.dx(id)
            self.put(cset(d, cond))
            self.done(id, d)
            return
        }
        if op == O_UCHK {
            let s = self.trap_with_flush(v, v.imm)
            for x in args[1:] {
                if is_fpr(f.vals[x].ty) { s.ds.push(x) } else { s.xs.push(x) }
            }
            if args[0] in f.fused {
                self.jump(s.label, self.flags_cond)
            } else {
                self.jump(s.label, 1, 1, self.gx(args[0], _X16))
            }
            return
        }
        if op == O_STX {
            let ty = f.vals[args[1]].ty
            let base = self.gx(args[0], _X16)
            if v.elem == E_F32 and ty == T_F32 {
                let src = self.gd(args[1], _V31)
                if args.len() == 3 {
                    self.put(str_s_rr(src, base, self.gx(args[2], _X17)))
                } else {
                    self.put(str_s(src, base, v.imm))
                }
                return
            }
            if v.elem == E_F32 {
                self.put(fcvt_sd(_V31, self.gd(args[1], _V31)))
                if args.len() == 3 {
                    self.put(str_s_rr(_V31, base, self.gx(args[2], _X17)))
                } else {
                    self.put(str_s(_V31, base, v.imm))
                }
                return
            }
            if v.elem == E_I32 or v.elem == E_U32 {
                if args.len() == 3 {
                    self.put(str_w_rr(self.gx(args[1], _X15), base, self.gx(args[2], _X17)))
                } else {
                    self.put(str_w(self.gx(args[1], _X17), base, v.imm))
                }
                return
            }
            if args.len() == 3 {
                let idx = self.gx(args[2], _X17)
                if ty == T_F64 {
                    self.put(str_d_rr(self.gd(args[1], _V31), base, idx))
                } elif ty == T_BOOL {
                    let val = self.gx(args[1], _X15)
                    self.put(add_rr(_X16, base, idx))
                    self.put(strb(val, _X16, 0))
                } else {
                    self.put(str_x_rr(self.gx(args[1], _X15), base, idx))
                }
            } else {
                if ty == T_F64 {
                    self.put(str_d(self.gd(args[1], _V31), base, v.imm))
                } elif ty == T_BOOL {
                    self.put(strb(self.gx(args[1], _X17), base, v.imm))
                } else {
                    self.put(str_x(self.gx(args[1], _X17), base, v.imm))
                }
            }
            return
        }
        if op == O_VSTX {
            let base = self.gx(args[0], _X16)
            self.put(str_q(self.gd(args[1], _V31), base, v.imm))
            return
        }
        if op == O_CALL {
            self.call(v)
            return
        }
        if op >= O_CCALL and op <= O_SALLOC {
            self.ext_inst(v)
            return
        }
        if op == O_GEMM {
            self.gemm(v)
            return
        }
        if op == O_INDEX {
            let d = self.dx(id)
            let x = self.gx(args[0], _X16)
            let n = self.gx(args[1], _X17)
            self.put(cmp_rr(x, n))
            let s = self.trap_with_flush(v, S_INDEX)
            s.xs = [args[0], args[1], f.ci(if v.elem == E_B8 { 1 } else { 0 })]
            if v.imm == 1 {
                self.jump(s.label, 2)
                if d != x { self.put(mov_rr(d, x)) }
                self.done(id, d)
                return
            }
            s.index_from = args[0]
            s.index_len = args[1]
            s.index_dst = id
            let back = self.label()
            s.back = back
            self.jump(s.label, 2)
            if d != x { self.put(mov_rr(d, x)) }
            self.done(id, d)
            self.here(back)
            return
        }
        if op == O_ADDO or op == O_IADD {
            self.addsub(v, false, op == O_ADDO)
            return
        }
        if op == O_SUBO or op == O_ISUB {
            self.addsub(v, true, op == O_SUBO)
            return
        }
        if is_fpr(v.ty) {
            self.float_inst(v)
            return
        }
        let d = self.dx(id)
        if op == O_LDX and (v.elem == E_I32 or v.elem == E_U32) {
            let base = self.gx(args[0], _X16)
            let signed = v.elem == E_I32
            if args.len() == 2 {
                let idx = self.gx(args[1], _X17)
                self.put(if signed { ldrsw_rr(d, base, idx) } else { ldr_w_rr(d, base, idx) })
            } else {
                self.put(if signed { ldrsw(d, base, v.imm) } else { ldr_w(d, base, v.imm) })
            }
        } elif op == O_LDX {
            let base = self.gx(args[0], _X16)
            if args.len() == 2 {
                let idx = self.gx(args[1], _X17)
                if v.ty == T_BOOL or v.elem == E_B8 {
                    self.put(ldrb_rr(d, base, idx))
                } else {
                    self.put(ldr_x_rr(d, base, idx))
                }
            } elif v.ty == T_BOOL or v.elem == E_B8 {
                self.put(ldrb(d, base, v.imm))
            } else {
                self.put(ldr_x(d, base, v.imm))
            }
        } elif op == O_ADDR {
            self.put(add_rr(d, self.gx(args[0], _X16), self.gx(args[1], _X17), v.imm))
        } elif op == O_COPY {
            let cv = f.vals[args[0]]
            if cv.op == O_CI {
                self.imm_mov(d, cv.imm)
            } else {
                let src = self.gx(args[0], _X16)
                if src != d { self.put(mov_rr(d, src)) }
            }
        } elif op == O_IMUL or op == O_MULO {
            let x = self.gx(args[0], _X16)
            let rhs = f.vals[args[1]]
            let sh = if rhs.op == O_CI and op == O_IMUL { _log2(rhs.imm) } else { -1 }
            if sh >= 0 {
                self.put(lsl_ri(d, x, sh))
            } else {
                let y = self.gx(args[1], _X17)
                if op == O_MULO {
                    self.put(smulh(_X15, x, y))
                    self.put(mul_rr(d, x, y))
                    self.put(cmp_asr(_X15, d, 63))
                    let s = self.ov_stub(v, if v.imm == 5 { 5 } else { OV_MUL })
                    self.jump(s.label, 1)
                } else {
                    self.put(mul_rr(d, x, y) & (if v.elem == 32 { 0x7FFFFFFF } else { 0xFFFFFFFF }))
                }
            }
        } elif op == O_IAND or op == O_IOR or op == O_IXOR {
            let x = self.gx(args[0], _X16)
            let rhs = f.vals[args[1]]
            let enc = if rhs.op == O_CI { logical_imm(rhs.imm) } else { -1 }
            if enc >= 0 {
                if op == O_IAND {
                    self.put(and_ri(d, x, enc))
                } elif op == O_IOR {
                    self.put(0xB2000000 | enc << 10 | x << 5 | d)
                } else {
                    self.put(eor_ri(d, x, enc))
                }
            } else {
                let y = self.gx(args[1], _X17)
                if op == O_IAND {
                    self.put(and_rr(d, x, y))
                } elif op == O_IOR {
                    self.put(orr_rr(d, x, y))
                } else {
                    self.put(eor_rr(d, x, y))
                }
            }
        } elif op == O_ISHL or op == O_ISHR {
            let x = self.gx(args[0], _X16)
            let rhs = f.vals[args[1]]
            if rhs.op == O_CI {
                if op == O_ISHL {
                    self.put(lsl_ri(d, x, rhs.imm & 63))
                } else {
                    self.put(asr_ri(d, x, rhs.imm & 63))
                }
            } else {
                let y = self.gx(args[1], _X17)
                self.put(if op == O_ISHL { lslv(d, x, y) } else { asrv(d, x, y) })
            }
        } elif op == O_ISHRU {
            let x = self.gx(args[0], _X16)
            let rhs = f.vals[args[1]]
            if rhs.op == O_CI {
                self.put(lsr_ri(d, x, rhs.imm & 63))
            } else {
                self.put(lsrv(d, x, self.gx(args[1], _X17)))
            }
        } elif op == O_EXT {
            self.put(ext_bits(d, self.gx(args[0], _X16), v.imm & 63, v.imm < 64))
        } elif op == O_F2IS {
            let x = self.gd(args[0], _V30)
            if v.imm == 1 {
                self.put(fcvtzu_w(d, x))
            } else {
                self.put(fcvtzs_w(d, x))
                self.put(ext_bits(d, d, 32, true))
            }
        } elif op == O_INEG {
            self.put(neg_r(d, self.gx(args[0], _X16)))
        } elif op == O_NEGO {
            self.put(negs_r(d, self.gx(args[0], _X16)))
            let s = self.ov_stub(v, OV_NEG)
            self.jump(s.label, 6)
        } elif op == O_ABSO {
            let x = self.gx(args[0], _X16)
            self.put(negs_r(_X17, x))
            let s = self.ov_stub(v, if v.imm == 1 { 6 } else { 7 })
            self.jump(s.label, 6)
            self.put(csel(d, x, _X17, 4))
        } elif op == O_IMIN or op == O_IMAX {
            let x = self.gx(args[0], _X16)
            let y = self.gx(args[1], _X17)
            self.put(cmp_rr(y, x))
            self.put(csel(d, y, x, if op == O_IMIN { C_LT } else { C_GT }))
        } elif op == O_NOT {
            self.put(eor_ri(d, self.gx(args[0], _X16), logical_imm(1)))
        } elif op == O_SEL {
            let cc = self.sel_cond(args[0])
            let x = self.gx(args[1], _X16)
            let y = self.gx(args[2], _X17)
            self.put(csel(d, x, y, cc))
        } elif op == O_DIVO or op == O_MODO or op == O_IDIVF or op == O_IMODF {
            let r = self.divmod(v, if d == _X16 { _X15 } else { d })
            self.done(id, r)
            return
        } elif op == O_F2I {
            let x = self.gd(args[0], _V30)
            self.imm_mov(_X17, 0x43E0000000000000)
            self.put(fmov_dx(_V31, _X17))
            self.put(fcmp(x, _V31))
            let s = self.trap_with_flush(v, S_F2I)
            s.ds = [args[0]]
            self.jump(s.label, 10)
            self.jump(s.label, 6)
            self.put(fneg(_V31, _V31))
            self.put(fcmp(x, _V31))
            self.jump(s.label, 4)
            self.put(fcvtzs(d, x))
        } else {
            throw ValueError(f"tier: no arm64 lowering for {f.show(id)}")
        }
        self.done(id, d)
    }

    fn divmod(self, v: Val, d: int) -> int {
        let f = self.f
        let is_div = v.op == O_DIVO or v.op == O_IDIVF
        let rhs = f.vals[v.args[1]]
        let x = self.gx(v.args[0], _X16)
        if rhs.op == O_CI and rhs.imm > 0 {
            let sh = _log2(rhs.imm)
            if sh >= 0 {
                if is_div {
                    self.put(asr_ri(d, x, sh))
                } elif rhs.imm == 1 {
                    self.put(movz(d, 0, 0))
                } else {
                    self.put(and_ri(d, x, logical_imm(rhs.imm - 1)))
                }
                return d
            }
        }
        let y = self.gx(v.args[1], _X17)
        let checked = v.op == O_DIVO or v.op == O_MODO
        if checked and not (rhs.op == O_CI and rhs.imm != 0) {
            let s = self.trap_with_flush(v, S_IDIV0)
            self.jump(s.label, 0, 1, y)
        }
        if is_div and checked and not (rhs.op == O_CI and rhs.imm != -1) {
            self.put(cmn_ri(y, 1))
            self.put(ccmp_ri(x, 1, 0, C_EQ))
            let s2 = self.ov_stub(v, OV_FLOORDIV)
            self.jump(s2.label, 6)
        }
        if x != _X16 { self.put(mov_rr(_X16, x)) }
        if y != _X17 { self.put(mov_rr(_X17, y)) }
        self.put(sdiv(d, _X16, _X17))
        if is_div {
            self.put(msub(_X16, d, _X17, _X16))
            self.put(eor_rr(_X17, _X16, _X17))
            self.put(cmp_ri(_X16, 0))
            self.put(ccmp_ri(_X17, 0, 0, C_NE))
            self.put(sub_ri(_X17, d, 1))
            self.put(csel(d, _X17, d, C_LT))
        } else {
            self.put(msub(d, d, _X17, _X16))
            self.put(eor_rr(_X16, d, _X17))
            self.put(cmp_ri(d, 0))
            self.put(ccmp_ri(_X16, 0, 0, C_NE))
            self.put(add_rr(_X16, d, _X17))
            self.put(csel(d, _X16, d, C_LT))
        }
        return d
    }

    fn float_inst(self, v: Val) -> void {
        let f = self.f
        let op = v.op
        let args = v.args
        let d = self.dd(v.id)
        if op == O_LDX and v.elem == E_F32 {
            let base = self.gx(args[0], _X16)
            if args.len() == 2 {
                self.put(ldr_s_rr(d, base, self.gx(args[1], _X17)))
            } else {
                self.put(ldr_s(d, base, v.imm))
            }
            if v.ty != T_F32 { self.put(fcvt_ds(d, d)) }
        } elif op == O_LDX {
            let base = self.gx(args[0], _X16)
            if args.len() == 2 {
                self.put(ldr_d_rr(d, base, self.gx(args[1], _X17)))
            } else {
                self.put(ldr_d(d, base, v.imm))
            }
        } elif op == O_VLDX {
            self.put(ldr_q(d, self.gx(args[0], _X16), v.imm))
        } elif op == O_COPY {
            let cv = f.vals[args[0]]
            if cv.op == O_CF {
                self.fconst(d, cv)
            } else {
                let src = self.gd(args[0], _V30)
                if src != d { self.put(if v.ty == T_V2 { vmov(d, src) } else { fmov_dd(d, src) }) }
            }
        } elif op == O_FADD {
            self.put(_fp(v.ty, fadd(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_FSUB {
            self.put(_fp(v.ty, fsub(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_FMUL {
            self.put(_fp(v.ty, fmul(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_FDIV {
            self.put(_fp(v.ty, fdiv(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_FNEG {
            self.put(_fp(v.ty, fneg(d, self.gd(args[0], _V30))))
        } elif op == O_FABS {
            self.put(_fp(v.ty, fabs_d(d, self.gd(args[0], _V30))))
        } elif op == O_FSQRT {
            self.put(_fp(v.ty, fsqrt(d, self.gd(args[0], _V30))))
        } elif op == O_FRND and v.ty == T_F32 {
            self.put(fcvt_sd(d, self.gd(args[0], _V30)))
        } elif op == O_FRND {
            self.put(fcvt_sd(d, self.gd(args[0], _V30)))
            self.put(fcvt_ds(d, d))
        } elif op == O_FEXT {
            self.put(fcvt_ds(d, self.gd(args[0], _V30)))
        } elif op == O_FFLOOR {
            self.put(_fp(v.ty, frintm(d, self.gd(args[0], _V30))))
        } elif op == O_FCEIL {
            self.put(_fp(v.ty, frintp(d, self.gd(args[0], _V30))))
        } elif op == O_FTRUNC {
            self.put(_fp(v.ty, frintz(d, self.gd(args[0], _V30))))
        } elif op == O_I2F {
            self.put(scvtf(d, self.gx(args[0], _X16)))
        } elif op == O_FMA {
            let x = self.gd(args[0], _V30)
            let y = self.gd(args[1], _V31)
            let cv = f.vals[args[2]]
            let cl = self.a.loc[args[2]]
            let t = v.ty
            if cv.op == O_CF or cl >= SLOT {
                if d != x and d != y and d != _V30 {
                    self.put(_fp(t, fmadd(d, x, y, self.gd(args[2], d), v.imm)))
                } else {
                    self.put(_fp(t, fmul(_V30, x, y)))
                    let z = self.gd(args[2], _V31)
                    if v.imm == 0 {
                        self.put(_fp(t, fadd(d, _V30, z)))
                    } elif v.imm == 1 {
                        self.put(_fp(t, fsub(d, z, _V30)))
                    } else {
                        self.put(_fp(t, fsub(d, _V30, z)))
                    }
                }
            } else {
                self.put(_fp(t, fmadd(d, x, y, cl - FPR, v.imm)))
            }
        } elif op == O_FMIN or op == O_FMAX {
            let x = self.gd(args[0], _V30)
            let y = self.gd(args[1], _V31)
            self.put(_fp(v.ty, fcmp(y, x)))
            self.put(_fp(v.ty, fcsel(d, y, x, if op == O_FMIN { 4 } else { 12 })))
        } elif op == O_SEL {
            let cc = self.sel_cond(args[0])
            let x = self.gd(args[1], _V30)
            let y = self.gd(args[2], _V31)
            self.put(fcsel(d, x, y, cc))
        } elif op == O_VADD {
            self.put(_vp(v.ty, vfadd(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_VSUB {
            self.put(_vp(v.ty, vfsub(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_VMUL {
            self.put(_vp(v.ty, vfmul(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_VDIV {
            self.put(_vp(v.ty, vfdiv(d, self.gd(args[0], _V30), self.gd(args[1], _V31))))
        } elif op == O_VNEG {
            self.put(_vp(v.ty, vfneg(d, self.gd(args[0], _V30))))
        } elif op == O_VSQRT {
            self.put(_vp(v.ty, vfsqrt(d, self.gd(args[0], _V30))))
        } elif op == O_VMULL and v.ty == T_V4 {
            if v.imm != 0 {
                throw ValueError("tier: a float32 lane multiply by a lane other than 0")
            }
            self.put(_sp(vfmul_elem(d, self.gd(args[0], _V30), self.gd(args[1], _V31), 0)))
        } elif op == O_VMULL {
            self.put(vfmul_elem(d, self.gd(args[0], _V30), self.gd(args[1], _V31), v.imm))
        } elif op == O_VSPLAT and v.ty == T_V4 {
            self.put(0x4E040400 | self.gd(args[0], _V30) << 5 | d)
        } elif op == O_VSPLAT {
            self.put(vdup(d, self.gd(args[0], _V30)))
        } elif op == O_VLANE {
            self.put(dup_lane(d, self.gd(args[0], _V30), v.imm))
        } elif op == O_VPACK {
            let lo = self.gd(args[0], _V30)
            let hi = self.gd(args[1], _V31)
            if d == hi {
                self.put(vmov(_V31, hi))
                self.put(fmov_dd(d, lo))
                self.put(ins_hi(d, _V31))
            } else {
                if d != lo { self.put(fmov_dd(d, lo)) } else { self.put(ins_lo(d, lo)) }
                self.put(ins_hi(d, hi))
            }
        } else {
            throw ValueError(f"tier: no arm64 lowering for {f.show(v.id)}")
        }
        self.done(v.id, d)
    }

    fn gemm(self, v: Val) -> void {
        var dsts: list[int] = []
        var srcs: list[int] = []
        var tys: list[int] = []
        for (k, x) in v.args.enumerate() {
            dsts.push(k)
            srcs.push(self.src_of(x))
            tys.push(T_I64)
        }
        self.parallel(dsts, srcs, tys)
        if v.imm not in self.gemm_labels { self.gemm_labels[v.imm] = self.label() }
        self.fixes.push(_Fix(self.words.len(), 3, -1, self.gemm_labels[v.imm], 0))
        self.put(0)
        let loc = self.a.loc[v.id]
        if loc >= 0 { self.move1(loc, 0, T_I64) }
    }

    fn call(self, v: Val) -> void {
        let f = self.f
        var dsts: list[int] = []
        var srcs: list[int] = []
        var tys: list[int] = []
        var ni = 0
        var nf = 0
        var over_i = 0
        for x in v.args {
            if not is_fpr(f.vals[x].ty) { over_i += 1 }
        }
        over_i = if over_i > 8 { over_i - 8 } else { 0 }
        for x in v.args {
            let ty = f.vals[x].ty
            if is_fpr(ty) {
                if nf < 8 {
                    dsts.push(FPR + nf)
                } else {
                    dsts.push(-(20000 + (over_i + nf - 8) * 8))
                }
                nf += 1
            } else {
                if ni < 8 {
                    dsts.push(ni)
                } else {
                    dsts.push(-(20000 + (ni - 8) * 8))
                }
                ni += 1
            }
            srcs.push(self.src_of(x))
            tys.push(ty)
        }
        var order: list[int] = []
        for (k, dl) in dsts.enumerate() {
            if dl <= -20000 { order.push(k) }
        }
        for k in order { self.move1(dsts[k], srcs[k], tys[k]) }
        var rd: list[int] = []
        var rs: list[int] = []
        var rt: list[int] = []
        for (k, dl) in dsts.enumerate() {
            if dl > -20000 {
                rd.push(dl)
                rs.push(srcs[k])
                rt.push(tys[k])
            }
        }
        self.parallel(rd, rs, rt)
        self.calls.push((self.words.len(), v.imm))
        self.put(0)
        let s = self.stub(0)
        s.propagate = true
        s.flush = v.flush
        self.jump(s.label, 1, 1, 0)
        if v.ty != T_VOID {
            let loc = self.a.loc[v.id]
            if loc >= 0 {
                if is_fpr(v.ty) { self.move1(loc, FPR, v.ty) } else { self.move1(loc, 1, v.ty) }
            }
        }
    }

    fn ext_inst(self, v: Val) -> void {
        let f = self.f
        let op = v.op
        let id = v.id
        if op == O_CCALL {
            var dsts: list[int] = []
            var srcs: list[int] = []
            var tys: list[int] = []
            var ni = 0
            var nf = 0
            for x in v.args {
                let ty = f.vals[x].ty
                if is_fpr(ty) {
                    dsts.push(FPR + nf)
                    nf += 1
                } else {
                    dsts.push(ni)
                    ni += 1
                }
                srcs.push(self.src_of(x))
                tys.push(ty)
            }
            self.parallel(dsts, srcs, tys)
            self.pool.push((self.words.len(), v.imm))
            self.put(0)
            self.put(blr(_X16))
            let loc = self.a.loc[id]
            if loc >= 0 {
                if is_fpr(v.ty) { self.move1(loc, FPR, v.ty) } else { self.move1(loc, 0, v.ty) }
            }
            return
        }
        if op == O_SALLOC {
            let off = self.arrays[id]
            let pairs = (v.imm + 1) // 2
            self.sp_plus(_X16, off)
            if pairs <= 16 {
                for k in 0..pairs { self.put(stp_zero(_X16, k * 16)) }
            } else {
                self.imm_mov(_X17, pairs)
                let top = self.label()
                self.here(top)
                self.put(stp_zero_post(_X16))
                self.put(subs_ri(_X17, _X17, 1))
                self.jump(top, C_NE)
            }
            let d = self.dx(id)
            self.sp_plus(d, off)
            self.done(id, d)
            return
        }
        let d = self.dx(id)
        let x = self.gx(v.args[0], _X16)
        let w32 = v.imm == 32
        if op == O_POPCNT {
            if w32 {
                self.put(mov_w(_X16, x))
                self.put(fmov_dx(_V31, _X16))
            } else {
                self.put(fmov_dx(_V31, x))
            }
            self.put(cnt_8b(_V31, _V31))
            self.put(addv_8b(_V31, _V31))
            self.put(fmov_xd(d, _V31))
        } elif op == O_CLZ {
            self.put(if w32 { clz_w(d, x) } else { clz_x(d, x) })
        } elif op == O_CTZ {
            self.put(if w32 { rbit_w(_X16, x) } else { rbit_x(_X16, x) })
            self.put(if w32 { clz_w(d, _X16) } else { clz_x(d, _X16) })
        } elif op == O_ROR {
            let k = f.vals[v.args[1]]
            if k.op == O_CI {
                let n = k.imm & (if w32 { 31 } else { 63 })
                self.put(if w32 { ror_ri_w(d, x, n) } else { ror_ri_x(d, x, n) })
            } else {
                let y = self.gx(v.args[1], _X17)
                self.put(if w32 { rorv_w(d, x, y) } else { rorv_x(d, x, y) })
            }
        }
        self.done(id, d)
    }

    fn sp_plus(self, d: int, off: int) -> void {
        if off < 4096 {
            self.put(add_ri(d, 31, off))
        } else {
            self.imm_mov(_X17, off)
            self.put(add_sp_x(d, _X17))
        }
    }

    fn emit_pool(self) -> void {
        var slot_of: dict[int, int] = {}
        for (at, helper) in self.pool {
            if helper not in slot_of {
                slot_of[helper] = self.words.len()
                self.relocs.push(self.words.len())
                self.relocs.push(helper)
                self.put(0)
                self.put(0)
            }
            self.words[at] = ldr_lit_x(_X16, slot_of[helper] - at)
        }
        self.pool = []
    }
}

fn _log2(x: int) -> int {
    if x <= 0 or x & x - 1 != 0 { return -1 }
    var n = 0
    while 1 << n < x { n += 1 }
    return n
}

#: Machine code for one compiled unit: functions at word offsets, with external entries.
pub class Code {
    pub var words: list[int]
    pub var offsets: list[int]
    pub var entries: list[int]
    #: `(word index, helper)` pairs, flattened: 8-byte slots the loader fills with helper addresses.
    pub var relocs: list[int]

    pub fn init(self) {
        self.words = []
        self.offsets = []
        self.entries = []
        self.relocs = []
    }
}

#: The external entry for `f`: `status = entry(int64 *xs, double *ds, int64 *out)` loads the
#: register arguments (and stack ones) from the arrays, calls the body, and stores x1-x6
#: and d0-d7 to `out`.
fn _adapter(e: Emitter, f: Func, body_label: int) -> void {
    var ni = 0
    var nf = 0
    for b in f.blocks[0].insts {
        let v = f.vals[b]
        if v.op != O_ARG { continue }
        if v.imm >= 1000 { nf += 1 } else { ni += 1 }
    }
    for c in f.sig {
        if c == "f" or c == "i" or c == "b" { ni += 0 }
    }
    let over_i = if ni > 8 { ni - 8 } else { 0 }
    let over_f = if nf > 8 { nf - 8 } else { 0 }
    let stack = ((over_i + over_f) * 8 + 15) // 16 * 16
    e.put(stp_x_pre(29, 30, 31, -32))
    e.put(mov_sp(29, 31))
    e.put(str_x(19, 31, 16))
    e.put(mov_rr(19, 2))
    if stack > 0 { e.put(sub_ri(31, 31, stack)) }
    for k in 0..over_i {
        e.put(ldr_x(_X16, 0, (8 + k) * 8))
        e.put(str_x(_X16, 31, k * 8))
    }
    for k in 0..over_f {
        e.put(ldr_x(_X16, 1, (8 + k) * 8))
        e.put(str_x(_X16, 31, (over_i + k) * 8))
    }
    for k in 0..(if nf < 8 { nf } else { 8 }) { e.put(ldr_d(k, 1, k * 8)) }
    e.put(mov_rr(_X16, 0))
    for k in 0..(if ni < 8 { ni } else { 8 }) { e.put(ldr_x(k, _X16, k * 8)) }
    e.fixes.push(_Fix(e.words.len(), 3, -1, body_label, 0))
    e.put(0)
    if stack > 0 { e.put(add_ri(31, 31, stack)) }
    for k in 0..6 { e.put(str_x(1 + k, 19, k * 8)) }
    for k in 0..8 { e.put(str_d(k, 19, 64 + k * 8)) }
    e.put(ldr_x(19, 31, 16))
    e.put(ldp_x_post(29, 30, 31, 32))
    e.put(ret())
}

#: Lower every function of a unit to one block of position-independent code. `exported`
#: marks the functions that get an external entry.
pub fn lower_unit(fns: list[Func], exported: list[bool]) -> Code {
    let e = Emitter()
    let code = Code()
    var body_labels: list[int] = []
    for _f in fns { body_labels.push(e.label()) }
    for (k, f) in fns.enumerate() {
        if exported[k] {
            code.entries.push(e.words.len())
            _adapter(e, f, body_labels[k])
        } else {
            code.entries.push(-1)
        }
    }
    for (k, f) in fns.enumerate() {
        prepare(f)
        let order = layout(f)
        let al = allocate(f, order)
        code.offsets.push(e.words.len())
        e.function(f, al, body_labels[k])
    }
    for (imm, lbl) in e.gemm_labels.items() {
        e.here(lbl)
        for w in gemm_kernel(imm) { e.put(w) }
    }
    for fx in e.fixes {
        if fx.kind == 3 {
            let off = e.labels[fx.target] - fx.at
            e.words[fx.at] = bl(off) & 0xFFFFFFFF
        }
    }
    var rest: list[_Fix] = []
    for fx in e.fixes {
        if fx.kind != 3 { rest.push(fx) }
    }
    e.fixes = rest
    e.resolve()
    for (at, callee) in e.calls {
        let off = e.labels[body_labels[callee]] - at
        e.words[at] = bl(off) & 0xFFFFFFFF
    }
    code.words = e.words
    code.relocs = e.relocs
    return code
}
