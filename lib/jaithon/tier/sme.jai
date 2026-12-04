#: The matrix-multiply kernels the tier calls for recognised `@fast_math` loop nests:
#: SME (C (+)= A * B over ZA tiles with FMOPA) for large ones, NEON FMLA for small ones.
from .a64 import add_rr, sub_rr, add_ri, sub_ri, cmp_rr, cmp_ri, madd, mov_rr, mov_sp, movz, csel
from .a64 import mul_rr, lsl_ri, stp_x_pre, ldp_x_post, stp_x, ldp_x, stp_d, ldp_d, str_x, b, b_cond
from .a64 import cbz, cbnz, ret, smstart, smstop, sme_zero, fmopa, sve_ld1_vl, sve_st1_vl, za_ld1
from .a64 import za_st1, mova_zt, ptrue, whilelt, sve_cnt, rdsvl, addvl, sve_fadd, sve_fsub
from .a64 import mrs_tpidr2, and_ri, logical_imm, ldr_q, str_q, ldr_d, str_d, ldr_x, vzero
from .a64 import movi_d0, vfadd, vfsub, fadd, fsub, fmadd, fmla_elem

#: Store modes, in bits 1-3 of the gemm op's immediate (bit 0 selects f32).
#: SET: C = A*B. ACC: C += A*B one fused step per k. ACCS: C -= A*B likewise.
#: ADD: C = C + (A*B). SUB: C = C - (A*B), the sum formed first.
pub const G_SET: int = 0
pub const G_ACC: int = 1
pub const G_ACCS: int = 2
pub const G_ADD: int = 3
pub const G_SUB: int = 4

#: Depth of one K block: the packed panels hold this many k values.
pub const G_KC: int = 256

#: Immediate bit selecting the NEON kernel (f64 only, for products below the SME crossover).
pub const G_NEON: int = 16

#: The NEON kernel packs a transposed B on the stack: callers keep N * K at most this.
pub const G_NEON_PACK: int = 4096

let _LT: int = 11
let _GT: int = 12
let _NE: int = 1

class _Asm {
    pub var words: list[int]
    pub var labels: dict[int, int]
    pub var fixes: list[tuple[int, int, int, int]]
    pub var next: int

    pub fn init(self) {
        self.words = []
        self.labels = {}
        self.fixes = []
        self.next = 0
    }

    pub fn put(self, w: int) -> void { self.words.push(w) }

    pub fn label(self) -> int {
        self.next += 1
        return self.next
    }

    pub fn here(self, l: int) -> void { self.labels[l] = self.words.len() }

    #: kind 0: b (cond -1) or b.cond; kind 1: cbz (cond 0) or cbnz on `reg`.
    pub fn jump(self, l: int, cond: int = -1, kind: int = 0, reg: int = 0) -> void {
        self.fixes.push((self.words.len(), l, kind << 8 | cond + 1, reg))
        self.put(0)
    }

    pub fn finish(self) -> list[int] {
        for (at, l, how, reg) in self.fixes {
            let off = self.labels[l] - at
            let kind = how >> 8
            let cond = (how & 255) - 1
            var w = 0
            if kind == 0 {
                w = if cond < 0 { b(off) } else { b_cond(cond, off) }
            } else {
                w = if cond == 0 { cbz(reg, off) } else { cbnz(reg, off) }
            }
            self.words[at] = w & 0xFFFFFFFF
        }
        return self.words
    }
}

#: Register roles once the arguments are in place (strides in bytes after the prologue).
let _PA: int = 0
let _ASI: int = 1
let _ASK: int = 2
let _PB: int = 3
let _BSK: int = 4
let _BSJ: int = 5
let _PC: int = 6
let _CSI: int = 7
let _M: int = 8
let _N: int = 9
let _K: int = 10
let _SL: int = 12
let _VL: int = 19
let _VL2: int = 20
let _NR: int = 21
let _ABUF: int = 22
let _BBUF: int = 23
let _KC: int = 24
let _KB: int = 25
let _I0: int = 26
let _ROWS: int = 27
let _J0: int = 28
let _T: int = 30

fn _imm(a: _Asm, rd: int, value: int) -> void { a.put(movz(rd, value, 0)) }

fn _min(a: _Asm, rd: int, rn: int, rm: int) -> void {
    a.put(cmp_rr(rn, rm))
    a.put(csel(rd, rn, rm, _LT))
}

#: rd = g * vl for g in 0..4 (vl, 2vl and 3vl live in registers or are one add away).
fn _gvl(a: _Asm, rd: int, g: int) -> void {
    if g == 0 { a.put(movz(rd, 0, 0)) }
    if g == 1 { a.put(mov_rr(rd, _VL)) }
    if g == 2 { a.put(mov_rr(rd, _VL2)) }
    if g == 3 { a.put(add_rr(rd, _VL, _VL2)) }
}

#: The register holding t * vl elements, for ZA slice addressing (3vl is in x30 then).
fn _off(t: int) -> int {
    if t == 0 { return 31 }
    if t == 1 { return _VL }
    if t == 2 { return _VL2 }
    return _T
}

#: Pack `rows` rows of `kb` elements (row stride `rs` bytes, rows from x11) into `dst` as
#: k-major panels `width` bytes wide, transposing vl x vl blocks through ZA0; rows past
#: `rows` are zero. Clobbers x12-x17 and x30.
fn _pack(
    a: _Asm,
    f32: bool,
    sh: int,
    rs: int,
    rows: int,
    groups: int,
    dst: int,
    width: int
) -> void {
    let zero0 = if f32 { 0x11 } else { 0x01 }
    a.put(movz(13, 0, 0))
    let lk = a.label()
    a.here(lk)
    a.put(whilelt(6, 13, _KB, f32))
    for g in 0..groups {
        a.put(sme_zero(zero0))
        _gvl(a, 15, g)
        a.put(sub_rr(_T, rows, 15))
        _min(a, _T, _T, _VL)
        a.put(madd(14, 15, rs, 11))
        a.put(add_rr(14, 14, 13, sh))
        a.put(movz(_SL, 0, 0))
        let skip = a.label()
        a.put(cmp_ri(_T, 1))
        a.jump(skip, _LT)
        let lr = a.label()
        a.here(lr)
        a.put(za_ld1(0, false, _SL, 0, 6, 14, 31, f32))
        a.put(add_rr(14, 14, rs))
        a.put(add_ri(_SL, _SL, 1))
        a.put(cmp_rr(_SL, _T))
        a.jump(lr, _LT)
        a.here(skip)
        a.put(madd(15, 13, width, dst))
        if g > 0 { a.put(addvl(15, 15, g)) }
        a.put(sub_rr(_T, _KB, 13))
        _min(a, _T, _T, _VL)
        a.put(movz(_SL, 0, 0))
        let lc = a.label()
        a.here(lc)
        a.put(za_st1(0, true, _SL, 0, 7, 15, 31, f32))
        a.put(add_rr(15, 15, width))
        a.put(add_ri(_SL, _SL, 1))
        a.put(cmp_rr(_SL, _T))
        a.jump(lc, _LT)
    }
    a.put(add_rr(13, 13, _VL))
    a.put(cmp_rr(13, _KB))
    a.jump(lk, _LT)
}

#: One row of the C block at x11 (slice w12 of row group h): load it into the tiles
#: (`load`), or store the tiles back as the mode says.
fn _row(a: _Asm, h: int, load: bool, nt: int, f32: bool, mode: int) -> void {
    for t in 0..nt {
        let tile = h * nt + t
        if load {
            a.put(za_ld1(tile, false, _SL, 0, t, 11, _off(t), f32))
        } elif mode == G_ADD or mode == G_SUB {
            a.put(mova_zt(16, 7, tile, false, _SL, 0, f32))
            a.put(sve_ld1_vl(17, t, 11, t, f32))
            a.put(if mode == G_ADD { sve_fadd(17, 17, 16, f32) } else { sve_fsub(17, 17, 16, f32) })
            a.put(sve_st1_vl(17, t, 11, t, f32))
        } else {
            a.put(za_st1(tile, false, _SL, 0, t, 11, _off(t), f32))
        }
    }
}

#: Walk the valid rows of the current C block (x11 at its first row) with `_row`; x16 holds
#: the row count of the group.
fn _rows(a: _Asm, load: bool, nt: int, f32: bool, mode: int) -> void {
    for h in 0..2 {
        if h == 0 { a.put(mov_rr(16, _ROWS)) } else { a.put(sub_rr(16, _ROWS, _VL)) }
        _min(a, 16, 16, _VL)
        let skip = a.label()
        a.put(cmp_ri(16, 1))
        a.jump(skip, _LT)
        a.put(movz(_SL, 0, 0))
        let l = a.label()
        a.here(l)
        _row(a, h, load, nt, f32, mode)
        a.put(add_rr(11, 11, _CSI))
        a.put(add_ri(_SL, _SL, 1))
        a.put(cmp_rr(_SL, 16))
        a.jump(l, _LT)
        a.here(skip)
    }
}

#: Move the arguments into their working registers (offsets folded into the pointers) and
#: branch to `decline` when C overlaps A or B, or (`za`) when a caller holds ZA lazily.
fn _prelude(a: _Asm, sh: int, decline: int, za: bool) -> void {
    a.put(add_rr(0, 0, 1, sh))
    a.put(mov_rr(1, 2))
    a.put(mov_rr(2, 3))
    a.put(add_rr(3, 4, 5, sh))
    a.put(mov_rr(4, 6))
    a.put(mov_rr(5, 7))
    a.put(add_rr(6, 8, 9, sh))
    a.put(mov_rr(7, 10))
    a.put(mov_rr(8, 11))
    a.put(mov_rr(9, 12))
    a.put(mov_rr(10, 13))
    if za {
        a.put(mrs_tpidr2(16))
        a.jump(decline, 1, 1, 16)
    }
    a.put(sub_ri(16, _M, 1))
    a.put(madd(11, 16, _CSI, _N))
    a.put(add_rr(11, _PC, 11, sh))
    a.put(sub_ri(17, _K, 1))
    a.put(mul_rr(13, 16, _ASI))
    a.put(madd(13, 17, _ASK, 13))
    a.put(add_ri(13, 13, 1))
    a.put(add_rr(13, _PA, 13, sh))
    let a_ok = a.label()
    a.put(cmp_rr(_PC, 13))
    a.jump(a_ok, 2)
    a.put(cmp_rr(_PA, 11))
    a.jump(decline, 3)
    a.here(a_ok)
    a.put(sub_ri(16, _N, 1))
    a.put(mul_rr(13, 17, _BSK))
    a.put(madd(13, 16, _BSJ, 13))
    a.put(add_ri(13, 13, 1))
    a.put(add_rr(13, _PB, 13, sh))
    let b_ok = a.label()
    a.put(cmp_rr(_PC, 13))
    a.jump(b_ok, 2)
    a.put(cmp_rr(_PB, 11))
    a.jump(decline, 3)
    a.here(b_ok)
}

#: Words of the kernel for `imm` (bit 0 f32, bits 1-3 the store mode, `G_NEON`). Called with
#: x0 A, x1 A offset, x2 A row stride, x3 A k stride, x4 B, x5 B offset, x6 B k stride,
#: x7 B column stride, x8 C, x9 C offset, x10 C row stride, x11 M, x12 N, x13 K (strides and
#: offsets in elements, C columns contiguous, one of each A and B stride pair 1). Returns 0
#: in x0, or 1 without touching memory when C overlaps A or B or a caller has ZA saved.
#: Preserves x19-x29 and d8-d15; streaming mode is on only between its smstart and smstop.
pub fn gemm_kernel(imm: int) -> list[int] {
    if imm & G_NEON != 0 { return _neon_kernel(imm >> 1 & 7) }
    let f32 = imm & 1 == 1
    let mode = imm >> 1 & 7
    let sh = if f32 { 2 } else { 3 }
    let w = 1 << sh
    let nt = if f32 { 2 } else { 4 }
    let a = _Asm()
    a.put(stp_x_pre(29, 30, 31, -16))
    a.put(mov_sp(29, 31))
    a.put(sub_ri(31, 31, 144))
    for k in 0..5 { a.put(stp_x(19 + 2 * k, 20 + 2 * k, 31, 16 * k)) }
    for k in 0..4 { a.put(stp_d(8 + 2 * k, 9 + 2 * k, 31, 80 + 16 * k)) }
    let decline = a.label()
    _prelude(a, sh, decline, true)
    for r in [_ASI, _ASK, _BSK, _BSJ, _CSI] { a.put(lsl_ri(r, r, sh)) }
    a.put(smstart())
    a.put(sve_cnt(_VL, f32))
    a.put(add_rr(_VL2, _VL, _VL))
    if nt == 4 { a.put(add_rr(_NR, _VL2, _VL2)) } else { a.put(mov_rr(_NR, _VL2)) }
    _imm(a, 17, G_KC)
    _min(a, 17, _K, 17)
    a.put(rdsvl(16, 2 + nt))
    a.put(mul_rr(16, 16, 17))
    a.put(add_ri(16, 16, 4095))
    a.put(add_ri(16, 16, 256))
    a.put(and_ri(16, 16, logical_imm(-4096)))
    let probe = a.label()
    a.here(probe)
    a.put(0xD1400000 | 1 << 10 | 31 << 5 | 31)
    a.put(str_x(31, 31, 0))
    a.put(0xF1400000 | 1 << 10 | 16 << 5 | 16)
    a.jump(probe, _GT)
    a.put(mov_sp(_ABUF, 31))
    a.put(and_ri(_ABUF, _ABUF, logical_imm(-256)))
    a.put(mov_sp(31, _ABUF))
    a.put(rdsvl(16, 2))
    a.put(mul_rr(16, 16, 17))
    a.put(add_rr(_BBUF, _ABUF, 16))
    a.put(ptrue(7, f32))
    a.put(movz(_KC, 0, 0))
    let lkc = a.label()
    a.here(lkc)
    a.put(sub_rr(16, _K, _KC))
    _imm(a, 17, G_KC)
    _min(a, _KB, 16, 17)
    a.put(movz(_I0, 0, 0))
    let li = a.label()
    a.here(li)
    a.put(sub_rr(_ROWS, _M, _I0))
    _min(a, _ROWS, _ROWS, _VL2)
    a.put(whilelt(4, _I0, _M, f32))
    a.put(add_rr(16, _I0, _VL))
    a.put(whilelt(5, 16, _M, f32))
    let a_pack = a.label()
    let a_done = a.label()
    a.put(cmp_ri(_ASI, w))
    a.jump(a_pack, _NE)
    a.put(add_rr(17, _PA, _I0, sh))
    a.put(madd(17, _KC, _ASK, 17))
    a.put(mov_rr(14, _ASK))
    a.jump(a_done)
    a.here(a_pack)
    a.put(madd(11, _I0, _ASI, _PA))
    a.put(add_rr(11, 11, _KC, sh))
    a.put(rdsvl(17, 2))
    _pack(a, f32, sh, _ASI, _ROWS, 2, _ABUF, 17)
    a.put(mov_rr(17, _ABUF))
    a.put(rdsvl(14, 2))
    a.here(a_done)
    a.put(movz(_J0, 0, 0))
    let lj = a.label()
    a.here(lj)
    for t in 0..nt {
        if t == 0 {
            a.put(whilelt(0, _J0, _N, f32))
        } else {
            _gvl(a, 16, t)
            a.put(add_rr(16, 16, _J0))
            a.put(whilelt(t, 16, _N, f32))
        }
    }
    let b_pack = a.label()
    let b_done = a.label()
    a.put(cmp_ri(_BSJ, w))
    a.jump(b_pack, _NE)
    a.put(add_rr(13, _PB, _J0, sh))
    a.put(madd(13, _KC, _BSK, 13))
    a.put(mov_rr(15, _BSK))
    a.jump(b_done)
    a.here(b_pack)
    a.put(sub_rr(16, _N, _J0))
    _min(a, 16, 16, _NR)
    a.put(madd(11, _J0, _BSJ, _PB))
    a.put(add_rr(11, 11, _KC, sh))
    a.put(sub_ri(31, 31, 16))
    a.put(stp_x(17, 14, 31, 0))
    a.put(rdsvl(17, nt))
    _pack(a, f32, sh, _BSJ, 16, nt, _BBUF, 17)
    a.put(ldp_x(17, 14, 31, 0))
    a.put(add_ri(31, 31, 16))
    a.put(mov_rr(13, _BBUF))
    a.put(rdsvl(15, nt))
    a.here(b_done)
    a.put(sme_zero(0xFF))
    a.put(add_rr(_T, _VL, _VL2))
    a.put(madd(11, _I0, _CSI, _PC))
    a.put(add_rr(11, 11, _J0, sh))
    _rows(a, true, nt, f32, mode)
    if mode != G_ACC and mode != G_ACCS {
        let keep = a.label()
        if mode == G_SET { a.jump(keep, 1, 1, _KC) }
        a.put(sme_zero(0xFF))
        a.here(keep)
    }
    a.put(mov_rr(11, 17))
    a.put(mov_rr(16, _KB))
    let lk = a.label()
    a.here(lk)
    a.put(sve_ld1_vl(0, 4, 11, 0, f32))
    a.put(sve_ld1_vl(1, 5, 11, 1, f32))
    for t in 0..nt { a.put(sve_ld1_vl(2 + t, t, 13, t, f32)) }
    for h in 0..2 {
        for t in 0..nt { a.put(fmopa(h * nt + t, 7, 7, h, 2 + t, f32, mode == G_ACCS)) }
    }
    a.put(add_rr(11, 11, 14))
    a.put(add_rr(13, 13, 15))
    a.put(0xF1000000 | 1 << 10 | 16 << 5 | 16)
    a.jump(lk, _NE)
    a.put(madd(11, _I0, _CSI, _PC))
    a.put(add_rr(11, 11, _J0, sh))
    _rows(a, false, nt, f32, mode)
    a.put(add_rr(_J0, _J0, _NR))
    a.put(cmp_rr(_J0, _N))
    a.jump(lj, _LT)
    a.put(add_rr(_I0, _I0, _VL2))
    a.put(cmp_rr(_I0, _M))
    a.jump(li, _LT)
    _imm(a, 16, G_KC)
    a.put(add_rr(_KC, _KC, 16))
    a.put(cmp_rr(_KC, _K))
    a.jump(lkc, _LT)
    a.put(smstop())
    a.put(movz(0, 0, 0))
    let out = a.label()
    a.jump(out)
    a.here(decline)
    a.put(movz(0, 1, 0))
    a.here(out)
    a.put(sub_ri(31, 29, 144))
    for k in 0..5 { a.put(ldp_x(19 + 2 * k, 20 + 2 * k, 31, 16 * k)) }
    for k in 0..4 { a.put(ldp_d(8 + 2 * k, 9 + 2 * k, 31, 80 + 16 * k)) }
    a.put(add_ri(31, 31, 144))
    a.put(ldp_x_post(29, 30, 31, 16))
    a.put(ret())
    return a.finish()
}

#: One register block of the NEON kernel: `rb` rows (1 or 4) by `cv` column pairs (4 or 1),
#: or one column when `cv` is 0, at row x11 and column x12. A rows walk x19-x22, B walks x23.
fn _neon_block(a: _Asm, rb: int, cv: int, mode: int) -> void {
    let cols = if cv == 0 { 1 } else { cv }
    a.put(madd(16, 11, _CSI, _PC))
    a.put(add_rr(16, 16, 12, 3))
    for r in 0..rb {
        for t in 0..cols {
            let acc = 16 + r * cols + t
            if mode == G_ACC or mode == G_ACCS {
                a.put(if cv == 0 { ldr_d(acc, 16, 0) } else { ldr_q(acc, 16, 16 * t) })
            } else {
                a.put(if cv == 0 { movi_d0(acc) } else { vzero(acc) })
            }
        }
        if r + 1 < rb { a.put(add_rr(16, 16, _CSI)) }
    }
    a.put(madd(19, 11, _ASI, _PA))
    for r in 1..rb { a.put(add_rr(19 + r, 18 + r, _ASI)) }
    a.put(add_rr(23, _PB, 12, 3))
    a.put(mov_rr(24, _K))
    let lk = a.label()
    a.here(lk)
    for t in 0..cols { a.put(if cv == 0 { ldr_d(0, 23, 0) } else { ldr_q(t, 23, 16 * t) }) }
    for r in 0..rb {
        a.put(ldr_d(4 + r, 19 + r, 0))
        a.put(add_rr(19 + r, 19 + r, _ASK))
    }
    for r in 0..rb {
        for t in 0..cols {
            let acc = 16 + r * cols + t
            if cv == 0 {
                a.put(fmadd(acc, 4 + r, 0, acc, if mode == G_ACCS { 1 } else { 0 }))
            } else {
                a.put(fmla_elem(acc, t, 4 + r, 0, mode == G_ACCS))
            }
        }
    }
    a.put(add_rr(23, 23, _BSK))
    a.put(0xF1000000 | 1 << 10 | 24 << 5 | 24)
    a.jump(lk, _NE)
    a.put(madd(16, 11, _CSI, _PC))
    a.put(add_rr(16, 16, 12, 3))
    for r in 0..rb {
        for t in 0..cols {
            let acc = 16 + r * cols + t
            if mode == G_ADD or mode == G_SUB {
                if cv == 0 {
                    a.put(ldr_d(0, 16, 0))
                    a.put(if mode == G_ADD { fadd(0, 0, acc) } else { fsub(0, 0, acc) })
                    a.put(str_d(0, 16, 0))
                } else {
                    a.put(ldr_q(0, 16, 16 * t))
                    a.put(if mode == G_ADD { vfadd(0, 0, acc) } else { vfsub(0, 0, acc) })
                    a.put(str_q(0, 16, 16 * t))
                }
            } else {
                a.put(if cv == 0 { str_d(acc, 16, 0) } else { str_q(acc, 16, 16 * t) })
            }
        }
        if r + 1 < rb { a.put(add_rr(16, 16, _CSI)) }
    }
}

#: The columns of one row block: 8 at a time, then pairs, then a last odd column.
fn _neon_cols(a: _Asm, rb: int, mode: int) -> void {
    a.put(movz(12, 0, 0))
    let lj = a.label()
    let done = a.label()
    a.here(lj)
    a.put(sub_rr(16, _N, 12))
    let pair = a.label()
    let one = a.label()
    let next = a.label()
    a.put(cmp_ri(16, 8))
    a.jump(pair, _LT)
    _neon_block(a, rb, 4, mode)
    a.put(add_ri(12, 12, 8))
    a.jump(next)
    a.here(pair)
    a.put(cmp_ri(16, 2))
    a.jump(one, _LT)
    _neon_block(a, rb, 1, mode)
    a.put(add_ri(12, 12, 2))
    a.jump(next)
    a.here(one)
    _neon_block(a, rb, 0, mode)
    a.put(add_ri(12, 12, 1))
    a.here(next)
    a.put(cmp_rr(12, _N))
    a.jump(lj, _LT)
    a.here(done)
}

#: The NEON kernel for f64: same arguments and result as the SME one, no streaming mode.
#: Transposed B (column stride not 1) is first copied to the stack in k-major order.
fn _neon_kernel(mode: int) -> list[int] {
    let a = _Asm()
    a.put(stp_x_pre(29, 30, 31, -16))
    a.put(mov_sp(29, 31))
    a.put(sub_ri(31, 31, 48))
    for k in 0..3 { a.put(stp_x(19 + 2 * k, 20 + 2 * k, 31, 16 * k)) }
    let decline = a.label()
    _prelude(a, 3, decline, false)
    for r in [_ASI, _ASK, _BSK, _BSJ, _CSI] { a.put(lsl_ri(r, r, 3)) }
    let direct = a.label()
    a.put(cmp_ri(_BSJ, 8))
    a.jump(direct, 0)
    a.put(mul_rr(16, _K, _N))
    a.put(lsl_ri(16, 16, 3))
    a.put(add_ri(16, 16, 4095))
    a.put(and_ri(16, 16, logical_imm(-4096)))
    let probe = a.label()
    a.here(probe)
    a.put(0xD1400000 | 1 << 10 | 31 << 5 | 31)
    a.put(str_x(31, 31, 0))
    a.put(0xF1400000 | 1 << 10 | 16 << 5 | 16)
    a.jump(probe, _GT)
    a.put(mov_sp(17, 31))
    a.put(lsl_ri(15, _N, 3))
    a.put(movz(11, 0, 0))
    let lj = a.label()
    a.here(lj)
    a.put(madd(13, 11, _BSJ, _PB))
    a.put(add_rr(14, 17, 11, 3))
    a.put(mov_rr(12, _K))
    let lk = a.label()
    a.here(lk)
    a.put(ldr_x(16, 13, 0))
    a.put(str_x(16, 14, 0))
    a.put(add_rr(13, 13, _BSK))
    a.put(add_rr(14, 14, 15))
    a.put(0xF1000000 | 1 << 10 | 12 << 5 | 12)
    a.jump(lk, _NE)
    a.put(add_ri(11, 11, 1))
    a.put(cmp_rr(11, _N))
    a.jump(lj, _LT)
    a.put(mov_rr(_PB, 17))
    a.put(mov_rr(_BSK, 15))
    a.put(movz(_BSJ, 8, 0))
    a.here(direct)
    a.put(movz(11, 0, 0))
    let li = a.label()
    let rows1 = a.label()
    let next = a.label()
    a.here(li)
    a.put(sub_rr(16, _M, 11))
    a.put(cmp_ri(16, 4))
    a.jump(rows1, _LT)
    _neon_cols(a, 4, mode)
    a.put(add_ri(11, 11, 4))
    a.jump(next)
    a.here(rows1)
    _neon_cols(a, 1, mode)
    a.put(add_ri(11, 11, 1))
    a.here(next)
    a.put(cmp_rr(11, _M))
    a.jump(li, _LT)
    a.put(movz(0, 0, 0))
    let out = a.label()
    a.jump(out)
    a.here(decline)
    a.put(movz(0, 1, 0))
    a.here(out)
    a.put(sub_ri(31, 29, 48))
    for k in 0..3 { a.put(ldp_x(19 + 2 * k, 20 + 2 * k, 31, 16 * k)) }
    a.put(add_ri(31, 31, 48))
    a.put(ldp_x_post(29, 30, 31, 16))
    a.put(ret())
    return a.finish()
}
