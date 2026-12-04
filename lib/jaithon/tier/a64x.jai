#: More arm64 encodings for the typed tier: literal loads and indirect calls for C helpers,
#: bit counting and rotates, and zeroing stores for stack lists.

#: ldr xt, <pc + off_words * 4>.
pub fn ldr_lit_x(rt: int, off_words: int) -> int {
    return 0x58000000 | (off_words & 0x7FFFF) << 5 | rt
}

pub fn blr(rn: int) -> int { return 0xD63F0000 | rn << 5 }

pub fn clz_x(rd: int, rn: int) -> int { return 0xDAC01000 | rn << 5 | rd }

pub fn clz_w(rd: int, rn: int) -> int { return 0x5AC01000 | rn << 5 | rd }

pub fn rbit_x(rd: int, rn: int) -> int { return 0xDAC00000 | rn << 5 | rd }

pub fn rbit_w(rd: int, rn: int) -> int { return 0x5AC00000 | rn << 5 | rd }

pub fn rorv_x(rd: int, rn: int, rm: int) -> int { return 0x9AC02C00 | rm << 16 | rn << 5 | rd }

pub fn rorv_w(rd: int, rn: int, rm: int) -> int { return 0x1AC02C00 | rm << 16 | rn << 5 | rd }

#: ror xd, xn, #imm (extr xd, xn, xn, #imm).
pub fn ror_ri_x(rd: int, rn: int, imm: int) -> int {
    return 0x93C00000 | rn << 16 | imm << 10 | rn << 5 | rd
}

#: ror wd, wn, #imm (extr wd, wn, wn, #imm).
pub fn ror_ri_w(rd: int, rn: int, imm: int) -> int {
    return 0x13800000 | rn << 16 | imm << 10 | rn << 5 | rd
}

#: mov wd, wn: the low 32 bits, zero-extended.
pub fn mov_w(rd: int, rn: int) -> int { return 0x2A0003E0 | rn << 16 | rd }

#: cnt vd.8b, vn.8b.
pub fn cnt_8b(rd: int, rn: int) -> int { return 0x0E205800 | rn << 5 | rd }

#: addv bd, vn.8b.
pub fn addv_8b(rd: int, rn: int) -> int { return 0x0E31B800 | rn << 5 | rd }

#: stp xzr, xzr, [xn, #off] with a signed offset in bytes, a multiple of 16.
pub fn stp_zero(rn: int, off: int) -> int {
    return 0xA9000000 | (off // 8 & 0x7F) << 15 | 31 << 10 | rn << 5 | 31
}

#: stp xzr, xzr, [xn], #16.
pub fn stp_zero_post(rn: int) -> int { return 0xA8800000 | 2 << 15 | 31 << 10 | rn << 5 | 31 }

#: add xd, sp, xm.
pub fn add_sp_x(rd: int, rm: int) -> int { return 0x8B206000 | rm << 16 | 31 << 5 | rd }
