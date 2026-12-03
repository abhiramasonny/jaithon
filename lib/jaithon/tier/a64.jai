#: arm64 instruction encoders for the typed tier: each returns one 32-bit word.
#: Registers are numbers 0-31; 31 is xzr or sp depending on the instruction.
pub fn add_rr(rd: int, rn: int, rm: int, lsl: int = 0) -> int {
    return 0x8B000000 | rm << 16 | lsl << 10 | rn << 5 | rd
}

pub fn sub_rr(rd: int, rn: int, rm: int) -> int { return 0xCB000000 | rm << 16 | rn << 5 | rd }

pub fn add_ri(rd: int, rn: int, imm: int) -> int { return 0x91000000 | imm << 10 | rn << 5 | rd }

pub fn sub_ri(rd: int, rn: int, imm: int) -> int { return 0xD1000000 | imm << 10 | rn << 5 | rd }

pub fn cmp_rr(rn: int, rm: int) -> int { return 0xEB00001F | rm << 16 | rn << 5 }

pub fn cmp_ri(rn: int, imm: int) -> int { return 0xF100001F | imm << 10 | rn << 5 }

pub fn cmn_ri(rn: int, imm: int) -> int { return 0xB100001F | imm << 10 | rn << 5 }

pub fn mul_rr(rd: int, rn: int, rm: int) -> int { return 0x9B007C00 | rm << 16 | rn << 5 | rd }

pub fn lsl_ri(rd: int, rn: int, sh: int) -> int {
    return 0xD3400000 | (64 - sh & 63) << 16 | 63 - sh << 10 | rn << 5 | rd
}

pub fn and_rr(rd: int, rn: int, rm: int) -> int { return 0x8A000000 | rm << 16 | rn << 5 | rd }

pub fn orr_rr(rd: int, rn: int, rm: int) -> int { return 0xAA000000 | rm << 16 | rn << 5 | rd }

pub fn eor_rr(rd: int, rn: int, rm: int) -> int { return 0xCA000000 | rm << 16 | rn << 5 | rd }

#: AND with a low mask of `ones` set bits.
pub fn and_low_mask(rd: int, rn: int, ones: int) -> int {
    return 0x92400000 | ones - 1 << 10 | rn << 5 | rd
}

pub fn mov_rr(rd: int, rm: int) -> int { return 0xAA0003E0 | rm << 16 | rd }

pub fn neg_r(rd: int, rm: int) -> int { return 0xCB0003E0 | rm << 16 | rd }

pub fn movz(rd: int, imm16: int, hw: int) -> int { return 0xD2800000 | hw << 21 | imm16 << 5 | rd }

pub fn movk(rd: int, imm16: int, hw: int) -> int { return 0xF2800000 | hw << 21 | imm16 << 5 | rd }

pub fn movn(rd: int, imm16: int, hw: int) -> int { return 0x92800000 | hw << 21 | imm16 << 5 | rd }

#: The shortest movz/movn/movk sequence that puts the 64-bit `value` in `rd`.
pub fn mov_imm(rd: int, value: int) -> list[int] {
    var chunks: list[int] = []
    for k in 0..4 { chunks.push(value >> 16 * k & 0xFFFF) }
    var ones = 0
    var zeros = 0
    for c in chunks {
        if c == 0xFFFF { ones += 1 }
        if c == 0 { zeros += 1 }
    }
    var out: list[int] = []
    if ones > zeros {
        var first = true
        for k in 0..4 {
            if chunks[k] == 0xFFFF and not (k == 3 and first) { continue }
            if first {
                out.push(movn(rd, ~chunks[k] & 0xFFFF, k))
                first = false
            } else {
                out.push(movk(rd, chunks[k], k))
            }
        }
        if first { out.push(movn(rd, 0, 0)) }
        return out
    }
    var first = true
    for k in 0..4 {
        if chunks[k] == 0 { continue }
        if first {
            out.push(movz(rd, chunks[k], k))
            first = false
        } else {
            out.push(movk(rd, chunks[k], k))
        }
    }
    if first { out.push(movz(rd, 0, 0)) }
    return out
}

pub fn scvtf(rd: int, rn: int) -> int { return 0x9E620000 | rn << 5 | rd }

pub fn fadd(rd: int, rn: int, rm: int) -> int { return 0x1E602800 | rm << 16 | rn << 5 | rd }

pub fn fsub(rd: int, rn: int, rm: int) -> int { return 0x1E603800 | rm << 16 | rn << 5 | rd }

pub fn fmul(rd: int, rn: int, rm: int) -> int { return 0x1E600800 | rm << 16 | rn << 5 | rd }

pub fn fdiv(rd: int, rn: int, rm: int) -> int { return 0x1E601800 | rm << 16 | rn << 5 | rd }

pub fn fneg(rd: int, rn: int) -> int { return 0x1E614000 | rn << 5 | rd }

pub fn fmov_dd(rd: int, rn: int) -> int { return 0x1E604000 | rn << 5 | rd }

pub fn fmov_dx(rd: int, rn: int) -> int { return 0x9E670000 | rn << 5 | rd }

pub fn fmov_xd(rd: int, rn: int) -> int { return 0x9E660000 | rn << 5 | rd }

pub fn movi_d0(rd: int) -> int { return 0x2F00E400 | rd }

pub fn fcmp(rn: int, rm: int) -> int { return 0x1E602000 | rm << 16 | rn << 5 }

#: ldr/str of a d register at a byte offset, scaled when it can be, unscaled otherwise.
pub fn ldr_d(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xFD400000 | off // 8 << 10 | rn << 5 | rt
    }
    return 0xFC400000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn str_d(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xFD000000 | off // 8 << 10 | rn << 5 | rt
    }
    return 0xFC000000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn ldr_q(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 16 == 0 and off < 65536 {
        return 0x3DC00000 | off // 16 << 10 | rn << 5 | rt
    }
    return 0x3CC00000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn str_q(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 16 == 0 and off < 65536 {
        return 0x3D800000 | off // 16 << 10 | rn << 5 | rt
    }
    return 0x3C800000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn ldr_x(rt: int, rn: int, off: int) -> int {
    return 0xF9400000 | off // 8 << 10 | rn << 5 | rt
}

pub fn str_x(rt: int, rn: int, off: int) -> int {
    return 0xF9000000 | off // 8 << 10 | rn << 5 | rt
}

pub fn b(off_words: int) -> int { return 0x14000000 | off_words & 0x3FFFFFF }

pub fn b_cond(cond: int, off_words: int) -> int {
    return 0x54000000 | (off_words & 0x7FFFF) << 5 | cond
}

pub fn ret() -> int { return 0xD65F03C0 }

pub fn vfadd(rd: int, rn: int, rm: int) -> int { return 0x4E60D400 | rm << 16 | rn << 5 | rd }

pub fn vfsub(rd: int, rn: int, rm: int) -> int { return 0x4EE0D400 | rm << 16 | rn << 5 | rd }

pub fn vfmul(rd: int, rn: int, rm: int) -> int { return 0x6E60DC00 | rm << 16 | rn << 5 | rd }

#: fmul vd.2d, vn.2d, vm.d[lane]
pub fn vfmul_elem(rd: int, rn: int, rm: int, lane: int) -> int {
    return 0x4FC09000 | lane << 11 | rm << 16 | rn << 5 | rd
}

pub fn vmov(rd: int, rn: int) -> int { return 0x4EA01C00 | rn << 16 | rn << 5 | rd }

pub fn vzero(rd: int) -> int { return 0x6F00E400 | rd }

#: dup vd.2d, vn.d[0]
pub fn vdup(rd: int, rn: int) -> int { return 0x4E080400 | rn << 5 | rd }

#: dup dd, vn.d[lane]
pub fn dup_lane(rd: int, rn: int, lane: int) -> int {
    return 0x5E080400 | lane << 20 | rn << 5 | rd
}

#: ins vd.d[1], vn.d[0]
pub fn ins_hi(rd: int, rn: int) -> int { return 0x6E180400 | rn << 5 | rd }
