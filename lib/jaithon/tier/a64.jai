#: arm64 instruction encoders for the typed tier: each returns one 32-bit word.
#: Registers are numbers 0-31; 31 is xzr or sp depending on the instruction.
pub fn add_rr(rd: int, rn: int, rm: int, lsl: int = 0) -> int {
    return 0x8B000000 | rm << 16 | lsl << 10 | rn << 5 | rd
}

pub fn sub_rr(rd: int, rn: int, rm: int, lsl: int = 0) -> int {
    return 0xCB000000 | rm << 16 | lsl << 10 | rn << 5 | rd
}

pub fn adds_rr(rd: int, rn: int, rm: int) -> int { return 0xAB000000 | rm << 16 | rn << 5 | rd }

pub fn subs_rr(rd: int, rn: int, rm: int) -> int { return 0xEB000000 | rm << 16 | rn << 5 | rd }

pub fn add_ri(rd: int, rn: int, imm: int) -> int { return 0x91000000 | imm << 10 | rn << 5 | rd }

pub fn sub_ri(rd: int, rn: int, imm: int) -> int { return 0xD1000000 | imm << 10 | rn << 5 | rd }

pub fn adds_ri(rd: int, rn: int, imm: int) -> int { return 0xB1000000 | imm << 10 | rn << 5 | rd }

pub fn subs_ri(rd: int, rn: int, imm: int) -> int { return 0xF1000000 | imm << 10 | rn << 5 | rd }

pub fn cmp_rr(rn: int, rm: int) -> int { return 0xEB00001F | rm << 16 | rn << 5 }

#: cmp rn, rm, asr #sh
pub fn cmp_asr(rn: int, rm: int, sh: int) -> int { return 0xEB80001F | rm << 16 | sh << 10 | rn << 5 }

pub fn cmp_ri(rn: int, imm: int) -> int { return 0xF100001F | imm << 10 | rn << 5 }

pub fn cmn_ri(rn: int, imm: int) -> int { return 0xB100001F | imm << 10 | rn << 5 }

pub fn mul_rr(rd: int, rn: int, rm: int) -> int { return 0x9B007C00 | rm << 16 | rn << 5 | rd }

pub fn smulh(rd: int, rn: int, rm: int) -> int { return 0x9B407C00 | rm << 16 | rn << 5 | rd }

pub fn sdiv(rd: int, rn: int, rm: int) -> int { return 0x9AC00C00 | rm << 16 | rn << 5 | rd }

#: msub rd, rn, rm, ra: rd = ra - rn * rm
pub fn msub(rd: int, rn: int, rm: int, ra: int) -> int {
    return 0x9B008000 | rm << 16 | ra << 10 | rn << 5 | rd
}

#: madd rd, rn, rm, ra: rd = ra + rn * rm
pub fn madd(rd: int, rn: int, rm: int, ra: int) -> int {
    return 0x9B000000 | rm << 16 | ra << 10 | rn << 5 | rd
}

pub fn lsl_ri(rd: int, rn: int, sh: int) -> int {
    return 0xD3400000 | (64 - sh & 63) << 16 | 63 - sh << 10 | rn << 5 | rd
}

pub fn asr_ri(rd: int, rn: int, sh: int) -> int { return 0x9340FC00 | sh << 16 | rn << 5 | rd }

pub fn lsr_ri(rd: int, rn: int, sh: int) -> int { return 0xD340FC00 | sh << 16 | rn << 5 | rd }

pub fn lslv(rd: int, rn: int, rm: int) -> int { return 0x9AC02000 | rm << 16 | rn << 5 | rd }

pub fn asrv(rd: int, rn: int, rm: int) -> int { return 0x9AC02800 | rm << 16 | rn << 5 | rd }

pub fn and_rr(rd: int, rn: int, rm: int) -> int { return 0x8A000000 | rm << 16 | rn << 5 | rd }

pub fn orr_rr(rd: int, rn: int, rm: int) -> int { return 0xAA000000 | rm << 16 | rn << 5 | rd }

pub fn eor_rr(rd: int, rn: int, rm: int) -> int { return 0xCA000000 | rm << 16 | rn << 5 | rd }

pub fn tst_rr(rn: int, rm: int) -> int { return 0xEA00001F | rm << 16 | rn << 5 }

#: The N:immr:imms field of a 64-bit logical immediate, or -1 if `value` has none.
pub fn logical_imm(value: int) -> int {
    let v = value
    if v == 0 or v == -1 { return -1 }
    var size = 64
    while size > 2 {
        let half = size // 2
        let mask = (1 << half) - 1
        if (v & mask) != ((v >> half) & mask) { break }
        size = half
    }
    let emask = if size == 64 { -1 } else { (1 << size) - 1 }
    let elt = v & emask
    var rot = 0
    var found = -1
    while rot < size {
        let low = if size - rot >= 64 { -1 } else { (1 << (size - rot)) -% 1 }
        let r = (((elt >> rot) & low) | (elt << (size - rot))) & emask
        if r & 1 == 1 {
            var ones = 0
            while ones < size and (r >> ones) & 1 == 1 { ones += 1 }
            if ones < size and (r >> ones) == 0 {
                found = ones
                break
            }
        }
        rot += 1
    }
    if found < 0 { return -1 }
    let immr = (size - rot) & (size - 1)
    var imms = 0
    var n = 0
    if size == 64 {
        n = 1
        imms = found - 1
    } else {
        imms = ((~(size * 2 - 1)) & 0x3F) | (found - 1)
    }
    return n << 12 | immr << 6 | imms
}

pub fn and_ri(rd: int, rn: int, enc: int) -> int { return 0x92000000 | enc << 10 | rn << 5 | rd }

pub fn orr_ri(rd: int, rn: int, enc: int) -> int { return 0xB2000000 | enc << 10 | rn << 5 | rd }

pub fn eor_ri(rd: int, rn: int, enc: int) -> int { return 0xD2000000 | enc << 10 | rn << 5 | rd }

pub fn mov_rr(rd: int, rm: int) -> int { return 0xAA0003E0 | rm << 16 | rd }

#: mov to or from sp.
pub fn mov_sp(rd: int, rn: int) -> int { return 0x91000000 | rn << 5 | rd }

pub fn neg_r(rd: int, rm: int) -> int { return 0xCB0003E0 | rm << 16 | rd }

pub fn negs_r(rd: int, rm: int) -> int { return 0xEB0003E0 | rm << 16 | rd }

pub fn movz(rd: int, imm16: int, hw: int) -> int { return 0xD2800000 | hw << 21 | imm16 << 5 | rd }

pub fn movk(rd: int, imm16: int, hw: int) -> int { return 0xF2800000 | hw << 21 | imm16 << 5 | rd }

pub fn movn(rd: int, imm16: int, hw: int) -> int { return 0x92800000 | hw << 21 | imm16 << 5 | rd }

#: csel rd, rn, rm, cond: rd = cond ? rn : rm
pub fn csel(rd: int, rn: int, rm: int, cond: int) -> int {
    return 0x9A800000 | rm << 16 | cond << 12 | rn << 5 | rd
}

#: cset rd, cond
pub fn cset(rd: int, cond: int) -> int { return 0x9A9F07E0 | (cond ^ 1) << 12 | rd }

#: csneg rd, rn, rm, cond: rd = cond ? rn : -rm
pub fn csneg(rd: int, rn: int, rm: int, cond: int) -> int {
    return 0xDA800400 | rm << 16 | cond << 12 | rn << 5 | rd
}

#: ccmp rn, #imm5, #nzcv, cond
pub fn ccmp_ri(rn: int, imm: int, nzcv: int, cond: int) -> int {
    return 0xFA400800 | imm << 16 | cond << 12 | rn << 5 | nzcv
}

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
            if chunks[k] == 0xFFFF { continue }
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
    let enc = logical_imm(value)
    if enc >= 0 and 4 - zeros > 1 { return [orr_ri(rd, 31, enc)] }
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

pub fn fcvtzs(rd: int, rn: int) -> int { return 0x9E780000 | rn << 5 | rd }

pub fn fadd(rd: int, rn: int, rm: int) -> int { return 0x1E602800 | rm << 16 | rn << 5 | rd }

pub fn fsub(rd: int, rn: int, rm: int) -> int { return 0x1E603800 | rm << 16 | rn << 5 | rd }

pub fn fmul(rd: int, rn: int, rm: int) -> int { return 0x1E600800 | rm << 16 | rn << 5 | rd }

pub fn fdiv(rd: int, rn: int, rm: int) -> int { return 0x1E601800 | rm << 16 | rn << 5 | rd }

pub fn fneg(rd: int, rn: int) -> int { return 0x1E614000 | rn << 5 | rd }

pub fn fabs_d(rd: int, rn: int) -> int { return 0x1E60C000 | rn << 5 | rd }

pub fn fsqrt(rd: int, rn: int) -> int { return 0x1E61C000 | rn << 5 | rd }

pub fn frintm(rd: int, rn: int) -> int { return 0x1E654000 | rn << 5 | rd }

pub fn frintp(rd: int, rn: int) -> int { return 0x1E64C000 | rn << 5 | rd }

pub fn frintz(rd: int, rn: int) -> int { return 0x1E65C000 | rn << 5 | rd }

pub fn fmov_dd(rd: int, rn: int) -> int { return 0x1E604000 | rn << 5 | rd }

pub fn fmov_dx(rd: int, rn: int) -> int { return 0x9E670000 | rn << 5 | rd }

pub fn fmov_xd(rd: int, rn: int) -> int { return 0x9E660000 | rn << 5 | rd }

#: fmov dd, #imm8, or -1 when the float bits have no 8-bit encoding.
pub fn fmov_imm(rd: int, bits: int) -> int {
    if bits & 0xFFFFFFFFFFFF != 0 { return -1 }
    let hi = bits >> 48 & 0xFFFF
    let sign = hi >> 15 & 1
    let exp = hi >> 4 & 0x7FF
    let frac = hi & 0xF
    let b = exp >> 10 & 1
    let rest = exp >> 2 & 0xFF
    if b == 1 {
        if rest != 0 { return -1 }
    } else {
        if rest != 0xFF { return -1 }
    }
    let imm8 = sign << 7 | (b ^ 1) << 6 | (exp & 3) << 4 | frac
    return 0x1E601000 | imm8 << 13 | rd
}

pub fn movi_d0(rd: int) -> int { return 0x2F00E400 | rd }

pub fn fcmp(rn: int, rm: int) -> int { return 0x1E602000 | rm << 16 | rn << 5 }

pub fn fcmp_zero(rn: int) -> int { return 0x1E602008 | rn << 5 }

#: fcsel dd, dn, dm, cond
pub fn fcsel(rd: int, rn: int, rm: int, cond: int) -> int {
    return 0x1E600C00 | rm << 16 | cond << 12 | rn << 5 | rd
}

#: ldr/str of a d register at a byte offset, scaled when it can be, unscaled otherwise.
pub fn ldr_d(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xFD400000 | off // 8 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0xFC400000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn str_d(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xFD000000 | off // 8 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0xFC000000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn ldr_q(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 16 == 0 and off < 65536 {
        return 0x3DC00000 | off // 16 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0x3CC00000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn str_q(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 16 == 0 and off < 65536 {
        return 0x3D800000 | off // 16 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0x3C800000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn ldr_x(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xF9400000 | off // 8 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0xF8400000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn str_x(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 8 == 0 and off < 32768 {
        return 0xF9000000 | off // 8 << 10 | rn << 5 | rt
    }
    _unscaled(off)
    return 0xF8000000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

fn _unscaled(off: int) -> void {
    if off < -256 or off > 255 { throw ValueError(f"tier: offset {off} does not fit an unscaled access") }
}

pub fn ldrb(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off < 4096 { return 0x39400000 | off << 10 | rn << 5 | rt }
    return 0x38400000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn strb(rt: int, rn: int, off: int) -> int {
    if off >= 0 and off < 4096 { return 0x39000000 | off << 10 | rn << 5 | rt }
    return 0x38000000 | (off & 0x1FF) << 12 | rn << 5 | rt
}

#: Register-offset forms: [rn, rm, lsl #scale].
pub fn ldr_x_rr(rt: int, rn: int, rm: int) -> int { return 0xF8607800 | rm << 16 | rn << 5 | rt }

pub fn str_x_rr(rt: int, rn: int, rm: int) -> int { return 0xF8207800 | rm << 16 | rn << 5 | rt }

pub fn ldr_d_rr(rt: int, rn: int, rm: int) -> int { return 0xFC607800 | rm << 16 | rn << 5 | rt }

pub fn str_d_rr(rt: int, rn: int, rm: int) -> int { return 0xFC207800 | rm << 16 | rn << 5 | rt }

pub fn ldrb_rr(rt: int, rn: int, rm: int) -> int { return 0x38606800 | rm << 16 | rn << 5 | rt }

pub fn strb_rr(rt: int, rn: int, rm: int) -> int { return 0x38206800 | rm << 16 | rn << 5 | rt }

pub fn ldr_q_rr(rt: int, rn: int, rm: int) -> int { return 0x3CE06800 | rm << 16 | rn << 5 | rt }

pub fn str_q_rr(rt: int, rn: int, rm: int) -> int { return 0x3CA06800 | rm << 16 | rn << 5 | rt }

#: Pre-indexed and plain pair forms for frames.
pub fn stp_x_pre(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0xA9800000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn ldp_x_post(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0xA8C00000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn stp_x(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0xA9000000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn ldp_x(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0xA9400000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn stp_d(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0x6D000000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn ldp_d(rt: int, rt2: int, rn: int, off: int) -> int {
    return 0x6D400000 | (off // 8 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

pub fn b(off_words: int) -> int { return 0x14000000 | off_words & 0x3FFFFFF }

pub fn bl(off_words: int) -> int { return 0x94000000 | off_words & 0x3FFFFFF }

pub fn b_cond(cond: int, off_words: int) -> int {
    return 0x54000000 | (off_words & 0x7FFFF) << 5 | cond
}

pub fn cbz(rt: int, off_words: int) -> int { return 0xB4000000 | (off_words & 0x7FFFF) << 5 | rt }

pub fn cbnz(rt: int, off_words: int) -> int { return 0xB5000000 | (off_words & 0x7FFFF) << 5 | rt }

#: tbz/tbnz on bit `bit` of a 64-bit register.
pub fn tbz(rt: int, bit: int, off_words: int) -> int {
    return 0x36000000 | (bit >> 5) << 31 | (bit & 31) << 19 | (off_words & 0x3FFF) << 5 | rt
}

pub fn tbnz(rt: int, bit: int, off_words: int) -> int {
    return 0x37000000 | (bit >> 5) << 31 | (bit & 31) << 19 | (off_words & 0x3FFF) << 5 | rt
}

pub fn ret() -> int { return 0xD65F03C0 }

pub fn vfadd(rd: int, rn: int, rm: int) -> int { return 0x4E60D400 | rm << 16 | rn << 5 | rd }

pub fn vfsub(rd: int, rn: int, rm: int) -> int { return 0x4EE0D400 | rm << 16 | rn << 5 | rd }

pub fn vfmul(rd: int, rn: int, rm: int) -> int { return 0x6E60DC00 | rm << 16 | rn << 5 | rd }

pub fn vfdiv(rd: int, rn: int, rm: int) -> int { return 0x6E60FC00 | rm << 16 | rn << 5 | rd }

pub fn vfneg(rd: int, rn: int) -> int { return 0x6EE0F800 | rn << 5 | rd }

pub fn vfsqrt(rd: int, rn: int) -> int { return 0x6EE1F800 | rn << 5 | rd }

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

#: ins vd.d[0], vn.d[0]
pub fn ins_lo(rd: int, rn: int) -> int { return 0x6E080400 | rn << 5 | rd }

fn _mem4(scaled: int, unscaled: int, rt: int, rn: int, off: int) -> int {
    if off >= 0 and off % 4 == 0 and off < 16384 { return scaled | off // 4 << 10 | rn << 5 | rt }
    if off < -256 or off > 255 { throw ValueError(f"tier: offset {off} has no 4-byte encoding") }
    return unscaled | (off & 0x1FF) << 12 | rn << 5 | rt
}

pub fn ldr_s(rt: int, rn: int, off: int) -> int { return _mem4(0xBD400000, 0xBC400000, rt, rn, off) }

pub fn str_s(rt: int, rn: int, off: int) -> int { return _mem4(0xBD000000, 0xBC000000, rt, rn, off) }

pub fn ldr_w(rt: int, rn: int, off: int) -> int { return _mem4(0xB9400000, 0xB8400000, rt, rn, off) }

pub fn str_w(rt: int, rn: int, off: int) -> int { return _mem4(0xB9000000, 0xB8000000, rt, rn, off) }

pub fn ldrsw(rt: int, rn: int, off: int) -> int { return _mem4(0xB9800000, 0xB8800000, rt, rn, off) }

pub fn ldr_s_rr(rt: int, rn: int, rm: int) -> int { return 0xBC607800 | rm << 16 | rn << 5 | rt }

pub fn str_s_rr(rt: int, rn: int, rm: int) -> int { return 0xBC207800 | rm << 16 | rn << 5 | rt }

pub fn ldr_w_rr(rt: int, rn: int, rm: int) -> int { return 0xB8607800 | rm << 16 | rn << 5 | rt }

pub fn str_w_rr(rt: int, rn: int, rm: int) -> int { return 0xB8207800 | rm << 16 | rn << 5 | rt }

pub fn ldrsw_rr(rt: int, rn: int, rm: int) -> int { return 0xB8A07800 | rm << 16 | rn << 5 | rt }

pub fn fcvt_sd(rd: int, rn: int) -> int { return 0x1E624000 | rn << 5 | rd }

pub fn fcvt_ds(rd: int, rn: int) -> int { return 0x1E22C000 | rn << 5 | rd }

#: Sign-extend (`signed`) or zero-extend the low `bits` bits of `rn` into `rd`.
pub fn ext_bits(rd: int, rn: int, bits: int, signed: bool) -> int {
    let base = if signed { 0x93400000 } else { 0xD3400000 }
    return base | bits - 1 << 10 | rn << 5 | rd
}

pub fn fcvtzs_w(rd: int, rn: int) -> int { return 0x1E780000 | rn << 5 | rd }

pub fn fcvtzu_w(rd: int, rn: int) -> int { return 0x1E790000 | rn << 5 | rd }

pub fn lsrv(rd: int, rn: int, rm: int) -> int { return 0x9AC02400 | rm << 16 | rn << 5 | rd }
