// AArch64 instruction encoders for the JIT. Each returns one 32-bit instruction word.
#include "vm/jit/jit_arm64.h"

#include <string.h>

uint32_t jaiA64LdrX(unsigned rt, unsigned rn, unsigned offset) {
    return 0xf9400000u | ((offset / 8u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64StrX(unsigned rt, unsigned rn, unsigned offset) {
    return 0xf9000000u | ((offset / 8u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdrW(unsigned rt, unsigned rn, unsigned offset) {
    return 0xb9400000u | ((offset / 4u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64AddXImm(unsigned rd, unsigned rn, unsigned imm12) {
    return 0x91000000u | (imm12 << 10) | (rn << 5) | rd;
}

uint32_t jaiA64SubsXImm(unsigned rd, unsigned rn, unsigned imm12) {
    return 0xf1000000u | (imm12 << 10) | (rn << 5) | rd;
}

uint32_t jaiA64AddsX(unsigned rd, unsigned rn, unsigned rm) {
    return 0xab000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SdivX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9ac00c00u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64MsubX(unsigned rd, unsigned rn, unsigned rm, unsigned ra) {
    return 0x9b008000u | (rm << 16) | (ra << 10) | (rn << 5) | rd;
}

uint32_t jaiA64MovzX(unsigned rd, unsigned imm16, unsigned shift) {
    return 0xd2800000u | (shift << 21) | (imm16 << 5) | rd;
}

uint32_t jaiA64MovkX(unsigned rd, unsigned imm16, unsigned shift) {
    return 0xf2800000u | (shift << 21) | (imm16 << 5) | rd;
}

uint32_t jaiA64MovX(unsigned rd, unsigned rn) {
    return 0xaa0003e0u | (rn << 16) | rd;
}

uint32_t jaiA64BCond(unsigned cond, int32_t instructions) {
    uint32_t imm19 = (uint32_t)(instructions & 0x7ffff);
    return 0x54000000u | (imm19 << 5) | cond;
}

uint32_t jaiA64B(int32_t instructions) {
    return 0x14000000u | ((uint32_t)instructions & 0x03ffffffu);
}

uint32_t jaiA64SubsX(unsigned rd, unsigned rn, unsigned rm) {
    return 0xeb000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SmulhX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9b407c00u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AsrX(unsigned rd, unsigned rn, unsigned shift) {
    return 0x9340fc00u | (shift << 16) | (rn << 5) | rd;
}

uint32_t jaiA64LsrX(unsigned rd, unsigned rn, unsigned shift) {
    return 0xd340fc00u | (shift << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AddX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x8b000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AddXLsl(unsigned rd, unsigned rn, unsigned rm, unsigned shift) {
    return 0x8b000000u | (rm << 16) | ((shift & 63u) << 10) | (rn << 5) | rd;
}

uint32_t jaiA64Ret(void) {
    return 0xd65f03c0u;
}

uint32_t jaiA64SubX(unsigned rd, unsigned rn, unsigned rm) {
    return 0xcb000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SubsXReg(unsigned rd, unsigned rn, unsigned rm) {
    return 0xeb000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SubsXUxtw(unsigned rd, unsigned rn, unsigned rm) {
    return 0xeb204000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AddXUxtw(unsigned rd, unsigned rn, unsigned rm) {
    return 0x8b204000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SubXImm(unsigned rd, unsigned rn, unsigned imm12) {
    return 0xd1000000u | (imm12 << 10) | (rn << 5) | rd;
}

uint32_t jaiA64Bl(int32_t instructions) {
    return 0x94000000u | ((uint32_t)instructions & 0x03ffffffu);
}

uint32_t jaiA64StpPre(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0xa9800000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdpPost(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0xa8c00000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64StpOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0xa9000000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdpOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0xa9400000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdrXIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0xf8607800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64LdrDIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0xfc607800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64LdrByteIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0x38606800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64StrXIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0xf8207800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64StrByteIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0x38206800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64StpDOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0x6d000000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdpDOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm) {
    uint32_t imm7 = (uint32_t)((imm / 8) & 0x7f);
    return 0x6d400000u | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdrLit(unsigned rt, int32_t instructions) {
    uint32_t imm19 = (uint32_t)(instructions & 0x7ffff);
    return 0x58000000u | (imm19 << 5) | rt;
}

uint32_t jaiA64CbnzX(unsigned rt, int32_t instructions) {
    uint32_t imm19 = (uint32_t)(instructions & 0x7ffff);
    return 0xb5000000u | (imm19 << 5) | rt;
}

bool jaiA64IsCbz(uint32_t word) {
    return (word & 0x7e000000u) == 0x34000000u;
}

uint32_t jaiA64CbzRetarget(uint32_t word, int32_t instructions) {
    return (word & 0xff00001fu) | (((uint32_t)instructions & 0x7ffffu) << 5);
}

uint32_t jaiA64CmpSpX(unsigned rm) {
    return 0xeb2063ffu | (rm << 16);
}

uint32_t jaiA64MovnX(unsigned rd, unsigned imm16) {
    return 0x92800000u | (imm16 << 5) | rd;
}

uint32_t jaiA64Nop(void) {
    return 0xd503201fu;
}

uint32_t jaiA64MulX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9b007c00u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64SubsXAsr(unsigned rd, unsigned rn, unsigned rm, unsigned shift) {
    return 0xeb800000u | (shift << 10) | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64FaddD(unsigned rd, unsigned rn, unsigned rm) {
    return 0x1e602800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64FsubD(unsigned rd, unsigned rn, unsigned rm) {
    return 0x1e603800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64FmulD(unsigned rd, unsigned rn, unsigned rm) {
    return 0x1e600800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64FdivD(unsigned rd, unsigned rn, unsigned rm) {
    return 0x1e601800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64FnegD(unsigned rd, unsigned rn) {
    return 0x1e614000u | (rn << 5) | rd;
}

uint32_t jaiA64FsqrtD(unsigned rd, unsigned rn) {
    return 0x1e61c000u | (rn << 5) | rd;
}

uint32_t jaiA64FabsD(unsigned rd, unsigned rn) {
    return 0x1e60c000u | (rn << 5) | rd;
}

uint32_t jaiA64FrintmD(unsigned rd, unsigned rn) {
    return 0x1e654000u | (rn << 5) | rd;
}

uint32_t jaiA64FrintpD(unsigned rd, unsigned rn) {
    return 0x1e64c000u | (rn << 5) | rd;
}

uint32_t jaiA64FrintzD(unsigned rd, unsigned rn) {
    return 0x1e65c000u | (rn << 5) | rd;
}

uint32_t jaiA64FrintaD(unsigned rd, unsigned rn) {
    return 0x1e664000u | (rn << 5) | rd;
}

uint32_t jaiA64FcselD(unsigned rd, unsigned rn, unsigned rm, unsigned cond) {
    return 0x1e600c00u | (rm << 16) | (cond << 12) | (rn << 5) | rd;
}

uint32_t jaiA64FcmpD(unsigned rn, unsigned rm) {
    return 0x1e602000u | (rm << 16) | (rn << 5);
}

uint32_t jaiA64FcmpDZero(unsigned rn) {
    return 0x1e602008u | (rn << 5);
}

uint32_t jaiA64FmovDD(unsigned rd, unsigned rn) {
    return 0x1e604000u | (rn << 5) | rd;
}

uint32_t jaiA64FmovDX(unsigned rd, unsigned rn) {
    return 0x9e670000u | (rn << 5) | rd;
}

uint32_t jaiA64FmovDImm(unsigned rd, unsigned imm8) {
    return 0x1e601000u | ((imm8 & 0xffu) << 13) | rd;
}

bool jaiA64FpImm8(double v, unsigned *imm8) {
    for (unsigned i = 0; i < 256; i++) {
        unsigned s = (i >> 7) & 1u, b = (i >> 6) & 1u;
        unsigned cd = (i >> 4) & 3u, efgh = i & 15u;
        uint64_t exp = ((uint64_t)(b ? 0u : 1u) << 10) |
                       ((uint64_t)(b ? 0xffu : 0u) << 2) | cd;
        uint64_t bits = ((uint64_t)s << 63) | (exp << 52) | ((uint64_t)efgh << 48);
        double d;
        memcpy(&d, &bits, sizeof d);
        if (d == v) { *imm8 = i; return true; }
    }
    return false;
}

uint32_t jaiA64FmovXD(unsigned rd, unsigned rn) {
    return 0x9e660000u | (rn << 5) | rd;
}

uint32_t jaiA64ScvtfDX(unsigned rd, unsigned rn) {
    return 0x9e620000u | (rn << 5) | rd;
}

uint32_t jaiA64FcvtzsXD(unsigned rd, unsigned rn) {
    return 0x9e780000u | (rn << 5) | rd;
}

uint32_t jaiA64LdrD(unsigned rt, unsigned rn, unsigned offset) {
    return 0xfd400000u | ((offset / 8u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64StrDIdx(unsigned rt, unsigned rn, unsigned rm) {
    return 0xfc207800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64StrD(unsigned rt, unsigned rn, unsigned offset) {
    return 0xfd000000u | ((offset / 8u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdurQ(unsigned rt, unsigned rn, int32_t simm9) {
    return 0x3cc00000u | (((uint32_t)simm9 & 0x1ffu) << 12) | (rn << 5) | rt;
}

uint32_t jaiA64SturQ(unsigned rt, unsigned rn, int32_t simm9) {
    return 0x3c800000u | (((uint32_t)simm9 & 0x1ffu) << 12) | (rn << 5) | rt;
}

uint32_t jaiA64Fadd2D(unsigned rd, unsigned rn, unsigned rm) {
    return 0x4e60d400u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64Fsub2D(unsigned rd, unsigned rn, unsigned rm) {
    return 0x4ee0d400u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64Fmul2D(unsigned rd, unsigned rn, unsigned rm) {
    return 0x6e60dc00u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64Dup2DX(unsigned rd, unsigned rn) {
    return 0x4e080c00u | (rn << 5) | rd;
}

uint32_t jaiA64StrW(unsigned rt, unsigned rn, unsigned offset) {
    return 0xb9000000u | ((offset / 4u) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64Blr(unsigned rn) {
    return 0xd63f0000u | (rn << 5);
}

uint32_t jaiA64CsetX(unsigned rd, unsigned cond) {
    unsigned inv = cond ^ 1u;
    return 0x9a9f07e0u | (inv << 12) | rd;
}

uint32_t jaiA64LslX(unsigned rd, unsigned rn, unsigned shift) {
    unsigned immr = (64u - shift) & 63u;
    unsigned imms = 63u - shift;
    return 0xd3400000u | (immr << 16) | (imms << 10) | (rn << 5) | rd;
}

uint32_t jaiA64EorX(unsigned rd, unsigned rn, unsigned rm) {
    return 0xca000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64EorXLsr(unsigned rd, unsigned rn, unsigned rm, unsigned shift) {
    return 0xca400000u | (rm << 16) | ((shift & 63u) << 10) | (rn << 5) | rd;
}

uint32_t jaiA64Crc32cX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9ac05c00u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64CbzX(unsigned rt, int32_t instructions) {
    uint32_t imm19 = (uint32_t)(instructions & 0x7ffff);
    return 0xb4000000u | (imm19 << 5) | rt;
}

uint32_t jaiA64CcmpX(unsigned rn, unsigned rm, unsigned nzcv, unsigned cond) {
    return 0xfa400000u | (rm << 16) | ((cond & 0xfu) << 12) | (rn << 5) |
           (nzcv & 0xfu);
}

uint32_t jaiA64CselX(unsigned rd, unsigned rn, unsigned rm, unsigned cond) {
    return 0x9a800000u | (rm << 16) | ((cond & 0xfu) << 12) | (rn << 5) | rd;
}

uint32_t jaiA64LdrByte(unsigned rd, unsigned rn, unsigned offset) {
    return 0x39400000u | ((offset & 0xfffu) << 10) | (rn << 5) | rd;
}

uint32_t jaiA64LdrByteReg(unsigned rd, unsigned rn, unsigned rm) {
    return 0x38606800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64LdrXRegLsl3(unsigned rt, unsigned rn, unsigned rm) {
    return 0xf8607800u | (rm << 16) | (rn << 5) | rt;
}

uint32_t jaiA64StrByte(unsigned rt, unsigned rn, unsigned offset) {
    return 0x39000000u | ((offset & 0xfffu) << 10) | (rn << 5) | rt;
}

uint32_t jaiA64LdrHalf(unsigned rd, unsigned rn, unsigned offset) {
    return 0x79400000u | (((offset >> 1) & 0xfffu) << 10) | (rn << 5) | rd;
}

uint32_t jaiA64AndX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x8a000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64RbitX(unsigned rd, unsigned rn) {
    return 0xdac00000u | (rn << 5) | rd;
}

uint32_t jaiA64ClzX(unsigned rd, unsigned rn) {
    return 0xdac01000u | (rn << 5) | rd;
}

uint32_t jaiA64OrrX(unsigned rd, unsigned rn, unsigned rm) {
    return 0xaa000000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AndXOnes(unsigned rd, unsigned rn, unsigned ones) {
    return 0x92400000u | (((ones - 1u) & 0x3fu) << 10) | (rn << 5) | rd;
}

uint32_t jaiA64LslvX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9ac02000u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AsrvX(unsigned rd, unsigned rn, unsigned rm) {
    return 0x9ac02800u | (rm << 16) | (rn << 5) | rd;
}

uint32_t jaiA64AddsXImm(unsigned rd, unsigned rn, unsigned imm12) {
    return 0xb1000000u | ((imm12 & 0xfffu) << 10) | (rn << 5) | rd;
}

// Bit 5 of the index goes to bit 31, the low five bits to bits 23:19.
static uint32_t tbEncode(unsigned op, unsigned rt, unsigned bit,
                         int32_t instructions) {
    return 0x36000000u | ((bit >> 5) << 31) | (op << 24) |
           ((bit & 0x1fu) << 19) | (((uint32_t)instructions & 0x3fffu) << 5) |
           rt;
}

uint32_t jaiA64Tbz(unsigned rt, unsigned bit, int32_t instructions) {
    return tbEncode(0u, rt, bit, instructions);
}

uint32_t jaiA64Tbnz(unsigned rt, unsigned bit, int32_t instructions) {
    return tbEncode(1u, rt, bit, instructions);
}
