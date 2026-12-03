// Arm64 instruction encoders for the operand forms the JIT's compiled loop uses.

#ifndef JAI_VM_JIT_ARM64_H
#define JAI_VM_JIT_ARM64_H

#include <stdbool.h>
#include <stdint.h>

uint32_t jaiA64LdrX(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64StrX(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64LdrW(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64StrW(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64AddXImm(unsigned rd, unsigned rn, unsigned imm12);
uint32_t jaiA64SubsXImm(unsigned rd, unsigned rn, unsigned imm12);
uint32_t jaiA64AddsX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SdivX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64MsubX(unsigned rd, unsigned rn, unsigned rm, unsigned ra);
uint32_t jaiA64MovzX(unsigned rd, unsigned imm16, unsigned shift);
uint32_t jaiA64MovkX(unsigned rd, unsigned imm16, unsigned shift);
uint32_t jaiA64MovX(unsigned rd, unsigned rn);
uint32_t jaiA64BCond(unsigned cond, int32_t instructions);
uint32_t jaiA64B(int32_t instructions);
uint32_t jaiA64SubsX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SmulhX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AsrX(unsigned rd, unsigned rn, unsigned shift);
uint32_t jaiA64LslX(unsigned rd, unsigned rn, unsigned shift);
uint32_t jaiA64LsrX(unsigned rd, unsigned rn, unsigned shift);
uint32_t jaiA64AddX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AddXLsl(unsigned rd, unsigned rn, unsigned rm, unsigned shift);
uint32_t jaiA64SubX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SubsXReg(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SubsXUxtw(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AddXUxtw(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SubXImm(unsigned rd, unsigned rn, unsigned imm12);
uint32_t jaiA64Blr(unsigned rn);
uint32_t jaiA64Bl(int32_t instructions);
uint32_t jaiA64StpPre(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
uint32_t jaiA64LdpPost(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
uint32_t jaiA64StpOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
static inline bool jaiA64PairOffFits(int32_t imm) {
    return imm >= -512 && imm <= 504 && (imm & 7) == 0;
}
uint32_t jaiA64LdpOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
uint32_t jaiA64LdrXIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64LdrDIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64LdrByteIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64StrXIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64StrByteIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64StpDOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
uint32_t jaiA64LdpDOff(unsigned rt, unsigned rt2, unsigned rn, int32_t imm);
uint32_t jaiA64LdrLit(unsigned rt, int32_t instructions);
uint32_t jaiA64CbnzX(unsigned rt, int32_t instructions);
bool     jaiA64IsCbz(uint32_t word);
uint32_t jaiA64CbzRetarget(uint32_t word, int32_t instructions);
uint32_t jaiA64CmpSpX(unsigned rm);
uint32_t jaiA64MulX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64SubsXAsr(unsigned rd, unsigned rn, unsigned rm, unsigned shift);
uint32_t jaiA64MovnX(unsigned rd, unsigned imm16);
uint32_t jaiA64Nop(void);
uint32_t jaiA64EorX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64EorXLsr(unsigned rd, unsigned rn, unsigned rm, unsigned shift);
uint32_t jaiA64Crc32cX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64CbzX(unsigned rt, int32_t instructions);
uint32_t jaiA64CcmpX(unsigned rn, unsigned rm, unsigned nzcv, unsigned cond);
uint32_t jaiA64CselX(unsigned rd, unsigned rn, unsigned rm, unsigned cond);
uint32_t jaiA64LdrByte(unsigned rd, unsigned rn, unsigned offset);
uint32_t jaiA64LdrByteReg(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64LdrXRegLsl3(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64StrByte(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64LdrHalf(unsigned rd, unsigned rn, unsigned offset);
uint32_t jaiA64AndX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64RbitX(unsigned rd, unsigned rn);
uint32_t jaiA64ClzX(unsigned rd, unsigned rn);
uint32_t jaiA64OrrX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AndXOnes(unsigned rd, unsigned rn, unsigned ones);
uint32_t jaiA64LslvX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AsrvX(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64AddsXImm(unsigned rd, unsigned rn, unsigned imm12);
uint32_t jaiA64Tbz(unsigned rt, unsigned bit, int32_t instructions);
uint32_t jaiA64Tbnz(unsigned rt, unsigned bit, int32_t instructions);
uint32_t jaiA64CsetX(unsigned rd, unsigned cond);
uint32_t jaiA64Ret(void);

uint32_t jaiA64FaddD(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64FsubD(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64FmulD(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64FdivD(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64FnegD(unsigned rd, unsigned rn);
uint32_t jaiA64FsqrtD(unsigned rd, unsigned rn);
uint32_t jaiA64FabsD(unsigned rd, unsigned rn);
uint32_t jaiA64FrintmD(unsigned rd, unsigned rn);
uint32_t jaiA64FrintpD(unsigned rd, unsigned rn);
uint32_t jaiA64FrintzD(unsigned rd, unsigned rn);
uint32_t jaiA64FrintaD(unsigned rd, unsigned rn);
uint32_t jaiA64FcselD(unsigned rd, unsigned rn, unsigned rm, unsigned cond);
uint32_t jaiA64FcmpD(unsigned rn, unsigned rm);
uint32_t jaiA64FcmpDZero(unsigned rn);
uint32_t jaiA64FmovDD(unsigned rd, unsigned rn);
uint32_t jaiA64FmovDX(unsigned rd, unsigned rn);

uint32_t jaiA64FmovDImm(unsigned rd, unsigned imm8);
bool jaiA64FpImm8(double v, unsigned *imm8);
uint32_t jaiA64FmovXD(unsigned rd, unsigned rn);
uint32_t jaiA64ScvtfDX(unsigned rd, unsigned rn);
uint32_t jaiA64FcvtzsXD(unsigned rd, unsigned rn);
uint32_t jaiA64LdrD(unsigned rt, unsigned rn, unsigned offset);
uint32_t jaiA64StrDIdx(unsigned rt, unsigned rn, unsigned rm);
uint32_t jaiA64StrD(unsigned rt, unsigned rn, unsigned offset);

uint32_t jaiA64LdurQ(unsigned rt, unsigned rn, int32_t simm9);
uint32_t jaiA64SturQ(unsigned rt, unsigned rn, int32_t simm9);
uint32_t jaiA64Fadd2D(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64Fsub2D(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64Fmul2D(unsigned rd, unsigned rn, unsigned rm);
uint32_t jaiA64Dup2DX(unsigned rd, unsigned rn);

#define JAI_A64_XZR 31u

#define JAI_A64_EQ 0u
#define JAI_A64_NE 1u
#define JAI_A64_MI 4u
#define JAI_A64_VS 6u
#define JAI_A64_LT 11u
#define JAI_A64_GE 10u
#define JAI_A64_LO  3u
#define JAI_A64_HS  2u
#define JAI_A64_LS  9u
#define JAI_A64_LE 13u
#define JAI_A64_GT 12u

#endif
