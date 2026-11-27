// Checks each arm64 JIT encoder by assembling a small function, running it and comparing the result.
// Bit patterns alone would miss a field landing in a neighbouring operand, so every case executes.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "vm/jit/jit.h"
#include "vm/jit/jit_arm64.h"

#if !(defined(__aarch64__) || defined(__arm64__))
int main(void) { printf("jit_arm64: skipped (not arm64)\n"); return 0; }
#else

static JaiCodeArena arena;

static int64_t runWith(const uint32_t *words, size_t count, void *arg) {
    JaiCodeArena a;
    if (!jaiCodeArenaInit(&a, 4096)) { fprintf(stderr, "mmap failed\n"); exit(1); }
    if (jaiCodeArenaWrite(&a, words, count * sizeof words[0]) == NULL) exit(1);
    if (!jaiCodeArenaSeal(&a)) exit(1);
    int64_t (*fn)(void *) = (int64_t (*)(void *))(uintptr_t)a.code;
    int64_t r = fn(arg);
    return r;
}

static int failures;

static void check(const char *what, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "jit_arm64: %s = %lld, want %lld\n", what,
                (long long)got, (long long)want);
        failures++;
    }
}

static int64_t dbits(double d) {
    int64_t b;
    memcpy(&b, &d, sizeof b);
    return b;
}

static int64_t fcmpTakes(unsigned cond, unsigned rn, unsigned rm, double *pair) {
    const uint32_t w[] = {
         jaiA64LdrD(0, 0, 0),
         jaiA64LdrD(1, 0, 8),
         jaiA64FcmpD(rn, rm),
         jaiA64BCond(cond, 3),
         jaiA64MovzX(0, 0, 0),
         jaiA64Ret(),
         jaiA64MovzX(0, 1, 0),
         jaiA64Ret() };
    return runWith(w, 8, pair);
}

int main(void) {
    (void)arena;
    int64_t cell[8] = { 11, 22, 33, 44, 0, 0, 0, 0 };

    { const uint32_t w[] = { jaiA64LdrX(0, 0, 8), jaiA64Ret() };
      check("ldr x0,[x0,#8]", runWith(w, 2, cell), 22); }

    { const uint32_t w[] = { jaiA64LdrX(0, 0, 24), jaiA64Ret() };
      check("ldr x0,[x0,#24]", runWith(w, 2, cell), 44); }

    { const uint32_t w[] = { jaiA64LdrX(1, 0, 0), jaiA64AddXImm(0, 1, 5),
                             jaiA64Ret() };
      check("add imm", runWith(w, 3, cell), 16); }

    { const uint32_t w[] = { jaiA64MovzX(1, 99, 0), jaiA64StrX(1, 0, 32),
                             jaiA64LdrX(0, 0, 32), jaiA64Ret() };
      check("movz/str/ldr", runWith(w, 4, cell), 99);
      check("cell written", cell[4], 99); }

    { const uint32_t w[] = { jaiA64MovzX(0, 2, 0), jaiA64MovkX(0, 1, 1),
                             jaiA64Ret() };
      check("movz+movk", runWith(w, 3, cell), 0x10002); }

    { const uint32_t w[] = { jaiA64LdrX(1, 0, 16),
                             jaiA64MovzX(2, 7, 0),
                             jaiA64SdivX(3, 1, 2),
                             jaiA64MsubX(0, 3, 2, 1),
                             jaiA64Ret() };
      check("sdiv/msub remainder", runWith(w, 5, cell), 33 % 7); }

    { const uint32_t w[] = { jaiA64MovzX(1, 0xffff, 0), jaiA64MovkX(1, 0xffff, 1),
                             jaiA64MovkX(1, 0xffff, 2), jaiA64MovkX(1, 0x7fff, 3),
                             jaiA64MovzX(2, 1, 0),
                             jaiA64AddsX(3, 1, 2),
                             jaiA64BCond(JAI_A64_VS, 3),
                             jaiA64MovzX(0, 0, 0),
                             jaiA64Ret(),
                             jaiA64MovzX(0, 1, 0),
                             jaiA64Ret() };
      check("adds overflow -> b.vs", runWith(w, 11, cell), 1); }

    { const uint32_t w[] = { jaiA64MovzX(1, 5, 0), jaiA64MovzX(2, 6, 0),
                             jaiA64AddsX(3, 1, 2),
                             jaiA64BCond(JAI_A64_VS, 3),
                             jaiA64MovX(0, 3),
                             jaiA64Ret(),
                             jaiA64MovzX(0, 999, 0),
                             jaiA64Ret() };
      check("adds no overflow", runWith(w, 8, cell), 11); }

    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0),
                             jaiA64SubsXImm(31, 1, 10),
                             jaiA64BCond(JAI_A64_LT, 3),
                             jaiA64MovzX(0, 0, 0),
                             jaiA64Ret(),
                             jaiA64MovzX(0, 7, 0),
                             jaiA64Ret() };
      check("cmp/b.lt taken", runWith(w, 7, cell), 7); }

    { const uint32_t w[] = { jaiA64MovzX(1, 0x4000, 3),
                             jaiA64MovzX(2, 4, 0),
                             jaiA64SmulhX(0, 1, 2),
                             jaiA64Ret() };
      check("smulh high half", runWith(w, 4, cell), 1); }

    { const uint32_t w[] = { jaiA64MovzX(1, 16, 0),
                             jaiA64SubsX(1, 31, 1),
                             jaiA64AsrX(0, 1, 2),
                             jaiA64Ret() };
      check("asr signed", runWith(w, 4, cell), -4); }

    { const uint32_t w[] = { jaiA64MovzX(1, 1, 0),
                             jaiA64SubsX(1, 31, 1),
                             jaiA64LsrX(0, 1, 63),
                             jaiA64Ret() };
      check("lsr sign bit", runWith(w, 4, cell), 1); }

    { const uint32_t w[] = { jaiA64MovzX(1, 40, 0), jaiA64MovzX(2, 2, 0),
                             jaiA64AddX(0, 1, 2), jaiA64Ret() };
      check("add reg", runWith(w, 4, cell), 42); }

    { const uint32_t w[] = { jaiA64MovzX(1, 50, 0), jaiA64SubXImm(0, 1, 8),
                             jaiA64Ret() };
      check("sub imm", runWith(w, 3, cell), 42); }

    { const uint32_t w[] = { jaiA64MovzX(1, 50, 0), jaiA64MovzX(2, 8, 0),
                             jaiA64SubsXReg(0, 1, 2), jaiA64Ret() };
      check("subs reg", runWith(w, 4, cell), 42); }

    { const uint32_t w[] = {
           jaiA64MovzX(1, 0, 0),
           jaiA64MovkX(1, 0x8000u, 3),
           jaiA64MovzX(2, 1, 0),
           jaiA64SubsXReg(3, 1, 2),
           jaiA64BCond(JAI_A64_VS, 3),
           jaiA64MovzX(0, 0, 0),
           jaiA64Ret(),
           jaiA64MovzX(0, 1, 0),
           jaiA64Ret() };
      check("subs overflow", runWith(w, 9, cell), 1); }

    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 9, 0),
                             jaiA64StpPre(1, 2, 31, -16),
                             jaiA64MovzX(1, 0, 0), jaiA64MovzX(2, 0, 0),
                             jaiA64LdpPost(1, 2, 31, 16),
                             jaiA64AddX(0, 1, 2), jaiA64Ret() };
      check("stp pre / ldp post", runWith(w, 8, cell), 16); }

    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 9, 0),
                             jaiA64StpPre(1, 2, 31, -496),
                             jaiA64MovzX(1, 0, 0), jaiA64MovzX(2, 0, 0),
                             jaiA64LdpPost(1, 2, 31, 496),
                             jaiA64AddX(0, 1, 2), jaiA64Ret() };
      check("stp pre / ldp post at 496", runWith(w, 8, cell), 16); }

    check("ldp post truncates at 512",
          (int64_t)jaiA64LdpPost(29, 30, 31, 512),
          (int64_t)jaiA64LdpPost(29, 30, 31, -512));

    { int64_t scratch[4] = { 0, 0, 0, 0 };
      const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64MovzX(2, 4, 0),
                             jaiA64StpOff(1, 2, 0, 16),
                             jaiA64LdpOff(3, 4, 0, 16),
                             jaiA64AddX(0, 3, 4), jaiA64Ret() };
      check("stp/ldp offset", runWith(w, 6, scratch), 7);
      check("stp offset wrote", scratch[2], 3);
      check("stp offset wrote 2", scratch[3], 4); }

    check("pair offset 504 fits", jaiA64PairOffFits(504), 1);
    check("pair offset 512 does not", jaiA64PairOffFits(512), 0);
    check("pair offset -512 fits", jaiA64PairOffFits(-512), 1);
    check("pair offset 12 does not", jaiA64PairOffFits(12), 0);
    check("stp offset wraps at 512",
          (int64_t)jaiA64StpOff(1, 2, 0, 512),
          (int64_t)jaiA64StpOff(1, 2, 0, -512));

    { int64_t pair[2] = { (int64_t)0x00007fff00000005ll, 100 };
      const uint32_t w[] = { jaiA64LdrX(1, 0, 0), jaiA64LdrX(2, 0, 8),
                             jaiA64AddXUxtw(0, 2, 1), jaiA64Ret() };
      check("add uxtw", runWith(w, 4, pair), 105); }
    { int64_t pair[2] = { (int64_t)0x00007fff00000005ll, 100 };
      const uint32_t w[] = { jaiA64LdrX(1, 0, 0), jaiA64LdrX(2, 0, 8),
                             jaiA64SubsXUxtw(31, 2, 1),
                             jaiA64BCond(JAI_A64_HS, 3),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret() };
      check("subs uxtw flags", runWith(w, 8, pair), 1); }
    { int64_t pair[2] = { (int64_t)0x00007fff00000005ll, 3 };
      const uint32_t w[] = { jaiA64LdrX(1, 0, 0), jaiA64LdrX(2, 0, 8),
                             jaiA64SubsXUxtw(31, 2, 1),
                             jaiA64BCond(JAI_A64_LO, 3),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret() };
      check("subs uxtw flags lo", runWith(w, 8, pair), 1); }
    { int64_t pair[2] = { (int64_t)0x00007fff00000005ll, 7 };
      const uint32_t w[] = { jaiA64LdrX(1, 0, 0), jaiA64LdrX(2, 0, 8),
                             jaiA64SubsXUxtw(0, 2, 1), jaiA64Ret() };
      check("subs uxtw result", runWith(w, 4, pair), 2); }

    { int64_t hdr[4] = { 0, 0, 0, 0 };
      int64_t elems[2] = { 0, 77 };
      hdr[2] = (int64_t)(intptr_t)elems;
      hdr[3] = (int64_t)0x0000001000000002ll;
      const uint32_t w[] = {
           jaiA64LdpOff(1, 2, 0, 16),
           jaiA64MovzX(3, 1, 0),
           jaiA64SubsXUxtw(31, 3, 2),
           jaiA64BCond(JAI_A64_LO, 3),
           jaiA64MovnX(0, 0),
           jaiA64Ret(),
           jaiA64AddXLsl(1, 1, 3, 3),
           jaiA64LdrX(0, 1, 0),
           jaiA64Ret() };
      check("ldp header + uxtw bound", runWith(w, 9, hdr), 77); }

    { const uint32_t w[] = {
           jaiA64StpPre(29, 30, 31, -16),
           jaiA64MovzX(0, 41, 0),
           jaiA64Bl(4),
           jaiA64LdpPost(29, 30, 31, 16),
           jaiA64Ret(),
           jaiA64Ret(),
           jaiA64AddXImm(0, 0, 1),
           jaiA64Ret() };
      check("bl forward", runWith(w, 8, cell), 42); }

    { const uint32_t w[] = { jaiA64LdrLit(0, 4), jaiA64Ret(), jaiA64Ret(),
                             jaiA64Ret(), 0x0000002au, 0x00000000u };
      check("ldr literal", runWith(w, 6, cell), 42); }

    { const uint32_t w[] = { jaiA64LdrLit(0, 4), jaiA64Ret(), jaiA64Ret(),
                             jaiA64Ret(), 0x00000000u, 0x00000001u };
      check("ldr literal high", runWith(w, 6, cell), (int64_t)1 << 32); }

    { const uint32_t w[] = { jaiA64MovzX(1, 6, 0), jaiA64MovzX(2, 7, 0),
                             jaiA64MulX(0, 1, 2), jaiA64Ret() };
      check("mul", runWith(w, 4, cell), 42); }

    { const uint32_t w[] = { jaiA64MovzX(1, 6, 0), jaiA64MovzX(2, 7, 0),
                             jaiA64MulX(3, 1, 2), jaiA64SmulhX(4, 1, 2),
                             jaiA64SubsXAsr(31, 4, 3, 63),
                             jaiA64BCond(JAI_A64_NE, 3),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret() };
      check("mul fits", runWith(w, 10, cell), 0); }

    { const uint32_t w[] = { jaiA64MovzX(1, 1, 0), jaiA64MovkX(1, 0x100u, 2),
                             jaiA64MovzX(1, 0, 0), jaiA64MovkX(1, 0x100u, 2),
                             jaiA64MovX(2, 1),
                             jaiA64MulX(3, 1, 2), jaiA64SmulhX(4, 1, 2),
                             jaiA64SubsXAsr(31, 4, 3, 63),
                             jaiA64BCond(JAI_A64_NE, 3),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret() };
      check("mul overflows", runWith(w, 13, cell), 1); }

    { double d[4] = { 1.5, 0.25, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(0, 0, 0), jaiA64LdrD(1, 0, 8),
                             jaiA64FaddD(2, 0, 1), jaiA64FsubD(3, 0, 1),
                             jaiA64StrD(2, 0, 16), jaiA64StrD(3, 0, 24),
                             jaiA64FmovXD(0, 2), jaiA64Ret() };
      check("fadd", runWith(w, 8, d), dbits(1.75));
      check("fadd stored", dbits(d[2]), dbits(1.75));
      check("fsub stored", dbits(d[3]), dbits(1.25)); }

    { double d[4] = { 1.0, 3.0, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(0, 0, 0), jaiA64LdrD(1, 0, 8),
                             jaiA64FmulD(2, 0, 1), jaiA64FdivD(3, 0, 1),
                             jaiA64StrD(2, 0, 16),
                             jaiA64FmovXD(0, 3), jaiA64Ret() };
      check("fdiv 1/3", runWith(w, 7, d), dbits(1.0 / 3.0));
      check("fmul stored", dbits(d[2]), dbits(3.0)); }

    { double d[4] = { -2.75, 0.0, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(0, 0, 0),
                             jaiA64FnegD(1, 0), jaiA64FnegD(2, 1),
                             jaiA64StrD(1, 0, 8), jaiA64StrD(2, 0, 16),
                             jaiA64FmovXD(0, 0), jaiA64Ret() };
      check("negative survives ldr", runWith(w, 7, d), dbits(-2.75));
      check("fneg of negative", dbits(d[1]), dbits(2.75));
      check("fneg of positive", dbits(d[2]), dbits(-2.75)); }

    { double d[4] = { 15129.0, 2.0, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(0, 0, 0), jaiA64LdrD(1, 0, 8),
                             jaiA64FsqrtD(2, 0), jaiA64FsqrtD(3, 1),
                             jaiA64StrD(2, 0, 16),
                             jaiA64FmovXD(0, 3), jaiA64Ret() };
      check("fsqrt 2", runWith(w, 7, d), dbits(1.4142135623730951));
      check("fsqrt 15129", dbits(d[2]), dbits(123.0)); }

    { double d[4] = { 1.0, 2.0, 7.5, 0.0 };
      const uint32_t w[] = { jaiA64MovzX(17, 2, 0),
                             jaiA64LdrDIdx(20, 0, 17),
                             jaiA64MovzX(16, 3, 0),
                             jaiA64StrDIdx(20, 0, 16),
                             jaiA64LdrXIdx(1, 0, 17),
                             jaiA64MovzX(16, 1, 0),
                             jaiA64StrXIdx(1, 0, 16),
                             jaiA64MovX(0, 1), jaiA64Ret() };
      check("ldr x [n, m, lsl 3]", runWith(w, 9, d), dbits(7.5));
      check("str d [n, m, lsl 3]", dbits(d[3]), dbits(7.5));
      check("str x [n, m, lsl 3]", dbits(d[1]), dbits(7.5)); }
    { uint8_t b[8] = { 0, 0, 0, 9, 0, 0, 0, 0 };
      const uint32_t w[] = { jaiA64MovzX(17, 3, 0),
                             jaiA64LdrByteIdx(1, 0, 17),
                             jaiA64MovzX(16, 5, 0),
                             jaiA64StrByteIdx(1, 0, 16),
                             jaiA64MovX(0, 1), jaiA64Ret() };
      check("ldrb [n, m]", runWith(w, 6, b), 9);
      check("strb [n, m]", b[5], 9); }

    { double d[2] = { 6.25, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(19, 0, 0), jaiA64FmovDD(27, 19),
                             jaiA64StrD(27, 0, 8),
                             jaiA64FmovXD(0, 27), jaiA64Ret() };
      check("fmov d,d", runWith(w, 5, d), dbits(6.25));
      check("fmov d,d stored", dbits(d[1]), dbits(6.25)); }

    { const uint32_t w[] = { jaiA64MovzX(17, 1, 0), jaiA64MovzX(1, 99, 0),
                             jaiA64FmovDX(0, 17), jaiA64FmovXD(0, 0),
                             jaiA64Ret() };
      check("fmov d,x keeps the bits", runWith(w, 5, cell), 1); }

    { const uint32_t w[] = { jaiA64MovzX(17, 1, 0), jaiA64MovzX(1, 99, 0),
                             jaiA64MovzX(16, 123, 0),
                             jaiA64ScvtfDX(0, 17),
                             jaiA64FmovXD(16, 0), jaiA64MovX(0, 16),
                             jaiA64Ret() };
      check("scvtf converts", runWith(w, 7, cell), dbits(1.0)); }

    { double d[4] = { 0.0, 0.0, 7.0, 0.0 };
      const uint32_t w[] = { jaiA64LdrD(20, 0, 16),
                             jaiA64MovzX(1, 0x3ff0u, 3), jaiA64FmovDX(20, 1),
                             jaiA64FaddD(21, 20, 20),
                             jaiA64StrD(20, 0, 0), jaiA64StrD(21, 0, 8),
                             jaiA64FmovXD(0, 21), jaiA64Ret() };
      check("fmov x->d then fadd", runWith(w, 8, d), dbits(2.0));
      check("fmov x->d is a bit move", dbits(d[0]), dbits(1.0));
      check("fmov x->d result is a number", dbits(d[1]), dbits(2.0)); }

    { const uint32_t w[] = { jaiA64MovnX(1, 4), jaiA64ScvtfDX(0, 1),
                             jaiA64FmovXD(0, 0), jaiA64Ret() };
      check("scvtf negative", runWith(w, 4, cell), dbits(-5.0));
      const uint32_t w2[] = { jaiA64MovzX(17, 1, 2),
                              jaiA64ScvtfDX(0, 17),
                              jaiA64FmovXD(0, 0), jaiA64Ret() };
      check("scvtf reads all 64 bits", runWith(w2, 4, cell),
            dbits(4294967296.0)); }

    { double d[2] = { 3.9, -3.9 };
      const uint32_t w[] = { jaiA64LdrD(7, 0, 0), jaiA64MovzX(17, 55, 0),
                             jaiA64FcvtzsXD(17, 7), jaiA64MovX(0, 17),
                             jaiA64Ret() };
      check("fcvtzs truncates", runWith(w, 5, d), 3);
      const uint32_t w2[] = { jaiA64LdrD(7, 0, 8), jaiA64FcvtzsXD(0, 7),
                              jaiA64Ret() };
      check("fcvtzs truncates negative", runWith(w2, 3, d), -3); }

    { double d[2] = { 9.0, 5.0 };
      const uint32_t w[] = { jaiA64LdrD(20, 0, 0), jaiA64LdrD(4, 0, 8),
                             jaiA64MovzX(1, 42, 0), jaiA64ScvtfDX(20, 1),
                             jaiA64FcvtzsXD(0, 20), jaiA64Ret() };
      check("scvtf/fcvtzs round trip", runWith(w, 6, d), 42); }

    { double d[8] = { 2.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64MovX(17, 0),
                             jaiA64LdrD(17, 17, 0),
                             jaiA64LdrD(30, 17, 8),
                             jaiA64FaddD(21, 17, 30),
                             jaiA64FsubD(22, 17, 30),
                             jaiA64FmulD(23, 17, 30),
                             jaiA64FdivD(24, 17, 30),
                             jaiA64FnegD(25, 22),
                             jaiA64FsqrtD(26, 30),
                             jaiA64StrD(21, 17, 16), jaiA64StrD(22, 17, 24),
                             jaiA64StrD(23, 17, 32), jaiA64StrD(24, 17, 40),
                             jaiA64StrD(25, 17, 48), jaiA64StrD(26, 17, 56),
                             jaiA64FmovXD(0, 24), jaiA64Ret() };
      check("fdiv high regs", runWith(w, 17, d), dbits(0.625));
      check("fadd high regs", dbits(d[2]), dbits(6.5));
      check("fsub high regs", dbits(d[3]), dbits(-1.5));
      check("fmul high regs", dbits(d[4]), dbits(10.0));
      check("fdiv high regs stored", dbits(d[5]), dbits(0.625));
      check("fneg high regs", dbits(d[6]), dbits(1.5));
      check("fsqrt high regs", dbits(d[7]), dbits(2.0)); }

    { double d[2] = { -0.5, 6.0 };
      const uint32_t w[] = {
           jaiA64LdrD(20, 0, 0), jaiA64LdrD(23, 0, 8),
           jaiA64LdrD(4, 0, 8),  jaiA64LdrD(7, 0, 0),
           jaiA64FcmpD(20, 23),
           jaiA64BCond(JAI_A64_MI, 3),
           jaiA64MovzX(0, 0, 0), jaiA64Ret(),
           jaiA64MovzX(0, 1, 0), jaiA64Ret() };
      check("fcmp high regs", runWith(w, 10, d), 1); }

    { double d[2] = { 1.5, 2.5 };
      check("fcmp 1.5<2.5 b.mi", fcmpTakes(JAI_A64_MI, 0, 1, d), 1);
      check("fcmp 2.5<1.5 b.mi", fcmpTakes(JAI_A64_MI, 1, 0, d), 0);
      check("fcmp 2.5>1.5 b.gt", fcmpTakes(JAI_A64_GT, 1, 0, d), 1);
      check("fcmp 1.5>2.5 b.gt", fcmpTakes(JAI_A64_GT, 0, 1, d), 0);
      check("fcmp 1.5==1.5 b.eq", fcmpTakes(JAI_A64_EQ, 0, 0, d), 1);
      check("fcmp 1.5==2.5 b.eq", fcmpTakes(JAI_A64_EQ, 0, 1, d), 0); }

    { double d[2] = { -4.0, 0.5 };
      check("fcmp -4<0.5 b.mi", fcmpTakes(JAI_A64_MI, 0, 1, d), 1);
      check("fcmp 0.5>-4 b.gt", fcmpTakes(JAI_A64_GT, 1, 0, d), 1);
      check("fcmp -4>0.5 b.gt", fcmpTakes(JAI_A64_GT, 0, 1, d), 0); }

    { double d[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.5 };
      const uint32_t w[] = { jaiA64AddXImm(3, 0, 8),
                             jaiA64LdrD(0, 0, 56),
                             jaiA64StrD(0, 3, 32),
                             jaiA64FmovXD(0, 0), jaiA64Ret() };
      check("ldr d at #56", runWith(w, 5, d), dbits(7.5));
      check("str d through a moved base", dbits(d[5]), dbits(7.5));
      check("str d left d[4] alone", dbits(d[4]), dbits(0.0)); }

    { int64_t scratch[4] = { 0, -1, 0, 0 };
      const uint32_t w[] = { jaiA64MovzX(1, 0x2a, 0),
                             jaiA64StrW(1, 0, 8),
                             jaiA64LdrX(0, 0, 8),
                             jaiA64Ret() };
      check("str w low word", runWith(w, 4, scratch), (int64_t)0xffffffff0000002aull);
      check("str w kept high", (int64_t)((uint64_t)scratch[1] >> 32), (int64_t)0xffffffffu); }

    { const uint32_t w[] = {
           jaiA64StpPre(29, 30, 31, -16),
           jaiA64AddXImm(9, 0, 0),
           jaiA64LdrX(9, 9, 24),
           jaiA64MovzX(0, 20, 0),
           jaiA64Blr(9),
           jaiA64LdpPost(29, 30, 31, 16),
           jaiA64Ret(),
           jaiA64AddXImm(0, 0, 22),
           jaiA64Ret() };
      JaiCodeArena a;
      if (!jaiCodeArenaInit(&a, 4096)) { fprintf(stderr, "mmap failed\n"); exit(1); }
      uint8_t *base = jaiCodeArenaWrite(&a, w, sizeof w);
      if (base == NULL) exit(1);
      int64_t cell2[4] = { 0, 0, 0, 0 };
      cell2[3] = (int64_t)(uintptr_t)(base + 7 * 4);
      if (!jaiCodeArenaSeal(&a)) exit(1);
      int64_t (*fn)(void *) = (int64_t (*)(void *))(uintptr_t)a.code;
      check("blr", fn(cell2), 42); }

    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64MovzX(2, 9, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_LT), jaiA64Ret() };
      check("cset lt true", runWith(w, 5, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 9, 0), jaiA64MovzX(2, 3, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_LT), jaiA64Ret() };
      check("cset lt false", runWith(w, 5, cell), 0); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 7, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_EQ), jaiA64Ret() };
      check("cset eq true", runWith(w, 5, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 8, 0),
                             jaiA64CsetX(3, JAI_A64_NE),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_NE), jaiA64Ret() };
      check("cset ne true", runWith(w, 6, cell), 1); }
    { const uint32_t w[] = { jaiA64MovnX(0, 0),
                             jaiA64MovzX(1, 1, 0), jaiA64MovzX(2, 2, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_GE), jaiA64Ret() };
      check("cset clears high bits", runWith(w, 6, cell), 0); }

    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64LslX(0, 1, 4),
                             jaiA64Ret() };
      check("lsl 4", runWith(w, 3, cell), 48); }
    { const uint32_t w[] = { jaiA64MovzX(1, 1, 0), jaiA64LslX(0, 1, 63),
                             jaiA64Ret() };
      check("lsl 63", runWith(w, 3, cell), (int64_t)((uint64_t)1 << 63)); }
    { const uint32_t w[] = { jaiA64MovzX(1, 5, 0), jaiA64LslX(0, 1, 0),
                             jaiA64Ret() };
      check("lsl 0", runWith(w, 3, cell), 5); }

    { const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64MovzX(2, 10, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_HS), jaiA64Ret() };
      check("hs catches negative", runWith(w, 5, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 10, 0), jaiA64MovzX(2, 10, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_HS), jaiA64Ret() };
      check("hs catches past end", runWith(w, 5, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 9, 0), jaiA64MovzX(2, 10, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CsetX(0, JAI_A64_HS), jaiA64Ret() };
      check("hs allows in range", runWith(w, 5, cell), 0); }

    { const uint32_t w[] = { jaiA64MovzX(1, 0xf0, 0), jaiA64MovzX(2, 0x3c, 0),
                             jaiA64EorX(0, 1, 2), jaiA64Ret() };
      check("eor", runWith(w, 4, cell), 0xf0 ^ 0x3c); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0xf0, 0), jaiA64MovzX(2, 0x3c, 0),
                             jaiA64AndX(0, 1, 2), jaiA64Ret() };
      check("and", runWith(w, 4, cell), 0xf0 & 0x3c); }
    {
      const uint32_t w[] = { jaiA64MovzX(1, 0x28, 0), jaiA64RbitX(1, 1),
                             jaiA64ClzX(0, 1), jaiA64Ret() };
      check("rbit+clz", runWith(w, 4, cell), 3); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0, 0), jaiA64ClzX(0, 1), jaiA64Ret() };
      check("clz of zero", runWith(w, 3, cell), 64); }
    { const uint32_t w[] = { jaiA64MovzX(1, 1, 3), jaiA64ClzX(0, 1), jaiA64Ret() };
      check("clz of bit 48", runWith(w, 3, cell), 15); }
    {
      const uint32_t w[] = { jaiA64LdrByte(0, 0, 0), jaiA64Ret() };
      check("ldrb", runWith(w, 2, cell), cell[0] & 0xffu); }
    {
      const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 9, 0),
                             jaiA64MovzX(3, 5, 0), jaiA64SubsXImm(31, 3, 5),
                             jaiA64CselX(0, 1, 2, JAI_A64_EQ), jaiA64Ret() };
      check("csel taken", runWith(w, 6, cell), 7); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64MovzX(2, 9, 0),
                             jaiA64MovzX(3, 5, 0), jaiA64SubsXImm(31, 3, 4),
                             jaiA64CselX(0, 1, 2, JAI_A64_EQ), jaiA64Ret() };
      check("csel not taken", runWith(w, 6, cell), 9); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x0f, 0), jaiA64MovzX(2, 0xf00, 0),
                             jaiA64EorXLsr(0, 1, 2, 4), jaiA64Ret() };
      check("eor lsr", runWith(w, 4, cell), 0x0f ^ 0xf0); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x0f, 0),
                             jaiA64EorXLsr(0, 1, 31, 5), jaiA64Ret() };
      check("eor lsr xzr", runWith(w, 3, cell), 0x0f); }
    { const uint32_t w[] = { jaiA64MovzX(1, 4, 0), jaiA64MovzX(2, 4, 0),
                             jaiA64MovzX(3, 9, 0), jaiA64MovzX(4, 9, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CcmpX(3, 4, 0, JAI_A64_EQ),
                             jaiA64CcmpX(31, 31, 0, JAI_A64_EQ),
                             jaiA64CsetX(0, JAI_A64_EQ), jaiA64Ret() };
      check("ccmp all equal", runWith(w, 9, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 4, 0), jaiA64MovzX(2, 4, 0),
                             jaiA64MovzX(3, 9, 0), jaiA64MovzX(4, 8, 0),
                             jaiA64SubsXReg(31, 1, 2),
                             jaiA64CcmpX(3, 4, 0, JAI_A64_EQ),
                             jaiA64CcmpX(1, 2, 0, JAI_A64_EQ),
                             jaiA64CsetX(0, JAI_A64_EQ), jaiA64Ret() };
      check("ccmp one differs", runWith(w, 9, cell), 0); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x1234, 0),
                             jaiA64MovkX(1, 0xabcd, 2),
                             jaiA64Crc32cX(0, 31, 1), jaiA64Ret() };
      check("crc32cx wzr", runWith(w, 4, cell),
            __builtin_arm_crc32cd(0, 0xabcd00001234ull)); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x77, 0), jaiA64MovzX(2, 0x99, 1),
                             jaiA64Crc32cX(3, 31, 1), jaiA64Crc32cX(0, 3, 2),
                             jaiA64Ret() };
      check("crc32cx chained", runWith(w, 5, cell),
            __builtin_arm_crc32cd(__builtin_arm_crc32cd(0, 0x77), 0x990000)); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0, 0), jaiA64MovzX(0, 5, 0),
                             jaiA64CbzX(1, 2), jaiA64MovzX(0, 6, 0),
                             jaiA64Ret() };
      check("cbz taken", runWith(w, 5, cell), 5); }
    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64MovzX(0, 5, 0),
                             jaiA64CbzX(1, 2), jaiA64MovzX(0, 6, 0),
                             jaiA64Ret() };
      check("cbz not taken", runWith(w, 5, cell), 6); }
    { const uint32_t w[] = { jaiA64LdrByte(0, 0, 1), jaiA64Ret() };
      check("ldrb offset", runWith(w, 2, cell), (cell[0] >> 8) & 0xffu); }
    {
      const uint32_t w[] = { jaiA64MovzX(1, 0xa5, 0), jaiA64StrByte(1, 0, 3),
                             jaiA64LdrByte(0, 0, 3), jaiA64Ret() };
      check("strb", runWith(w, 4, cell), 0xa5); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x5a, 0), jaiA64StrByte(1, 0, 0),
                             jaiA64LdrByte(0, 0, 1), jaiA64Ret() };
      check("strb leaves neighbours", runWith(w, 4, cell),
            (cell[0] >> 8) & 0xffu); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0xf0, 0), jaiA64MovzX(2, 0x3c, 0),
                             jaiA64OrrX(0, 1, 2), jaiA64Ret() };
      check("orr", runWith(w, 4, cell), 0xf0 | 0x3c); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0xbeef, 0),
                             jaiA64MovkX(1, 0xdead, 1),
                             jaiA64StrX(1, 0, 40),
                             jaiA64LdrHalf(0, 0, 40), jaiA64Ret() };
      check("ldrh", runWith(w, 5, cell), 0xbeef); }
    { const uint32_t w[] = { jaiA64LdrHalf(0, 0, 42), jaiA64Ret() };
      check("ldrh offset", runWith(w, 2, cell), 0xdead); }

    { const uint32_t w[] = { jaiA64MovzX(1, 0x1234, 0),
                             jaiA64AndXOnes(0, 1, 8), jaiA64Ret() };
      check("and ones 8", runWith(w, 3, cell), 0x1234 & 0xff); }
    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64SubsXReg(1, 31, 1),
                             jaiA64AndXOnes(0, 1, 3), jaiA64Ret() };
      check("and ones negative", runWith(w, 4, cell), 5); }
    { const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64AndXOnes(0, 1, 1), jaiA64Ret() };
      check("and ones 1", runWith(w, 3, cell), 1); }
    { const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64AndXOnes(0, 1, 31), jaiA64Ret() };
      check("and ones 31", runWith(w, 3, cell), 0x7fffffff); }
    { const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64AndXOnes(0, 1, 62), jaiA64Ret() };
      check("and ones 62", runWith(w, 3, cell),
            (int64_t)(((uint64_t)1 << 62) - 1)); }
    { const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64AndXOnes(0, 1, 63), jaiA64Ret() };
      check("and ones 63", runWith(w, 3, cell),
            (int64_t)(((uint64_t)1 << 63) - 1)); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64SubsXReg(1, 31, 1),
                             jaiA64AsrX(0, 1, 1), jaiA64Ret() };
      check("asr floors negative", runWith(w, 4, cell), -4); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64AsrX(0, 1, 0),
                             jaiA64Ret() };
      check("asr 0", runWith(w, 3, cell), 7); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x1234, 0), jaiA64MovzX(2, 5, 0),
                             jaiA64LslvX(0, 1, 2), jaiA64Ret() };
      check("lslv", runWith(w, 4, cell), 0x1234 << 5); }
    {
      const uint32_t w[] = { jaiA64MovzX(1, 64, 0), jaiA64SubsXReg(1, 31, 1),
                             jaiA64MovzX(2, 3, 0),
                             jaiA64AsrvX(0, 1, 2), jaiA64Ret() };
      check("asrv negative", runWith(w, 5, cell), (uint64_t)(int64_t)(-64 >> 3)); }
    { const uint32_t w[] = { jaiA64MovzX(1, 0x8000, 0), jaiA64MovzX(2, 7, 0),
                             jaiA64AsrvX(0, 1, 2), jaiA64Ret() };
      check("asrv", runWith(w, 4, cell), 0x8000 >> 7); }
    {
      const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64SubsXReg(1, 31, 1),
                             jaiA64MovzX(2, 5, 0),
                             jaiA64EorX(3, 1, 2),
                             jaiA64SubsXImm(31, 3, 0),
                             jaiA64CsetX(0, JAI_A64_LT), jaiA64Ret() };
      check("eor sign differs", runWith(w, 7, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 3, 0), jaiA64MovzX(2, 5, 0),
                             jaiA64EorX(3, 1, 2),
                             jaiA64SubsXImm(31, 3, 0),
                             jaiA64CsetX(0, JAI_A64_LT), jaiA64Ret() };
      check("eor sign same", runWith(w, 6, cell), 0); }

    { const uint32_t w[] = { jaiA64MovzX(1, 40, 0),
                             jaiA64AddsXImm(0, 1, 2), jaiA64Ret() };
      check("adds imm", runWith(w, 3, cell), 42); }
    {
      const uint32_t w[] = { jaiA64MovnX(1, 0),
                             jaiA64LsrX(1, 1, 1),
                             jaiA64AddsXImm(2, 1, 1),
                             jaiA64CsetX(0, JAI_A64_VS), jaiA64Ret() };
      check("adds imm overflows", runWith(w, 5, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 5, 0),
                             jaiA64AddsXImm(2, 1, 1),
                             jaiA64CsetX(0, JAI_A64_VS), jaiA64Ret() };
      check("adds imm no overflow", runWith(w, 4, cell), 0); }
    { const uint32_t w[] = { jaiA64MovzX(1, 4095, 0),
                             jaiA64AddsXImm(0, 1, 4095), jaiA64Ret() };
      check("adds imm max", runWith(w, 3, cell), 8190); }

    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0), jaiA64SubsXReg(1, 31, 1),
                             jaiA64Tbz(1, 63, 3),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 2, 0), jaiA64Ret() };
      check("tbz 63 negative", runWith(w, 7, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 7, 0),
                             jaiA64Tbz(1, 63, 3),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 2, 0), jaiA64Ret() };
      check("tbz 63 positive", runWith(w, 6, cell), 2); }
    { const uint32_t w[] = { jaiA64MovzX(1, 8, 0),
                             jaiA64Tbz(1, 3, 3),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 2, 0), jaiA64Ret() };
      check("tbz low bit set", runWith(w, 6, cell), 1); }
    { const uint32_t w[] = { jaiA64MovzX(1, 8, 0),
                             jaiA64Tbnz(1, 3, 3),
                             jaiA64MovzX(0, 1, 0), jaiA64Ret(),
                             jaiA64MovzX(0, 2, 0), jaiA64Ret() };
      check("tbnz low bit set", runWith(w, 6, cell), 2); }
    {
      const uint32_t w[] = {  jaiA64MovzX(0, 0, 0),
                              jaiA64MovzX(1, 0, 0),
                              jaiA64B(3),
                              jaiA64MovzX(0, 7, 0),
                              jaiA64Ret(),
                              jaiA64Tbz(1, 63, -2),
                              jaiA64MovzX(0, 9, 0),
                              jaiA64Ret() };
      check("tbz backward", runWith(w, 8, cell), 7); }

    { double d[12] = { 1.5, 0.1, 3.0, -0.0, 0.0, 0.0,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
      const uint32_t w[] = { jaiA64AddXImm(1, 0, 8),
                             jaiA64LdurQ(17, 1, -8),
                             jaiA64LdurQ(18, 1, 8),
                             jaiA64Fadd2D(16, 17, 18),
                             jaiA64SturQ(16, 1, 24),
                             jaiA64Fsub2D(19, 17, 18),
                             jaiA64SturQ(19, 1, 40),
                             jaiA64Fmul2D(20, 17, 18),
                             jaiA64SturQ(20, 1, 56),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret() };
      runWith(w, 11, d);
      check("fadd.2d lane 0", dbits(d[4]), dbits(1.5 + 3.0));
      check("fadd.2d lane 1", dbits(d[5]), dbits(0.1 + -0.0));
      check("fsub.2d lane 0", dbits(d[6]), dbits(1.5 - 3.0));
      check("fsub.2d lane 1", dbits(d[7]), dbits(0.1 - -0.0));
      check("fmul.2d lane 0", dbits(d[8]), dbits(1.5 * 3.0));
      check("fmul.2d lane 1", dbits(d[9]), dbits(0.1 * -0.0));
      check("stur q left its neighbours", dbits(d[10]), dbits(0.0)); }
    { double d[4] = { 0.0, 0.0, 0.0, 0.0 };
      double k = 0.25;
      int64_t kb;
      memcpy(&kb, &k, sizeof kb);
      const uint32_t w[] = { jaiA64MovzX(2, (unsigned)(kb >> 48) & 0xffffu, 3),
                             jaiA64Dup2DX(30, 2),
                             jaiA64SturQ(30, 0, 8),
                             jaiA64MovzX(0, 0, 0), jaiA64Ret() };
      runWith(w, 5, d);
      check("dup.2d lane 0", dbits(d[1]), dbits(0.25));
      check("dup.2d lane 1", dbits(d[2]), dbits(0.25));
      check("dup.2d untouched", dbits(d[0]), dbits(0.0)); }

    if (failures != 0) return 1;
    printf("jit_arm64: ok\n");
    return 0;
}
#endif
