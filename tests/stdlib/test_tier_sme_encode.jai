#: The typed tier's SME, streaming SVE and fused multiply-add encoders against clang's assembler.
from jaithon.tier.a64 import smstart, smstop, sme_zero, fmopa, sve_ld1, sve_ld1_vl, sve_st1, sve_st1_vl
from jaithon.tier.a64 import za_ld1, za_st1, mova_zt, mova_tz, ptrue, whilelt, sve_cnt, rdsvl, addvl
from jaithon.tier.a64 import sve_fadd, sve_fsub, mrs_tpidr2, fmadd, fmla_elem
from std.os import run, which, platform
from std.test import assert_eq, assert_true

fn _cases() -> list[tuple[int, str]] {
    return [
        (smstart(), "smstart"),
        (smstop(), "smstop"),
        (sme_zero(0xFF), "zero {za}"),
        (sme_zero(0x01), "zero {za0.d}"),
        (sme_zero(0x11), "zero {za0.s}"),
        (fmopa(5, 1, 7, 3, 30, false), "fmopa za5.d, p1/m, p7/m, z3.d, z30.d"),
        (fmopa(0, 6, 2, 31, 0, false, true), "fmops za0.d, p6/m, p2/m, z31.d, z0.d"),
        (fmopa(3, 4, 5, 9, 17, true), "fmopa za3.s, p4/m, p5/m, z9.s, z17.s"),
        (fmopa(2, 0, 0, 1, 2, true, true), "fmops za2.s, p0/m, p0/m, z1.s, z2.s"),
        (sve_ld1(4, 3, 11, 17, false), "ld1d {z4.d}, p3/z, [x11, x17, lsl #3]"),
        (sve_ld1(31, 7, 0, 1, true), "ld1w {z31.s}, p7/z, [x0, x1, lsl #2]"),
        (sve_ld1_vl(2, 5, 13, 3, false), "ld1d {z2.d}, p5/z, [x13, #3, mul vl]"),
        (sve_ld1_vl(9, 1, 30, -2, true), "ld1w {z9.s}, p1/z, [x30, #-2, mul vl]"),
        (sve_ld1_vl(0, 0, 31, 0, false), "ld1d {z0.d}, p0/z, [sp]"),
        (sve_st1(6, 2, 22, 9, false), "st1d {z6.d}, p2, [x22, x9, lsl #3]"),
        (sve_st1(1, 0, 3, 4, true), "st1w {z1.s}, p0, [x3, x4, lsl #2]"),
        (sve_st1_vl(7, 6, 8, 7, false), "st1d {z7.d}, p6, [x8, #7, mul vl]"),
        (sve_st1_vl(3, 4, 2, -8, true), "st1w {z3.s}, p4, [x2, #-8, mul vl]"),
        (
            za_ld1(7, false, 12, 1, 3, 4, 5, false),
            "ld1d {za7h.d[w12, 1]}, p3/z, [x4, x5, lsl #3]"
        ),
        (za_ld1(0, true, 15, 0, 6, 22, 31, false), "ld1d {za0v.d[w15, 0]}, p6/z, [x22]"),
        (
            za_ld1(3, true, 13, 3, 1, 9, 10, true),
            "ld1w {za3v.s[w13, 3]}, p1/z, [x9, x10, lsl #2]"
        ),
        (
            za_st1(6, false, 14, 0, 7, 0, 11, false),
            "st1d {za6h.d[w14, 0]}, p7, [x0, x11, lsl #3]"
        ),
        (
            za_st1(0, true, 12, 1, 0, 23, 2, false),
            "st1d {za0v.d[w12, 1]}, p0, [x23, x2, lsl #3]"
        ),
        (
            za_st1(1, false, 12, 2, 2, 3, 4, true),
            "st1w {za1h.s[w12, 2]}, p2, [x3, x4, lsl #2]"
        ),
        (mova_zt(5, 7, 6, false, 13, 1, false), "mova z5.d, p7/m, za6h.d[w13, 1]"),
        (mova_zt(0, 0, 2, true, 15, 3, true), "mova z0.s, p0/m, za2v.s[w15, 3]"),
        (mova_tz(4, true, 12, 0, 1, 29, false), "mova za4v.d[w12, 0], p1/m, z29.d"),
        (mova_tz(1, false, 14, 2, 3, 8, true), "mova za1h.s[w14, 2], p3/m, z8.s"),
        (ptrue(7, false), "ptrue p7.d"),
        (ptrue(2, true), "ptrue p2.s"),
        (whilelt(0, 11, 9, false), "whilelt p0.d, x11, x9"),
        (whilelt(5, 3, 28, true), "whilelt p5.s, x3, x28"),
        (sve_cnt(19, false), "cntd x19"),
        (sve_cnt(0, true), "cntw x0"),
        (rdsvl(16, 1), "rdsvl x16, #1"),
        (rdsvl(3, -2), "rdsvl x3, #-2"),
        (addvl(31, 31, -4), "addvl sp, sp, #-4"),
        (addvl(5, 6, 31), "addvl x5, x6, #31"),
        (sve_fadd(1, 2, 3, false), "fadd z1.d, z2.d, z3.d"),
        (sve_fsub(31, 0, 30, false), "fsub z31.d, z0.d, z30.d"),
        (sve_fadd(4, 5, 6, true), "fadd z4.s, z5.s, z6.s"),
        (sve_fsub(7, 8, 9, true), "fsub z7.s, z8.s, z9.s"),
        (mrs_tpidr2(16), "mrs x16, tpidr2_el0"),
        (fmadd(1, 2, 3, 4, 0), "fmadd d1, d2, d3, d4"),
        (fmadd(31, 0, 30, 29, 1), "fmsub d31, d0, d30, d29"),
        (fmadd(5, 6, 7, 8, 2), "fnmsub d5, d6, d7, d8"),
        (fmla_elem(16, 3, 7, 0, false), "fmla v16.2d, v3.2d, v7.d[0]"),
        (fmla_elem(31, 0, 20, 1, true), "fmls v31.2d, v0.2d, v20.d[1]"),
    ]
}

fn _assemble(lines: list[str]) -> list[int]? {
    if platform() != "macos" or which("clang") is null or which("objdump") is null { return null }
    let dir = run(["mktemp", "-d"]).stdout.strip()
    let obj = f"{dir}/enc.o"
    var text = ".text\n"
    for l in lines { text += f"    {l}\n" }
    let asm = run(
        [
            "clang",
            "-c",
            "-x",
            "assembler",
            "-target",
            "arm64-apple-macos",
            "-march=armv9-a+sme2+sme-f64f64",
            "-",
            "-o",
            obj,
        ],
        stdin_text: text
    )
    if asm.exit_code != 0 { throw ValueError(f"clang rejected the assembly: {asm.stderr}") }
    let dump = run(["objdump", "-d", "--no-leading-addr", obj]).stdout
    run(["rm", "-rf", dir])
    var words: list[int] = []
    for line in dump.split("\n") {
        let t = line.strip()
        if t.len() < 9 or t[8] != " " and t[8] != "\t" { continue }
        let w = int(t[:8], 16) ?? -1
        if w >= 0 { words.push(w) }
    }
    return words
}

fn test_sme_encodings_match_clang() -> void {
    let cases = _cases()
    var lines: list[str] = []
    for (_w, text) in cases { lines.push(text) }
    let got = _assemble(lines)
    if got is null { return }
    let words = got
    assert_eq(words.len(), cases.len())
    for (k, (w, text)) in cases.enumerate() {
        assert_true(w == words[k], f"{text}: tier {w:08x}, clang {words[k]:08x}")
    }
}
