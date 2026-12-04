#: Typed tier: float arguments passed on the stack each keep their own value, even when every
#: one of them is used only once at entry and their live ranges could otherwise share a register.
from jaithon.tier import compile_fn
from jaithon.tier.mod import lower_fn
from jaithon.tier.arm64 import prepare
from jaithon.tier.ra import allocate, layout
from jaithon.tier.ir import O_ARG
from std.test import assert_eq
from std.linalg import f32

@compile
fn _flags(
    n: list[int],
    t: int,
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    x4: f32,
    x5: f32,
    x6: f32,
    x7: f32,
    sacc: f32,
    fix: int,
    pdop: f32,
    lim: list[float]
) -> int {
    let lp: f32 = lim[0]
    let ls: f32 = lim[1]
    var out = 0
    if pdop > lp { out = out | 1 }
    if sacc > ls { out = out | 2 }
    n[0] = fix + t
    return out
}

@compile
fn _last(
    n: list[int],
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    f: float,
    g: float,
    h: float,
    unused: float,
    want: float,
    k: int,
    skipped: float
) -> float {
    n[0] = k
    return want
}

@compile
fn _pressure(
    lim: list[float],
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    x4: f32,
    x5: f32,
    x6: f32,
    x7: f32,
    sacc: f32,
    pdop: f32
) -> float {
    let v0: float = lim[0] * lim[1]
    let v1: float = lim[1] * lim[2]
    let v2: float = lim[2] * lim[3]
    let v3: float = lim[3] * lim[4]
    let v4: float = lim[4] * lim[5]
    let v5: float = lim[5] * lim[6]
    let v6: float = lim[6] * lim[7]
    let v7: float = lim[7] * lim[8]
    let v8: float = lim[8] * lim[9]
    let v9: float = lim[9] * lim[10]
    let v10: float = lim[10] * lim[11]
    let v11: float = lim[11] * lim[12]
    let v12: float = lim[12] * lim[13]
    let v13: float = lim[13] * lim[14]
    let v14: float = lim[14] * lim[15]
    let v15: float = lim[15] * lim[16]
    let v16: float = lim[16] * lim[17]
    let v17: float = lim[17] * lim[18]
    let v18: float = lim[18] * lim[19]
    let v19: float = lim[19] * lim[20]
    let v20: float = lim[20] * lim[21]
    let v21: float = lim[21] * lim[22]
    let v22: float = lim[22] * lim[23]
    let v23: float = lim[23] * lim[24]
    let v24: float = lim[24] * lim[25]
    let v25: float = lim[25] * lim[26]
    let v26: float = lim[26] * lim[27]
    let v27: float = lim[27] * lim[28]
    let v28: float = lim[28] * lim[29]
    let v29: float = lim[29] * lim[30]
    let v30: float = lim[30] * lim[31]
    let v31: float = lim[31] * lim[0]
    let w: float = v0 +
        v1 +
        v2 +
        v3 +
        v4 +
        v5 +
        v6 +
        v7 +
        v8 +
        v9 +
        v10 +
        v11 +
        v12 +
        v13 +
        v14 +
        v15 +
        v16 +
        v17 +
        v18 +
        v19 +
        v20 +
        v21 +
        v22 +
        v23 +
        v24 +
        v25 +
        v26 +
        v27 +
        v28 +
        v29 +
        v30 +
        v31
    return w * 0.0 + float(sacc) * 10.0 + float(pdop) + float(x0) + float(x7)
}

fn _here() -> str {
    let exe: str = __prim__.os_argv()[0]
    let cut = exe.rfind("/") ?? -1
    let root = if cut < 0 { "." } else { exe[:cut] }
    return f"{root}/tests/stdlib/test_tier_stack_args.jai"
}

fn test_stack_floats_keep_their_values() -> void {
    let flags = compile_fn(_here(), "_flags", _flags)
    var n = [0, 0]
    let lim = [2.5, 0.5]
    let calls = __prim__.tier_stats()[0]
    assert_eq(flags(n, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 3, 2.0, lim), 0)
    assert_eq(flags(n, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 3, 0.25, lim), 2)
    assert_eq(flags(n, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 3, 3.0, lim), 1)
    assert_eq(n[0], 4)
    assert_eq(__prim__.tier_stats()[0], calls + 3)
}

fn test_unused_stack_float_does_not_clobber_its_neighbour() -> void {
    let last = compile_fn(_here(), "_last", _last)
    var n = [0]
    let calls = __prim__.tier_stats()[0]
    assert_eq(last(n, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11, 12.0), 10.0)
    assert_eq(n[0], 11)
    assert_eq(__prim__.tier_stats()[0], calls + 1)
}

fn test_spilled_stack_floats_keep_their_values() -> void {
    let pressure = compile_fn(_here(), "_pressure", _pressure)
    let lim = [1.0] * 32
    let y: f32 = 0.0
    assert_eq(pressure(lim, y, y, y, y, y, y, y, y, 0.25, 0.5), 3.0)
}

fn test_arguments_get_distinct_locations() -> void {
    for name in ["_flags", "_last", "_pressure"] {
        let f = lower_fn(_here(), name)
        prepare(f)
        let al = allocate(f, layout(f))
        var seen: set[int] = set()
        for i in f.blocks[0].insts {
            if f.vals[i].op != O_ARG { continue }
            assert_eq(al.loc[i] in seen, false)
            seen.add(al.loc[i])
        }
    }
}
