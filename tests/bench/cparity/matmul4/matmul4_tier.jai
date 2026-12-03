#: matmul4 through the typed tier spike. TIER=off calls mul4 through the existing JIT, call swaps in
#: the tier-compiled mul4, loop compiles the driver `run`, stub calls an empty native (call cost only).
from jaithon.tier import compile_fn

const ITERS: int = 60_000_000

fn mul4(a: list[float], ao: int, b: list[float], bo: int, out: list[float]) -> void {
    for i in 0..4 {
        for j in 0..4 {
            var s: float = 0.0
            for k in 0..4 { s += a[ao + i * 4 + k] * b[bo + k * 4 + j] }
            out[i * 4 + j] = s
        }
    }
}

fn run(t: list[float], cur: list[float], tmp: list[float], iters: int) -> void {
    for it in 0..iters {
        mul4(t, (it & 7) * 16, cur, 0, tmp)
        for i in 0..16 { cur[i] = tmp[i] }
    }
}

fn run_calls(step: any, t: list[float], cur: list[float], tmp: list[float], iters: int) -> void {
    for it in 0..iters {
        step(t, (it & 7) * 16, cur, 0, tmp)
        for i in 0..16 { cur[i] = tmp[i] }
    }
}

fn main() -> int {
    let mode = __prim__.os_env("TIER") ?? "loop"
    let iters = int(__prim__.os_env("ITERS") ?? f"{ITERS}")
    var t: list[float] = [0.0] * 128
    for m in 0..8 {
        let ang: float = 0.01 * float(m + 1)
        let c: float = 1.0 - ang * ang * 0.5
        let s: float = ang - ang * ang * ang / 6.0
        let o: int = m * 16
        t[o] = c
        t[o + 1] = -s
        t[o + 4] = s
        t[o + 5] = c
        t[o + 10] = 1.0
        t[o + 15] = 1.0
        t[o + 3] = 0.001 * float(m)
        t[o + 7] = 0.002
        t[o + 11] = -0.001 * float(m)
    }
    var cur: list[float] = [0.0] * 16
    var tmp: list[float] = [0.0] * 16
    for i in 0..4 { cur[i * 4 + i] = 1.0 }
    let here: str = __prim__.os_argv()[0]
    if mode == "loop" {
        let fast = compile_fn(here, "run", run)
        fast(t, cur, tmp, iters)
    } elif mode == "call" {
        run_calls(compile_fn(here, "mul4", mul4), t, cur, tmp, iters)
    } elif mode == "stub" {
        run_calls(
            __prim__.tier_install([0xD2800000, 0xD65F03C0], "LILIL>V", mul4),
            t,
            cur,
            tmp,
            iters
        )
    } else {
        run_calls(mul4, t, cur, tmp, iters)
    }
    var sum: float = 0.0
    for i in 0..16 { sum += cur[i] * float(i + 1) }
    print(f"{sum:.9f}")
    return 0
}
