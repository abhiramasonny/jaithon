#: SME bench: repeated n x n matmul (C = A*B, i-k-j order) in f64 or f32 under `@fast_math`.
#: Arguments: `f64|f32 n reps` (default `f64 64 20`); prints the sum of C, as `gemm.c` does.
from std.linalg import float32

@compile
@fast_math
fn run64(a: list[float], b: list[float], c: list[float], n: int, reps: int) -> void {
    for _r in 0..reps {
        for i in 0..n * n { c[i] = 0.0 }
        for i in 0..n {
            for k in 0..n {
                let aik: float = a[i * n + k]
                for j in 0..n { c[i * n + j] += aik * b[k * n + j] }
            }
        }
    }
}

@compile
@fast_math
fn run32(a: list[float32], b: list[float32], c: list[float32], n: int, reps: int) -> void {
    for _r in 0..reps {
        for i in 0..n * n { c[i] = 0.0 }
        for i in 0..n {
            for k in 0..n {
                for j in 0..n { c[i * n + j] += a[i * n + k] * b[k * n + j] }
            }
        }
    }
}

fn main() -> int {
    let argv = __prim__.os_argv()
    let kind: str = if argv.len() > 1 { argv[1] } else { "f64" }
    let n = if argv.len() > 2 { int(argv[2]) } else { 64 }
    let reps = if argv.len() > 3 { int(argv[3]) } else { 20 }
    let stg = if kind == "f32" { 4 } else { 2 }
    var a: list[float] = __prim__.list_typed(stg, n * n)
    var b: list[float] = __prim__.list_typed(stg, n * n)
    var c: list[float] = __prim__.list_typed(stg, n * n)
    for i in 0..n * n {
        a[i] = float((i * 7) % 13 - 5) / 8.0
        b[i] = float((i * 5) % 17 - 7) / 16.0
    }
    if kind == "f32" { run32(a, b, c, n, reps) } else { run64(a, b, c, n, reps) }
    var sum: float = 0.0
    for i in 0..n * n { sum += c[i] }
    print(f"{kind} n={n} sum={sum:.6f}")
    return 0
}
