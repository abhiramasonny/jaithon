#: vsc category=numeric typed=yes
#: CSR sparse matrix-vector product, 200k rows x 16 nonzeros at generated columns, repeated with feedback.
const ROWS: int = 200000
const PER: int = 16
const REPS: int = 100

@compile
fn build(rowptr: list[int], cols: list[int], vals: list[float], n: int) -> void {
    var s: int = 88172645463325252
    for r in 0..n {
        rowptr[r] = r * PER
        for k in 0..PER {
            s = s *% 6364136223846793005 +% 1442695040888963407
            let c: int = (s >> 33 & 0x7FFFFFFF) % n
            cols[r * PER + k] = c
            vals[r * PER + k] = float((c + k) % 7 + 1) * 0.125
        }
    }
    rowptr[n] = n * PER
}

@compile
fn spmv(
    rowptr: list[int],
    cols: list[int],
    vals: list[float],
    x: list[float],
    y: list[float],
    n: int
) -> void {
    for r in 0..n {
        var acc: float = 0.0
        for k in rowptr[r]..rowptr[r + 1] { acc += vals[k] * x[cols[k]] }
        y[r] = acc
    }
}

@compile
fn feedback(x: list[float], y: list[float], n: int) -> void {
    for i in 0..n { x[i] = y[i] * 0.03125 + 1.0 }
}

@compile
fn main() -> int {
    var rowptr: list[int] = [0] * (ROWS + 1)
    var cols: list[int] = [0] * (ROWS * PER)
    var vals: list[float] = [0.0] * (ROWS * PER)
    build(rowptr, cols, vals, ROWS)
    var x: list[float] = [1.0] * ROWS
    var y: list[float] = [0.0] * ROWS
    for _r in 0..REPS {
        spmv(rowptr, cols, vals, x, y, ROWS)
        feedback(x, y, ROWS)
    }
    var s: float = 0.0
    for i in 0..ROWS { s += y[i] * float(i % 3 + 1) }
    print(f"{s:.9g}")
    return 0
}
