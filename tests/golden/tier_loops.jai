#: Typed tier loop passes against the interpreter: elements kept in registers across a loop
#: must be stored back when a check fails mid-loop, vector loops must handle every remainder,
#: aliased arguments must fall back, and unrolled and paired loops must match exactly.

@compile
fn accumulate(acc: list[float], d: list[int], n: int) -> void {
    for k in 0..n {
        acc[0] += 1.0
        acc[1] = acc[1] * 2.0 + float(100 // d[k])
        acc[2] -= acc[0]
    }
}

@compile
fn axpy(y: list[float], x: list[float], a: float) -> void {
    for i in 0..len(y) { y[i] = y[i] + a * x[i] }
}

@compile
fn shift_add(y: list[float], x: list[float]) -> void {
    for i in 0..len(y) { y[i] = x[i] * 0.5 + y[i] }
}

@compile
fn rot(m: list[float], v: list[float], steps: int) -> void {
    for _s in 0..steps {
        let a: float = m[0] * v[0] + m[1] * v[2]
        let b: float = m[0] * v[1] + m[1] * v[3]
        let c: float = m[2] * v[0] + m[3] * v[2]
        let d: float = m[2] * v[1] + m[3] * v[3]
        v[0] = a
        v[1] = b
        v[2] = c
        v[3] = d
    }
}

@compile
fn small(out: list[int]) -> void {
    for i in 0..4 {
        for j in 0..3 { out[i * 3 + j] = i * 10 + j }
    }
}

fn main() -> int {
    var acc: list[float] = [0.0, 1.0, 0.0]
    try {
        accumulate(acc, [1, 2, 4, 0, 5], 5)
    } catch e: DivisionByZeroError {
        print(f"DivisionByZeroError {e.message}")
    }
    print(acc)
    for n in 0..9 {
        var y: list[float] = [1.0] * n
        var x: list[float] = [0.0] * n
        for i in 0..n { x[i] = float(i) * 0.25 }
        axpy(y, x, 3.0)
        print(y)
    }
    var same: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0]
    shift_add(same, same)
    print(same)
    var m: list[float] = [0.6, -0.8, 0.8, 0.6]
    var v: list[float] = [1.0, 0.0, 0.0, 1.0]
    rot(m, v, 7)
    print(v)
    var out: list[int] = [0] * 12
    small(out)
    print(out)
    let stats = __prim__.tier_stats()
    print(stats[0] > 0, stats[1] + stats[3])
    return 0
}
