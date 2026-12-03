#: Float32 lists in compiled loops: four-lane vector bodies with every remainder, each lane
#: op (add, sub, mul, div, neg, sqrt, a multiply by an invariant) and scalar float32 chains.
from std.linalg import f32, float32, zeros32
from std.math import sqrt

@compile
fn lanes(x: list[float32], y: list[float32], k: f32) -> void {
    for i in 0..len(y) { y[i] = (x[i] - y[i]) * k + x[i] / 3.0 }
}

@compile
@ieee
fn unary(x: list[float32], y: list[float32]) -> void {
    for i in 0..len(y) { y[i] = -sqrt(x[i]) + y[i] * y[i] }
}

@compile
fn chain(x: list[float32], n: int) -> f32 {
    var s: f32 = 0.1
    for i in 0..n {
        let v: f32 = x[i % len(x)]
        s = s * 0.75 + v / 7.0 - s * s * 0.001
    }
    return s
}

fn fill(n: int, seed: int) -> list[float32] {
    var xs = zeros32(n)
    for i in 0..n { xs[i] = float((i * 37 + seed) % 101) / 9.0 + 0.1 }
    return xs
}

fn main() -> int {
    for n in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
        let x = fill(n, 3)
        var y = fill(n, 11)
        lanes(x, y, 1.3)
        unary(x, y)
        print(n, y)
    }
    print(chain(fill(13, 5), 1000))
    return 0
}
