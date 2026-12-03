#: expect: must be a compile-time constant
fn main() -> void {
    var n: int = 8
    var a: list[float] = [0.0] * n
    print("x")
}
