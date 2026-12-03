#: expect: declare them at the top level of main
fn main() -> void {
    for k in 0..4 {
        var a: list[float] = [0.0] * 4
        a[0] = 1.0
    }
}
