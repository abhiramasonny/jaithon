#: expect: needs heap allocation
@compile
fn grow(xs: list[int]) -> void {
    xs.append(1)
}

fn main() -> void {
    var a: list[int] = [0] * 4
    grow(a)
}
