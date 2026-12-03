#: expect: exceptions are limited to compiler-inserted guard failures
fn main() -> void {
    try {
        print("x")
    } catch e {
        print("y")
    }
}
