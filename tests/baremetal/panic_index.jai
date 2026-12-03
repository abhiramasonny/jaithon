#: Guard failure on bare metal: the tier's index check must print the Jaithon error and stop.
fn main() -> void {
    var a: list[int] = [0] * 4
    for k in 0..8 {
        a[k] = k
    }
    print("unreachable")
}
