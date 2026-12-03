#: `float()` of a float32 value widens it, so the arithmetic after it runs in float64 compiled as it
#: does interpreted.
from std.linalg import vec3, cross

@compile
fn widen(s: list[float]) -> void {
    let t = cross(vec3(s[0], s[1], s[2]), vec3(s[3], s[4], s[5]))
    s[6] = 1.0 + float(t.x) * 0.1
}

fn main() {
    let s: list[float] = [1.0, 2.0, 3.0, 0.5, 0.25, 0.125, 0.0]
    widen(s)
    print(s[6])
}
