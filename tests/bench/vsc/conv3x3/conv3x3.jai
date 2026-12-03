#: vsc category=numeric typed=yes tol=1e-3
#: 3x3 blur on a 1024x1024 f32 image, ping-ponging two buffers. Lists are plain float (the tier has no CPU f32).
const W: int = 1024
const PASSES: int = 800

@compile
fn blur(src: list[float], dst: list[float], w: int) -> void {
    for y in 1..w - 1 {
        for x in 1..w - 1 {
            let i: int = y * w + x
            dst[i] = (src[i - w - 1] + 2.0 * src[i - w] + src[i - w + 1]
                + 2.0 * src[i - 1] + 4.0 * src[i] + 2.0 * src[i + 1]
                + src[i + w - 1] + 2.0 * src[i + w] + src[i + w + 1]) * 0.0625
        }
    }
}

@compile
fn main() -> int {
    var a: list[float] = [0.0] * (W * W)
    var b: list[float] = [0.0] * (W * W)
    for i in 0..W * W { a[i] = float((i * 37 + (i // W) * 11) % 256) / 255.0 }
    for p in 0..PASSES {
        if p % 2 == 0 { blur(a, b, W) } else { blur(b, a, W) }
    }
    var sum: float = 0.0
    for i in 0..W * W { sum += a[i] }
    print(f"{sum:.3f}")
    return 0
}
