#: Fused multiply-add for matching arm64 builds of Nav2, where GCC contracts `a * b + c` into one fmadd.
#: Error-free transforms (Veltkamp split, TwoSum) give a*b + c with a single rounding in all but rare ties.
@compile
pub fn fma(a: float, b: float, c: float) -> float {
    let p: float = a * b
    let split: float = 134217729.0
    let ta: float = split * a
    let ah: float = ta - (ta - a)
    let al: float = a - ah
    let tb: float = split * b
    let bh: float = tb - (tb - b)
    let bl: float = b - bh
    let e: float = ah * bh - p + ah * bl + al * bh + al * bl
    let s: float = p + c
    let bb: float = s - p
    let t: float = p - (s - bb) + (c - bb)
    return s + (t + e)
}
