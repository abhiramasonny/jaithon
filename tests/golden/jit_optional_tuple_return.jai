#: A function returning `null` or a tuple, called in a loop and tested with `== null`.
#:
#: The callee's compiled body first returns the null literal and hands the rest of
#: its body to the interpreter, so the tier records its return as an instance or
#: null. When the interpreter finishes the call and returns a tuple, the caller
#: must reject that value under the instance claim rather than read a tuple as an
#: instance when it compares it with null.
fn integ(p: float, t: float) -> (float, float) {
    return (p + t, t)
}

fn ramp(hold: float) -> (float, float)? {
    if hold < 0.0 { return null }
    let (p1, v1) = integ(0.0, 1.0)
    let (p2, v2) = integ(p1, hold)
    return (hold, p2)
}

fn prof(vc: float) -> float {
    let up = ramp(vc)
    if up == null { return -1.0 }
    let (ta, da) = up ?? (0.0, 0.0)
    return ta + da
}

var total = 0.0
for k in 0..100000 {
    total += prof(float(k % 7) - 2.0)
}
print(total)
