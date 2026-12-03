#: Lists built from homogeneous literals and `[x] * n` start in unboxed storage; mixed stores,
#: pushes and concatenations must still box and print exactly as the interpreter does.
fn fill(n: int) -> list[float] {
    let xs: list[float] = [0.0] * n
    for i in 0..n { xs[i] = float(i) * 0.5 }
    return xs
}

fn mixed(n: int) -> list[int] {
    var ys = [0] * n
    ys.push(7)
    ys[1] = 3
    return ys
}

fn lit() -> str {
    let a: any = [1.5, 2.5, 3.5]
    a.push(4)
    let b: any = [1, 2, 3]
    b[0] = 1.25
    let c: any = [true, false]
    c.push(3)
    let d: any = [1, 2.0]
    let e: any = [2.0] * 3
    let f: any = e * 1
    f.push("x")
    f[0] = null
    let g = [1, 2] + [3]
    let h = [1.0, 2.0] + [3]
    return f"{a} {b} {c} {d} {e} {f} {g} {h} {[0] * 0} {[] * 4} {[[0.0] * 2] * 2}"
}

var s: float = 0.0
for _k in 0..300 {
    let xs = fill(40)
    for x in xs { s += x }
    let ys = mixed(5)
    s += float(ys[1] + ys[5])
}
print(s)
for _k in 0..300 { let _q = lit() }
print(lit())
print(mixed(3))
print(fill(4))
