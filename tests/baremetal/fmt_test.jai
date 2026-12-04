#: The firmware float formatter (`jaistm32.text.fixed_chunks`) against the host's own `{x:.Nf}` on random
#: doubles, ties, powers of two, denormals and extremes at every precision from 0 to 30.
from std.os import exit
from std.random import Random
from jaistm32.text import fixed_chunks

fn render(x: float, prec: int) -> str {
    var chunks = [0] * 40
    let count = fixed_chunks(x, prec, chunks)
    if count == -1 { return "nan" }
    let sign = if x < 0.0 or x == 0.0 and f"{x}".starts_with("-") { "-" } else { "" }
    if count == -2 { return sign + "inf" }
    var digits = ""
    var k = count - 1
    while k >= 0 {
        let c = f"{chunks[k]}"
        digits += if k == count - 1 { c } else { "0" * (9 - c.len()) + c }
        k -= 1
    }
    if digits.len() < prec + 1 { digits = "0" * (prec + 1 - digits.len()) + digits }
    let whole = digits[:digits.len() - prec]
    if prec == 0 { return sign + whole }
    return sign + whole + "." + digits[digits.len() - prec:]
}

fn main() -> void {
    var values: list[float] = [
        0.0,
        -0.0,
        0.5,
        1.5,
        2.5,
        -2.5,
        0.125,
        0.375,
        1e-300,
        5e-324,
        2.2250738585072014e-308,
        1.7976931348623157e308,
        -1.7976931348623157e308,
        123456.789,
        0.1,
        0.7,
        1e22,
        1e23,
        9.5,
        0.05,
        0.005,
    ]
    let rng = Random()
    rng.reseed(7)
    for _k in 0..400 {
        values.push((rng.next_float() - 0.5) * 2000.0)
        values.push(rng.next_float() * 1.0e-5)
        values.push((rng.next_float() - 0.5) * 1.0e18)
        values.push(float(rng.int_range(-100000, 100000)) / 64.0)
    }
    var checked = 0
    var bad = 0
    for x in values {
        for prec in 0..31 {
            let want = x.__format__(f".{prec}f")
            let got = render(x, prec)
            checked += 1
            if got != want {
                if bad < 10 { print(f"mismatch {x} prec {prec}: got {got} want {want}") }
                bad += 1
            }
        }
    }
    print(f"fmt_test: {checked} values, {bad} mismatches")
    if bad > 0 { exit(1) }
}
