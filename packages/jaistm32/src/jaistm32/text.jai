#: Firmware text output in Jaithon: what bare-metal `print` lowers to (strings, ints, exactly rounded
#: fixed-point floats) and the panic messages for the tier's error statuses, all through `console.putc`.
from .hw import str_char
from .console import putc

#: String ids the bare-metal lowering reserves, in this order, before a program's own literals.
pub const S_PANIC: int = 0
pub const S_GUARD: int = 1
pub const S_INDEX: int = 2
pub const S_RANGE: int = 3
pub const S_NEG: int = 4
pub const S_ABS: int = 5
pub const S_OVF: int = 6
pub const S_WRAP: int = 7
pub const S_WRAP_END: int = 8
pub const S_IDIV: int = 9
pub const S_FDIV: int = 10
pub const S_DIV: int = 11
pub const S_SHIFT: int = 12
pub const S_NANCMP: int = 13
pub const S_SQRT: int = 14
pub const S_INT: int = 15
pub const S_STATUS: int = 16
pub const S_NAN: int = 17
pub const S_INF: int = 18
pub const S_OPS: int = 19
pub const S_RESERVED: int = 25

#: Print string literal `id` of the firmware's string table.
@compile
pub fn put_str(id: int) -> void {
    var k = 0
    loop {
        let c = str_char(id, k)
        if c == 0 { break }
        putc(c)
        k += 1
    }
}

#: End the line.
@compile
pub fn put_nl() -> void {
    putc(10)
}

#: Print `x` in decimal.
@compile
pub fn put_int(x: int) -> void {
    var digits = [0] * 20
    var q = x
    var n = 0
    if q < 0 {
        putc(45)
        let r = q % 10
        q = q // 10
        if r != 0 {
            q += 1
            digits[0] = 10 - r
        } else {
            digits[0] = 0
        }
        q = -q
        n = 1
    }
    loop {
        if n > 0 and q == 0 { break }
        digits[n] = q % 10
        q = q // 10
        n += 1
    }
    while n > 0 {
        n -= 1
        putc(48 + digits[n])
    }
}

@compile
@ieee
fn _negative(x: float) -> bool {
    return x < 0.0 or x == 0.0 and 1.0 / x < 0.0
}

@compile
fn _mul_small(big: list[int], n: int, m: int) -> int {
    var carry = 0
    for i in 0..n {
        let t = big[i] * m + carry
        big[i] = t & 0xFFFFFFFF
        carry = t >> 32
    }
    if carry != 0 {
        big[n] = carry
        return n + 1
    }
    return n
}

@compile
fn _shl(big: list[int], n: int, bits: int) -> int {
    if n == 0 { return 0 }
    var m = n
    let words = bits // 32
    let rem = bits % 32
    if rem != 0 {
        var carry = 0
        for i in 0..m {
            let w = big[i]
            big[i] = (w << rem | carry) & 0xFFFFFFFF
            carry = w >> 32 - rem
        }
        if carry != 0 {
            big[m] = carry
            m += 1
        }
    }
    if words != 0 {
        var i = m - 1
        while i >= 0 {
            big[i + words] = big[i]
            i -= 1
        }
        for j in 0..words { big[j] = 0 }
        m += words
    }
    return m
}

@compile
fn _bit(big: list[int], n: int, bit: int) -> int {
    let i = bit // 32
    if i >= n { return 0 }
    return big[i] >> bit % 32 & 1
}

@compile
fn _low_nonzero(big: list[int], n: int, bits: int) -> bool {
    var i = 0
    while i < bits // 32 and i < n {
        if big[i] != 0 { return true }
        i += 1
    }
    if bits % 32 != 0 and bits // 32 < n { return big[bits // 32] & (1 << bits % 32) - 1 != 0 }
    return false
}

@compile
fn _shr(big: list[int], n: int, bits: int) -> int {
    let words = bits // 32
    let rem = bits % 32
    if words >= n { return 0 }
    var m = n - words
    for i in 0..m { big[i] = big[i + words] }
    if rem != 0 {
        for i in 0..m {
            let hi = if i + 1 < m { big[i + 1] } else { 0 }
            big[i] = (big[i] >> rem | hi << 32 - rem) & 0xFFFFFFFF
        }
    }
    while m > 0 and big[m - 1] == 0 { m -= 1 }
    return m
}

@compile
fn _add_one(big: list[int], n: int) -> int {
    for i in 0..n {
        big[i] = big[i] + 1 & 0xFFFFFFFF
        if big[i] != 0 { return n }
    }
    big[n] = 1
    return n + 1
}

@compile
fn _divmod_small(big: list[int], n: int, d: int, rem_out: list[int]) -> int {
    var rem = 0
    var i = n - 1
    while i >= 0 {
        let cur = rem << 32 | big[i]
        big[i] = cur // d
        rem = cur % d
        i -= 1
    }
    var m = n
    while m > 0 and big[m - 1] == 0 { m -= 1 }
    rem_out[0] = rem
    return m
}

#: The decimal digits of `|x|` rounded to `prec` places (ties to even, exact for every double), as base
#: 10^9 chunks least significant first in `chunks`; returns the chunk count, -1 for NaN, -2 for an infinity.
@compile
pub fn fixed_chunks(x: float, prec: int, chunks: list[int]) -> int {
    if x != x { return -1 }
    var a = if _negative(x) { -x } else { x }
    if a > 1.7976931348623157e308 { return -2 }
    var e2 = -1074
    var mant = 0
    if a != 0.0 {
        e2 = 0
        let top = 9007199254740992.0
        let low = 4503599627370496.0
        while a >= top {
            a = a * 0.5
            e2 += 1
        }
        while a < low and e2 > -1074 {
            a = a * 2.0
            e2 -= 1
        }
        mant = int(a)
    }
    var big = [0] * 64
    var rem = [0] * 1
    var n = 0
    if mant != 0 {
        big[0] = mant & 0xFFFFFFFF
        big[1] = mant >> 32
        n = if big[1] != 0 { 2 } else { 1 }
    }
    for _i in 0..prec { n = _mul_small(big, n, 5) }
    let shift = e2 + prec
    if shift >= 0 {
        n = _shl(big, n, shift)
    } else {
        let s = -shift
        let half = _bit(big, n, s - 1)
        let rest = _low_nonzero(big, n, s - 1)
        n = _shr(big, n, s)
        let odd = if n > 0 { big[0] & 1 } else { 0 }
        if half == 1 and (rest or odd == 1) { n = _add_one(big, n) }
    }
    var count = 0
    while n > 0 {
        n = _divmod_small(big, n, 1000000000, rem)
        chunks[count] = rem[0]
        count += 1
    }
    return count
}

@compile
fn _chunk_digit(chunks: list[int], count: int, k: int) -> int {
    let c = k // 9
    if c >= count { return 0 }
    var v = chunks[c]
    for _j in 0..k % 9 { v = v // 10 }
    return v % 10
}

#: Print `x` with exactly `prec` decimals (0 to 30), as `f"{x:.{prec}f}"` does.
@compile
pub fn put_fixed(x: float, digits: int) -> void {
    let prec = if digits < 0 { 0 } elif digits > 30 { 30 } else { digits }
    var chunks = [0] * 40
    let count = fixed_chunks(x, prec, chunks)
    if count == -1 {
        put_str(S_NAN)
        return
    }
    if _negative(x) { putc(45) }
    if count == -2 {
        put_str(S_INF)
        return
    }
    var nd = prec + 1
    if count > 0 {
        let top = chunks[count - 1]
        var width = 1
        var p = 10
        while width < 9 and top >= p {
            width += 1
            p = p * 10
        }
        nd = max(nd, (count - 1) * 9 + width)
    }
    var k = nd - 1
    while k >= prec {
        putc(48 + _chunk_digit(chunks, count, k))
        k -= 1
    }
    if prec > 0 {
        putc(46)
        k = prec - 1
        while k >= 0 {
            putc(48 + _chunk_digit(chunks, count, k))
            k -= 1
        }
    }
}

@compile
fn _say(id: int) -> void {
    put_str(S_PANIC)
    put_str(id)
    put_nl()
}

#: The panic message for tier status `status` with its payload `a`, `b` and float payload `f`.
@compile
pub fn panic_status(status: int, a: int, b: int, f: float) -> void {
    if status == 1 {
        _say(S_GUARD)
    } elif status == 2 {
        put_str(S_PANIC)
        put_str(S_INDEX)
        put_int(a)
        put_str(S_RANGE)
        put_int(b)
        put_nl()
    } elif status == 3 {
        if a == 4 {
            _say(S_NEG)
        } elif a == 6 or a == 7 {
            _say(S_ABS)
        } else {
            let op = S_OPS + (if a >= 0 and a < 6 { a } else { 0 })
            put_str(S_PANIC)
            put_str(S_OVF)
            put_str(op)
            put_str(S_WRAP)
            put_str(op)
            put_str(S_WRAP_END)
            put_nl()
        }
    } elif status == 4 {
        _say(S_IDIV)
    } elif status == 5 {
        _say(S_FDIV)
    } elif status == 8 {
        _say(S_DIV)
    } elif status == 9 {
        _say(S_SHIFT)
    } elif status == 10 {
        _say(S_NANCMP)
    } elif status == 6 or status == 7 {
        put_str(S_PANIC)
        put_str(if status == 6 { S_SQRT } else { S_INT })
        put_fixed(f, 6)
        put_nl()
    } else {
        put_str(S_PANIC)
        put_str(S_STATUS)
        put_int(status)
        put_nl()
    }
}
