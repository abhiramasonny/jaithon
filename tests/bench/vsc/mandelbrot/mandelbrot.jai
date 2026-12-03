#: vsc category=numeric typed=yes
#: C-parity mandelbrot: sums escape counts over a size x size grid.
const SIZE: int = 2000
const MAX_ITER: int = 200

@compile
fn escape(cr: float, ci: float) -> int {
    var zr: float = 0.0
    var zi: float = 0.0
    var n: int = 0
    while n < MAX_ITER {
        let zr2: float = zr * zr
        let zi2: float = zi * zi
        if zr2 + zi2 > 4.0 { break }
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
        n += 1
    }
    return n
}

@compile
fn main() -> int {
    var total: int = 0
    let inv: float = 3.0 / float(SIZE)
    for y in 0..SIZE {
        let ci: float = float(y) * inv - 1.5
        for x in 0..SIZE {
            let cr: float = float(x) * inv - 2.0
            total += escape(cr, ci)
        }
    }
    print(total)
    return 0
}
