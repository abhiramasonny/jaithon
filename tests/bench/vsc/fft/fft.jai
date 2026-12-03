#: vsc category=numeric typed=yes
#: Iterative radix-2 complex FFT over 2^20 points (split re/im lists, table twiddles), repeated with unitary scaling.
from std.math import sin, cos

const LOGN: int = 20
const N: int = 1 << 20
const REPS: int = 6

@compile
fn fft(re: list[float], im: list[float], wr: list[float], wi: list[float], n: int) -> void {
    var j: int = 0
    for i in 1..n {
        var bit: int = n >> 1
        while j & bit != 0 {
            j ^= bit
            bit >>= 1
        }
        j ^= bit
        if i < j {
            let tr: float = re[i]
            let ti: float = im[i]
            re[i] = re[j]
            im[i] = im[j]
            re[j] = tr
            im[j] = ti
        }
    }
    var len: int = 2
    while len <= n {
        let half: int = len >> 1
        let step: int = n // len
        var i: int = 0
        while i < n {
            for k in 0..half {
                let c: float = wr[k * step]
                let s: float = wi[k * step]
                let a: int = i + k
                let b: int = a + half
                let xr: float = re[b] * c - im[b] * s
                let xi: float = re[b] * s + im[b] * c
                re[b] = re[a] - xr
                im[b] = im[a] - xi
                re[a] = re[a] + xr
                im[a] = im[a] + xi
            }
            i += len
        }
        len <<= 1
    }
}

@compile
fn scale(re: list[float], im: list[float], n: int, f: float) -> void {
    for i in 0..n {
        re[i] = re[i] * f
        im[i] = im[i] * f
    }
}

fn main() -> int {
    var re: list[float] = [0.0] * N
    var im: list[float] = [0.0] * N
    var wr: list[float] = [0.0] * (N // 2)
    var wi: list[float] = [0.0] * (N // 2)
    let two_pi: float = 6.283185307179586
    for k in 0..N // 2 {
        let ang: float = -two_pi * float(k) / float(N)
        wr[k] = cos(ang)
        wi[k] = sin(ang)
    }
    for i in 0..N {
        re[i] = float((i * 7919) % 1009 - 504) / 504.0
        im[i] = float((i * 104729) % 733 - 366) / 366.0
    }
    for _r in 0..REPS {
        fft(re, im, wr, wi, N)
        scale(re, im, N, 0.0009765625)
    }
    var s: float = 0.0
    var w: float = 0.0
    for i in 0..N {
        s += re[i] * re[i] + im[i] * im[i]
        w += re[i] * float(i % 7) - im[i] * float(i % 5)
    }
    print(f"{s:.9g}")
    print(f"{w:.9g}")
    return 0
}
