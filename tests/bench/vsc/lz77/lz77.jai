#: vsc category=integer typed=yes
#: Greedy LZ77 match finder (3-byte hash head table, 64 KB window) over a generated 2M-symbol buffer, repeated.
const N: int = 2000000
const REPS: int = 12
const HBITS: int = 16

@compile
fn gen(buf: list[int], n: int) -> void {
    var s: int = 7
    for i in 0..n {
        s = s *% 6364136223846793005 +% 1442695040888963407
        let r: int = (s >> 33) & 0x7FFFFFFF
        if i > 300 and r % 8 != 0 {
            buf[i] = buf[i - 1 - (r >> 4) % 250]
        } else {
            buf[i] = (r >> 8) & 255
        }
    }
}

@compile
fn compress(buf: list[int], head: list[int], n: int) -> tuple[int, int, int, int] {
    for i in 0..1 << HBITS { head[i] = -1 }
    var lits: int = 0
    var matches: int = 0
    var mlen: int = 0
    var dsum: int = 0
    var i: int = 0
    while i < n - 3 {
        let h: int = ((((buf[i] * 506832829 + buf[i + 1] * 2654435 + buf[i + 2]) & 0xFFFFFFFF) >> 8) & ((1 << HBITS) - 1))
        let cand: int = head[h]
        head[h] = i
        var len: int = 0
        if cand >= 0 and i - cand <= 65535 {
            while len < 255 and i + len < n and buf[cand + len] == buf[i + len] { len += 1 }
        }
        if len >= 3 {
            matches += 1
            mlen += len
            dsum += i - cand
            i += len
        } else {
            lits += 1
            i += 1
        }
    }
    return (lits, matches, mlen, dsum)
}

fn main() -> int {
    var buf: list[int] = [0] * N
    var head: list[int] = [0] * (1 << HBITS)
    gen(buf, N)
    var tl: int = 0
    var tm: int = 0
    var tn: int = 0
    var td: int = 0
    for _r in 0..REPS {
        let (a, b, c, d) = compress(buf, head, N)
        tl += a
        tm += b
        tn += c
        td += d
        buf[_r] = (buf[_r] + 1) & 255
    }
    print(tl)
    print(tm)
    print(tn)
    print(td)
    return 0
}
