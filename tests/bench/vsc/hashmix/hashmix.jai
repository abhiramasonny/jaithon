#: vsc category=integer typed=yes
#: xxhash32-style mixing of a counter stream with rotates, multiplies and a popcount of every state (clang turns the C's SWAR count into CNT).
from std.bits import rotl32, popcount32

const N: int = 200000000
const M32: int = 0xFFFFFFFF
const P1: int = 2654435761
const P2: int = 2246822519
const P3: int = 3266489917

@compile
fn mix(n: int) -> tuple[int, int] {
    var h: int = 0x1234567
    var acc: int = 0
    var ones: int = 0
    for i in 0..n {
        let v: int = (i *% P3) & M32
        h = (h +% ((v *% P2) & M32)) & M32
        h = rotl32(h, 13)
        h = (h *% P1) & M32
        h ^= h >> 15
        ones += popcount32(h)
        acc = (acc +% h) & M32
    }
    return (ones, acc)
}

fn main() -> int {
    let (ones, acc) = mix(N)
    print(ones)
    print(acc)
    return 0
}
