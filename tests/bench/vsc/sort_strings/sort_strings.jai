#: vsc category=data typed=annot
#: Generate 1M random lowercase strings (6 to 13 letters) and sort them with the built-in list sort.
const N: int = 1000000
const LETTERS: str = "abcdefghijklmnopqrstuvwxyz"

fn main() -> int {
    var xs: list[str] = []
    var s: int = 31337
    for _i in 0..N {
        s = s *% 6364136223846793005 +% 1442695040888963407
        let r: int = (s >> 20) & 0xFFFFFFFFFFF
        let len: int = 6 + ((s >> 59) & 7)
        var x: int = r
        var w: str = ""
        for _k in 0..len {
            w = w + LETTERS[x % 26]
            x = x // 26
            if x == 0 { x = (s >> 7) & 0xFFFFFF }
        }
        xs.push(w)
    }
    xs.sort()
    var acc: int = 0
    var bad: int = 0
    for i in 0..N {
        let w: str = xs[i]
        acc = (acc * 31 + ord(w[0]) * 7 + ord(w[w.len() - 1]) + w.len()) % 1000000007
        if i > 0 and xs[i - 1] > w { bad += 1 }
    }
    print(acc)
    print(bad)
    print(xs[0])
    print(xs[N - 1])
    return 0
}
