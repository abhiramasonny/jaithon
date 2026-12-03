#: vsc category=data typed=yes
#: Open-addressing (linear probing) hash map of 1M int keys in flat key/value lists: insert, then look up hits and misses, repeated.
const N: int = 1000000
const CAP: int = 1 << 21
const REPS: int = 6

@compile
fn gen(keys: list[int], n: int) -> void {
    var s: int = 99
    for i in 0..n {
        s = s *% 6364136223846793005 +% 1442695040888963407
        keys[i] = ((s >> 33) & 0x7FFFFFFF) + 1
    }
}

@compile
fn slot(k: int) -> int {
    return ((k *% 0x1E3779B97F4A7C15) >> 43) & (CAP - 1)
}

@compile
fn insert(tk: list[int], tv: list[int], k: int, v: int) -> void {
    var i: int = slot(k)
    while tk[i] != 0 and tk[i] != k { i = (i + 1) & (CAP - 1) }
    tk[i] = k
    tv[i] = v
}

@compile
fn lookup(tk: list[int], tv: list[int], k: int) -> int {
    var i: int = slot(k)
    while tk[i] != 0 {
        if tk[i] == k { return tv[i] }
        i = (i + 1) & (CAP - 1)
    }
    return -1
}

@compile
fn run(keys: list[int], tk: list[int], tv: list[int], n: int) -> tuple[int, int] {
    for i in 0..CAP { tk[i] = 0 }
    for i in 0..n { insert(tk, tv, keys[i], i) }
    var hits: int = 0
    var sum: int = 0
    for i in 0..n {
        let v: int = lookup(tk, tv, keys[i])
        sum += v
        let m: int = lookup(tk, tv, keys[i] + 1)
        if m >= 0 { hits += 1 }
    }
    return (hits, sum)
}

fn main() -> int {
    var keys: list[int] = [0] * N
    var tk: list[int] = [0] * CAP
    var tv: list[int] = [0] * CAP
    gen(keys, N)
    var th: int = 0
    var ts: int = 0
    for _r in 0..REPS {
        let (h, s) = run(keys, tk, tv, N)
        th += h
        ts += s
    }
    print(th)
    print(ts)
    return 0
}
