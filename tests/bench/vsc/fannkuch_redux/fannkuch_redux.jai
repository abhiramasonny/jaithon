#: vsc category=numeric typed=yes
#: C-parity fannkuch-redux: checksum and max flips over all permutations of N.
const N: int = 10

@compile
fn fannkuch(n: int, perm: list[int], perm1: list[int], count: list[int]) -> list[int] {
    var max_flips: int = 0
    var checksum: int = 0
    var perm_count: int = 0
    var r: int = n
    for i in 0..n { perm1[i] = i }
    var running: bool = true
    while running {
        while r != 1 {
            count[r - 1] = r
            r -= 1
        }
        for i in 0..n { perm[i] = perm1[i] }
        var flips: int = 0
        var k: int = perm[0]
        while k != 0 {
            var lo: int = 0
            var hi: int = k
            while lo < hi {
                let t: int = perm[lo]
                perm[lo] = perm[hi]
                perm[hi] = t
                lo += 1
                hi -= 1
            }
            flips += 1
            k = perm[0]
        }
        if flips > max_flips { max_flips = flips }
        if perm_count % 2 == 0 { checksum += flips } else { checksum -= flips }
        var advancing: bool = true
        while advancing {
            if r == n {
                running = false
                advancing = false
            } else {
                let p0: int = perm1[0]
                for i in 0..r { perm1[i] = perm1[i + 1] }
                perm1[r] = p0
                count[r] -= 1
                if count[r] > 0 {
                    advancing = false
                } else {
                    r += 1
                }
            }
        }
        perm_count += 1
    }
    return [checksum, max_flips]
}

@compile
fn main() -> int {
    var perm: list[int] = [0] * N
    var perm1: list[int] = [0] * N
    var count: list[int] = [0] * N
    let res: list[int] = fannkuch(N, perm, perm1, count)
    print(f"{res[0]}\nPfannkuchen({N}) = {res[1]}")
    return 0
}
