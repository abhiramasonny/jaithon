#: vsc category=integer typed=yes
#: Sieve of Eratosthenes over a bool list up to 120M, then count and checksum the primes.
const LIMIT: int = 120000000

@compile
fn sieve(flags: list[bool], n: int) -> void {
    var p: int = 2
    while p * p <= n {
        if flags[p] {
            var q: int = p * p
            while q <= n {
                flags[q] = false
                q += p
            }
        }
        p += 1
    }
}

@compile
fn tally(flags: list[bool], n: int) -> int {
    var count: int = 0
    var sum: int = 0
    for i in 2..n + 1 {
        if flags[i] {
            count += 1
            sum = (sum + i) % 1000000007
        }
    }
    return count * 1000000007 + sum
}

fn main() -> int {
    var flags: list[bool] = [true] * (LIMIT + 1)
    sieve(flags, LIMIT)
    let r: int = tally(flags, LIMIT)
    print(r // 1000000007)
    print(r % 1000000007)
    return 0
}
