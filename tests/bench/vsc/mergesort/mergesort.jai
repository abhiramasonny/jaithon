#: vsc category=data typed=yes
#: Top-down mergesort with an auxiliary buffer (insertion sort below 17 elements) of 5M generated ints.
const N: int = 5000000

@compile
fn msort(a: list[int], tmp: list[int], lo: int, hi: int) -> void {
    if hi - lo <= 16 {
        for i in lo + 1..hi {
            let v: int = a[i]
            var j: int = i - 1
            while j >= lo and a[j] > v {
                a[j + 1] = a[j]
                j -= 1
            }
            a[j + 1] = v
        }
        return
    }
    let mid: int = lo + ((hi - lo) >> 1)
    msort(a, tmp, lo, mid)
    msort(a, tmp, mid, hi)
    if a[mid - 1] <= a[mid] { return }
    var i: int = lo
    var j: int = mid
    var k: int = lo
    while i < mid and j < hi {
        if a[j] < a[i] {
            tmp[k] = a[j]
            j += 1
        } else {
            tmp[k] = a[i]
            i += 1
        }
        k += 1
    }
    while i < mid {
        tmp[k] = a[i]
        i += 1
        k += 1
    }
    while j < hi {
        tmp[k] = a[j]
        j += 1
        k += 1
    }
    for t in lo..hi { a[t] = tmp[t] }
}

@compile
fn fill(a: list[int], n: int) -> void {
    var s: int = 2025
    for i in 0..n {
        s = s *% 6364136223846793005 +% 1442695040888963407
        a[i] = (s >> 33) & 0x7FFFFFFF
    }
}

@compile
fn check(a: list[int], n: int) -> tuple[int, int] {
    var sum: int = 0
    var bad: int = 0
    for i in 0..n {
        sum += a[i] * (i % 7 + 1)
        if i > 0 and a[i - 1] > a[i] { bad += 1 }
    }
    return (sum, bad)
}

fn main() -> int {
    var a: list[int] = [0] * N
    var tmp: list[int] = [0] * N
    fill(a, N)
    msort(a, tmp, 0, N)
    let (sum, bad) = check(a, N)
    print(sum)
    print(bad)
    return 0
}
