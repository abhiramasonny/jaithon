#: vsc category=data typed=yes
#: In-place quicksort (median of three, insertion sort below 17 elements) of 5M generated ints.
const N: int = 5000000

@compile
fn quicksort(a: list[int], lo: int, hi: int) -> void {
    var l: int = lo
    var h: int = hi
    while h - l > 16 {
        let mid: int = l + ((h - l) >> 1)
        let x: int = a[l]
        let y: int = a[mid]
        let z: int = a[h]
        var p: int = y
        if x < y {
            if y < z { p = y } elif x < z { p = z } else { p = x }
        } else {
            if x < z { p = x } elif y < z { p = z } else { p = y }
        }
        var i: int = l
        var j: int = h
        while i <= j {
            while a[i] < p { i += 1 }
            while a[j] > p { j -= 1 }
            if i <= j {
                let t: int = a[i]
                a[i] = a[j]
                a[j] = t
                i += 1
                j -= 1
            }
        }
        if j - l < h - i {
            quicksort(a, l, j)
            l = i
        } else {
            quicksort(a, i, h)
            h = j
        }
    }
    for i in l + 1..h + 1 {
        let v: int = a[i]
        var j: int = i - 1
        while j >= l and a[j] > v {
            a[j + 1] = a[j]
            j -= 1
        }
        a[j + 1] = v
    }
}

@compile
fn fill(a: list[int], n: int) -> void {
    var s: int = 2024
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
    fill(a, N)
    quicksort(a, 0, N - 1)
    let (sum, bad) = check(a, N)
    print(sum)
    print(bad)
    return 0
}
