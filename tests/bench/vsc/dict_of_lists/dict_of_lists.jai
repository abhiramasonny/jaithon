#: vsc category=dynamic typed=dyn
#: Dict of lists: group 8M generated values under 200k int keys, sort every group, take median and extremes, build a size histogram.
const N: int = 8000000
const K: int = 200000

fn main() -> int {
    var groups = {}
    var s = 11
    for _i in 0..N {
        s = s *% 6364136223846793005 +% 1442695040888963407
        let r = (s >> 33) & 0x7FFFFFFF
        let k = r % K
        let v = (r >> 11) % 1000
        if k in groups {
            groups[k].push(v)
        } else {
            groups[k] = [v]
        }
    }
    var medians = 0
    var extremes = 0
    var total = 0
    var biggest = 0
    var hist = {}
    for (k, lst) in groups.items() {
        lst.sort()
        let n = lst.len()
        medians += lst[n // 2]
        extremes += lst[0] * 3 + lst[n - 1]
        for v in lst { total += v }
        if n > biggest { biggest = n }
        hist[n] = hist.get(n, 0) + 1
    }
    var spread = 0
    for (size, count) in hist.items() { spread += size * count * (size % 7 + 1) }
    print(groups.len())
    print(medians)
    print(extremes)
    print(total)
    print(biggest)
    print(spread)
    return 0
}
