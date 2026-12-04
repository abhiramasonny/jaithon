#: vsc category=strings typed=annot
#: Regex-free substring search: count four non-self-overlapping patterns in a generated 16M-character text with str.count, repeated.
const CHUNKS: int = 2000000
const REPS: int = 4

fn main() -> int {
    let alphabet: list[str] = [
        "abcdbadc",
        "bcadcbda",
        "cdabacbd",
        "dacbdabc",
        "abdcadbc",
        "bdacbcad",
        "cabdbdca",
        "dbcaabcd",
    ]
    var parts: list[str] = []
    var s: int = 7
    for _i in 0..CHUNKS {
        s = s *% 6364136223846793005 +% 1442695040888963407
        parts.push(alphabet[(s >> 33 & 0x7FFFFFFF) % 8])
    }
    let text: str = "".join(parts)
    let needles: list[str] = ["abcd", "bcad", "cdab", "bdac"]
    var total: int = 0
    var hits: list[int] = [0, 0, 0, 0]
    for _r in 0..REPS {
        for k in 0..4 {
            let c: int = text.count(needles[k])
            hits[k] = c
            total += c
        }
    }
    print(text.len())
    for h in hits { print(h) }
    print(total)
    return 0
}
