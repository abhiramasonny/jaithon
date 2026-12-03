#: vsc category=data typed=annot
#: String-keyed map: word frequency over a generated 24M-word corpus (split, then dict counting).
const WORDS: int = 24000000
const VOCAB: int = 8192
const LETTERS: str = "abcdefghijklmnopqrstuvwxyz"

fn word_for(id: int) -> str {
    var s: str = "w"
    var x: int = id
    while true {
        s = s + LETTERS[x % 26]
        x = x // 26
        if x == 0 { break }
    }
    return s
}

fn main() -> int {
    var vocab: list[str] = []
    for id in 0..VOCAB { vocab.push(word_for(id)) }
    var parts: list[str] = []
    var s: int = 5
    for _i in 0..WORDS {
        s = s *% 6364136223846793005 +% 1442695040888963407
        let r: int = (s >> 33) & 0x7FFFFFFF
        let a: int = r % 8192
        let b: int = (r >> 13) % 8192
        parts.push(vocab[a * b // 8192])
    }
    let text: str = " ".join(parts)

    var counts: dict[str, int] = {}
    for w in text.split(" ") { counts[w] = counts.get(w, 0) + 1 }

    var total: int = 0
    var best: int = 0
    var sumsq: int = 0
    for (_k, v) in counts.items() {
        total += v
        if v > best { best = v }
        sumsq = (sumsq + v * v) % 1000000007
    }
    print(counts.len())
    print(total)
    print(best)
    print(sumsq)
    return 0
}
