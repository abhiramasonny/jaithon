#: vsc category=strings typed=yes
#: Tokenizer for a toy language (identifiers, keywords, numbers, operators, comments) over a generated 2.5 MB source held as bytes, run 200 times.
const STATEMENTS: int = 40000
const REPS: int = 200

fn generate() -> bytes {
    var parts: list[str] = []
    var s: int = 77
    for i in 0..STATEMENTS {
        s = s *% 6364136223846793005 +% 1442695040888963407
        let r: int = s >> 33 & 0x7FFFFFFF
        let k: int = r % 4
        if k == 0 {
            parts.push(f"let v{i % 997} = (a{r % 31} + {r % 1000}) * f{r % 17}(x, {r % 91});\n")
        } elif k == 1 {
            parts.push(
                f"if v{r % 997} <= {r % 5000} {{ w{r % 13} = w{r % 13} + 1; }} // note {i}\n"
            )
        } elif k == 2 {
            parts.push(f"while n{r % 7} >= {r % 77} {{ n{r % 7} = n{r % 7} - 3; }}\n")
        } else {
            parts.push(f"  total_{r % 211} == value_{r % 53} / {r % 9}.{r % 100}; // c\n")
        }
    }
    return bytes("".join(parts))
}

@compile
fn is_ident_start(c: int) -> bool {
    return c >= 97 and c <= 122 or c >= 65 and c <= 90 or c == 95
}

@compile
fn is_digit(c: int) -> bool {
    return c >= 48 and c <= 57
}

@compile
fn tokenize(b: bytes, counts: list[int]) -> tuple[int, int] {
    let n: int = b.len()
    var i: int = 0
    var hash: int = 0
    var numsum: int = 0
    while i < n {
        let c: int = b[i]
        if c == 32 or c == 10 {
            i += 1
        } elif c == 47 and i + 1 < n and b[i + 1] == 47 {
            while i < n and b[i] != 10 { i += 1 }
        } elif is_ident_start(c) {
            let start: int = i
            var h: int = 0
            while i < n and (is_ident_start(b[i]) or is_digit(b[i])) {
                h = h * 31 + b[i] & 0xFFFFFFFF
                i += 1
            }
            let len: int = i - start
            var kw: bool = false
            if len == 3 and b[start] == 108 and b[start + 1] == 101 and b[start + 2] == 116 {
                kw = true
            }
            if len == 2 and b[start] == 105 and b[start + 1] == 102 { kw = true }
            if len == 5 and
                b[start] == 119 and
                b[start + 1] == 104 and
                b[start + 2] == 105 and
                b[start + 3] == 108 and
                b[start + 4] == 101 {
                kw = true
            }
            if kw {
                counts[0] += 1
            } else {
                counts[1] += 1
                hash = hash * 31 + h & 0xFFFFFFFF
            }
        } elif is_digit(c) {
            var v: int = 0
            while i < n and is_digit(b[i]) {
                v = v * 10 + (b[i] - 48)
                i += 1
            }
            if i + 1 < n and b[i] == 46 and is_digit(b[i + 1]) {
                i += 1
                while i < n and is_digit(b[i]) { i += 1 }
                counts[3] += 1
            } else {
                counts[2] += 1
            }
            numsum = numsum + v & 0xFFFFFFFF
        } else {
            if (c == 61 or c == 60 or c == 62) and i + 1 < n and b[i + 1] == 61 {
                i += 2
            } else {
                i += 1
            }
            counts[4] += 1
        }
    }
    return (hash, numsum)
}

fn main() -> int {
    let src: bytes = generate()
    var counts: list[int] = [0, 0, 0, 0, 0]
    var hash: int = 0
    var numsum: int = 0
    for _r in 0..REPS {
        let (h, ns) = tokenize(src, counts)
        hash = hash + h & 0xFFFFFFFF
        numsum = numsum + ns & 0xFFFFFFFF
    }
    print(src.len())
    for c in counts { print(c) }
    print(hash)
    print(numsum)
    return 0
}
