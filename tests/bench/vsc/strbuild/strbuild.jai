#: vsc category=strings typed=annot
#: String building: append formatted items to one string with +=, then format and join 3.5M more pieces and measure both.
const ITEMS: int = 5000000
const PIECES: int = 3500000

fn main() -> int {
    var s: str = ""
    for i in 0..ITEMS {
        s += f"{i % 1000},"
    }
    var parts: list[str] = []
    for i in 0..PIECES { parts.push(f"item-{i}") }
    let joined: str = ";".join(parts)
    var commas: int = 0
    for part in s.split(",") { commas += 1 }
    print(s.len())
    print(commas)
    print(joined.len())
    print(joined.split(";").len())
    return 0
}
