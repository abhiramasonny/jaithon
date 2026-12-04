#: vsc category=strings typed=annot
#: Generate a ~20 MB JSON document (array of records with nested object and tag arrays), parse it with std.json, sum fields.
import std.json as json

const RECORDS: int = 100000

fn record(i: int) -> str {
    var tags: list[str] = []
    for t in 0..2 + i % 3 { tags.push("\"t" + str((i + t * 7) % 50) + "\"") }
    let ok: str = if i % 3 == 0 { "true" } else { "false" }
    var s: str = "{\"id\":" +
        str(i) +
        ",\"name\":\"user_" +
        str(i) +
        "\",\"score\":" +
        str(i * 37 % 1000)
    s += ",\"ok\":" + ok + ",\"tags\":[" + ",".join(tags) + "],\"pos\":{\"x\":" + str(i % 1000)
    s += ",\"y\":" + str(i * 7 % 1000) + "},\"note\":\"" + "lorem ipsum dolor sit amet " * 3 + "\"}"
    return s
}

fn main() -> int {
    var recs: list[str] = []
    for i in 0..RECORDS { recs.push(record(i)) }
    let doc: str = "[" + ",".join(recs) + "]"
    let root = json.parse(doc)
    var score: int = 0
    var pos: int = 0
    var oks: int = 0
    var tags: int = 0
    for r in root {
        score += r["score"]
        pos += r["pos"]["x"] + r["pos"]["y"]
        if r["ok"] { oks += 1 }
        tags += r["tags"].len()
    }
    print(doc.len())
    print(root.len())
    print(score)
    print(pos)
    print(oks)
    print(tags)
    return 0
}
