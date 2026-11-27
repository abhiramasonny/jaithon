from std.test import Outcome, TestResult
from std.time import Duration

#: Serialise one result onto a single line for a parent process to parse.
#:
#: Tabs separate the fields and newlines inside a message or traceback are
#: escaped, because a failure's text is arbitrary and both characters occur in
#: real tracebacks.
fn _escape_field(text: str) -> str {
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")
}

fn _unescape_field(text: str) -> str {
    var out = ""
    var index = 0
    while index < text.len() {
        let ch = text[index]
        if ch == "\\" and index + 1 < text.len() {
            let next = text[index + 1]
            if next == "n" { out += "\n" } elif next == "t" { out += "\t" } else { out += next }
            index += 2
            continue
        }
        out += ch
        index += 1
    }
    return out
}

fn _outcome_code(outcome: Outcome) -> str {
    if outcome == Outcome.Passed { return "P" }
    if outcome == Outcome.Failed { return "F" }
    if outcome == Outcome.Errored { return "E" }
    return "S"
}

fn _outcome_of(code: str) -> Outcome {
    if code == "P" { return Outcome.Passed }
    if code == "F" { return Outcome.Failed }
    if code == "E" { return Outcome.Errored }
    return Outcome.Skipped
}

pub fn _emit_shard(results: list[TestResult]) -> void {
    for result in results {
        let fields = [
            _outcome_code(result.outcome),
            str(result.duration.to_nanos()),
            _escape_field(result.suite),
            _escape_field(result.name),
            _escape_field(result.message),
            _escape_field(result.trace),
        ]
        print("@@R " + "\t".join(fields))
    }
}

pub fn _parse_shard(text: str) -> list[TestResult] {
    let results: list[TestResult] = []
    for line in text.split("\n") {
        if not line.starts_with("@@R ") { continue }
        let fields = line[4:].split("\t")
        if fields.len() < 6 { continue }
        results.push(
            TestResult(
                _unescape_field(fields[3]),
                _unescape_field(fields[2]),
                _outcome_of(fields[0]),
                Duration(int(fields[1])),
                _unescape_field(fields[4]),
                _unescape_field(fields[5])
            )
        )
    }
    return results
}
