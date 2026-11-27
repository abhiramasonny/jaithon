from std.str.chars import _chars
from std.str.text import common_prefix

#: Return the number of single-character edits that turn `a` into `b`.
#:
#: Insertions, deletions and substitutions cost one each. O(n*m) time,
#: O(min(n, m)) space.
#:
#: ```
#: levenshtein("kitten", "sitting")   # 3
#: ```
pub fn levenshtein(a: str, b: str) -> int {
    let source = _chars(a)
    let target = _chars(b)
    if source.len() == 0 { return target.len() }
    if target.len() == 0 { return source.len() }
    var previous = [column for column in 0..=target.len()]
    var current = [0 for _ in 0..=target.len()]
    for row in 1..=source.len() {
        current[0] = row
        for column in 1..=target.len() {
            let cost = source[row - 1] == target[column - 1] ? 0 : 1
            let step = min(current[column - 1] + 1, previous[column] + 1)
            current[column] = min(step, previous[column - 1] + cost)
        }
        let spare = previous
        previous = current
        current = spare
    }
    return previous[target.len()]
}

#: Return the edit distance between `a` and `b` allowing transpositions.
#:
#: This is the unrestricted Damerau-Levenshtein distance: insertion, deletion,
#: substitution and the swap of two adjacent characters each cost one, and the
#: result obeys the triangle inequality. O(n*m) time and space.
#:
#: ```
#: damerau_levenshtein("ca", "abc")   # 2
#: levenshtein("ca", "abc")           # 3
#: ```
pub fn damerau_levenshtein(a: str, b: str) -> int {
    let source = _chars(a)
    let target = _chars(b)
    let rows = source.len()
    let columns = target.len()
    if rows == 0 { return columns }
    if columns == 0 { return rows }
    let far = rows + columns
    let table = [[0 for _ in 0..=columns + 1] for _ in 0..=rows + 1]
    table[0][0] = far
    for row in 0..=rows {
        table[row + 1][0] = far
        table[row + 1][1] = row
    }
    for column in 0..=columns {
        table[0][column + 1] = far
        table[1][column + 1] = column
    }
    let last_row: dict[str, int] = {}
    for row in 1..=rows {
        var last_column = 0
        for column in 1..=columns {
            let swap_row = last_row.get(target[column - 1], 0)
            let swap_column = last_column
            var cost = 1
            if source[row - 1] == target[column - 1] {
                cost = 0
                last_column = column
            }
            let substitute = table[row][column] + cost
            let insert = table[row + 1][column] + 1
            let delete = table[row][column + 1] + 1
            let skipped = row - swap_row - 1 + (column - swap_column - 1)
            let transpose = table[swap_row][swap_column] + skipped + 1
            table[row + 1][column + 1] = min(min(substitute, insert), min(delete, transpose))
        }
        last_row[source[row - 1]] = row
    }
    return table[rows + 1][columns + 1]
}

#: Return the number of positions at which `a` and `b` differ.
#:
#: Raises `ValueError` when the lengths differ.
#:
#: ```
#: hamming("karolin", "kathrin")   # 3
#: ```
pub fn hamming(a: str, b: str) -> int {
    if a.len() != b.len() {
        throw ValueError(f"hamming distance needs equal lengths, got {a.len()} and {b.len()}")
    }
    let source = _chars(a)
    let target = _chars(b)
    var distance = 0
    for index in 0..source.len() {
        if source[index] != target[index] { distance += 1 }
    }
    return distance
}

#: Return the Jaro similarity of `a` and `b`, from 0.0 to 1.0.
#:
#: ```
#: jaro("abc", "abc")   # 1.0
#: jaro("abc", "xyz")   # 0.0
#: ```
pub fn jaro(a: str, b: str) -> float {
    let source = _chars(a)
    let target = _chars(b)
    let rows = source.len()
    let columns = target.len()
    if rows == 0 and columns == 0 { return 1.0 }
    if rows == 0 or columns == 0 { return 0.0 }
    var window = max(rows, columns) // 2 - 1
    if window < 0 { window = 0 }
    let source_hit = [false for _ in 0..rows]
    let target_hit = [false for _ in 0..columns]
    var matches = 0
    for index in 0..rows {
        let high = min(index + window + 1, columns)
        var probe = max(0, index - window)
        while probe < high {
            if not target_hit[probe] and source[index] == target[probe] {
                source_hit[index] = true
                target_hit[probe] = true
                matches += 1
                break
            }
            probe += 1
        }
    }
    if matches == 0 { return 0.0 }
    var transpositions = 0
    var cursor = 0
    for index in 0..rows {
        if not source_hit[index] { continue }
        while not target_hit[cursor] { cursor += 1 }
        if source[index] != target[cursor] { transpositions += 1 }
        cursor += 1
    }
    let matched = float(matches)
    let half = float(transpositions // 2)
    return (matched / rows + matched / columns + (matched - half) / matched) / 3.0
}

#: Return the Jaro-Winkler similarity of `a` and `b`, from 0.0 to 1.0.
#:
#: Boosts the Jaro score by a shared prefix of up to four characters, which
#: makes it the better choice for names and typo suggestions. The boost applies
#: only above the customary 0.7 threshold, and `scaling` is capped at 0.25 so
#: the result cannot exceed 1.0.
#:
#: ```
#: jaro_winkler("abc", "abc")   # 1.0
#: ```
pub fn jaro_winkler(a: str, b: str, scaling: float = 0.1) -> float {
    if scaling < 0.0 or scaling > 0.25 {
        throw ValueError(f"scaling must be between 0.0 and 0.25, got {scaling}")
    }
    let base = jaro(a, b)
    if base <= 0.7 { return base }
    let shared = min(common_prefix(a, b).len(), 4)
    return base + shared * scaling * (1.0 - base)
}

#: Return the longest sequence of characters appearing in both `a` and `b`.
#:
#: The characters need not be adjacent, only in order. O(n*m) time and space;
#: use `longest_common_substring` when the run must be contiguous.
#:
#: ```
#: longest_common_subsequence("abcde", "ace")   # "ace"
#: ```
pub fn longest_common_subsequence(a: str, b: str) -> str {
    let source = _chars(a)
    let target = _chars(b)
    let rows = source.len()
    let columns = target.len()
    let table = [[0 for _ in 0..=columns] for _ in 0..=rows]
    for row in 1..=rows {
        for column in 1..=columns {
            if source[row - 1] == target[column - 1] {
                table[row][column] = table[row - 1][column - 1] + 1
            } elif table[row - 1][column] >= table[row][column - 1] {
                table[row][column] = table[row - 1][column]
            } else {
                table[row][column] = table[row][column - 1]
            }
        }
    }
    let backwards: list[str] = []
    var row = rows
    var column = columns
    while row > 0 and column > 0 {
        if source[row - 1] == target[column - 1] {
            backwards.push(source[row - 1])
            row -= 1
            column -= 1
        } elif table[row - 1][column] >= table[row][column - 1] {
            row -= 1
        } else {
            column -= 1
        }
    }
    let out: list[str] = []
    var index = backwards.len() - 1
    while index >= 0 {
        out.push(backwards[index])
        index -= 1
    }
    return "".join(out)
}

#: Return the longest run of adjacent characters appearing in both `a` and `b`.
#:
#: Ties resolve to the earliest run in `a`. O(n*m) time, O(m) space.
#:
#: ```
#: longest_common_substring("badminton", "administer")   # "admin"
#: ```
pub fn longest_common_substring(a: str, b: str) -> str {
    let source = _chars(a)
    let target = _chars(b)
    let columns = target.len()
    var previous = [0 for _ in 0..=columns]
    var current = [0 for _ in 0..=columns]
    var best = 0
    var best_end = 0
    for row in 1..=source.len() {
        for column in 1..=columns {
            if source[row - 1] == target[column - 1] {
                current[column] = previous[column - 1] + 1
                if current[column] > best {
                    best = current[column]
                    best_end = row
                }
            } else {
                current[column] = 0
            }
        }
        let spare = previous
        previous = current
        current = spare
    }
    if best == 0 { return "" }
    return a[best_end - best:best_end]
}
