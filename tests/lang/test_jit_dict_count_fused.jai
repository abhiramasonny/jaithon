#: `d[k] = d.get(k, n) + c` -- the counting idiom -- from compiled code, which
#: runs as one leaf (jitDictAddStr) when the dict and the key are the same
#: locals both times, and falls into the ordinary get, add and store for
#: everything that leaf does not settle: a key that is not a string, a value
#: that is not an int, an add that overflows, a typed dict that refuses.
#:
#: Each helper is called more than JAI_JIT_THRESHOLD times so the
#: whole-function tier compiles it on call count alone; `JAITHON_NO_JIT=1`
#: runs the same file, and every answer is the interpreter's.
# jit-compiles: count_into, count_by, count_any, count_typed, count_two_dicts, bump_aug, count_key_rebound, count_dict_rebound
from std.test import assert_eq, assert_throws, assert_true

let CALLS = 100

fn count_into(counts: dict[str, int], words: list[str]) -> void {
    for w in words {
        counts[w] = counts.get(w, 0) + 1
    }
}

fn count_by(counts: dict[str, int], words: list[str]) -> void {
    for w in words {
        counts[w] = counts.get(w, 10) + 7
    }
}

fn count_any(counts: dict[any, any], keys: list[any]) -> void {
    for k in keys {
        counts[k] = counts.get(k, 0) + 1
    }
}

fn count_typed(counts: dict[str, int], words: list[str]) -> void {
    for w in words {
        counts[w] = counts.get(w, 0) + 2
    }
}

fn count_two_dicts(a: dict[str, int], b: dict[str, int], words: list[str]) -> void {
    for w in words {
        a[w] = b.get(w, 0) + 1
    }
}

pub fn test_values_and_keys_the_leaf_leaves_alone() -> void {
    var counts: dict[any, any] = {}
    counts["f"] = 1.5
    counts["s"] = "text"
    var call = 0
    while call < CALLS {
        count_any(counts, ["n", 4, (1, 2)])
        call += 1
    }
    assert_eq(counts["n"], CALLS)
    assert_eq(counts[4], CALLS)
    assert_eq(counts[1, 2], CALLS)
    #: A float value takes the ordinary add, which keeps it a float.
    count_any(counts, ["f"])
    assert_eq(counts["f"], 2.5)
    #: A string value takes the ordinary add, which raises what it raises.
    assert_throws(TypeError, fn() -> void {
        count_any(counts, ["s"])
    }, "str + int from a compiled body")
}

fn bump_aug(c: any, keys: list[any]) -> void {
    for k in keys {
        c[k] += 5
    }
}

fn count_while_walking(counts: dict[str, int]) -> void {
    for (k, _v) in counts.items() {
        counts[k] = counts.get(k, 0) + 1
    }
}

fn nonempty(s: str) -> bool {
    return s.len() > 0
}

#: The store's dict and key are read before its value, and a block inside the
#: value can rebind either local after a call has settled the stack: the
#: second pair of loads then reads something else, and the leaf, which uses
#: the second pair for both, would store to the wrong place.
fn count_key_rebound(d: dict, k: str) -> void {
    d[k] = (if nonempty(k) {
        k = "zz"
        d
    } else {
        d
    }).get(k, 0) + 1
}

fn count_dict_rebound(d: dict, other: dict, k: str) -> void {
    d[k] = (if nonempty(k) {
        d = other
        d
    } else {
        d
    }).get(k, 0) + 1
}
