#: Int-keyed dict reads, `get`, stores, `in` and the two counting idioms from
#: compiled code, through the int leaves (jitDictGetInt and its kin). They
#: answer only from an entry holding that very int; a hash-equal key of
#: another kind -- the float equal to it, which hashes the same and compares
#: equal -- is the general path's to judge, through the descriptor call.
#:
#: Each helper is called more than JAI_JIT_THRESHOLD times so the
#: whole-function tier compiles it on call count alone; `JAITHON_NO_JIT=1`
#: runs the same file, and every answer is the interpreter's.
# jit-compiles: int_count, int_get_sum, int_index_sum, int_members, int_store, int_aug
from std.test import assert_eq, assert_throws, assert_true

let CALLS = 100

fn int_count(counts: dict[int, int], xs: list[int]) -> void {
    for x in xs {
        counts[x] = counts.get(x, 0) + 1
    }
}

fn int_get_sum(d: dict[int, int], xs: list[int]) -> int {
    var t = 0
    for x in xs {
        t += d.get(x, 100)
    }
    return t
}

fn int_index_sum(d: dict[int, int], xs: list[int]) -> int {
    var t = 0
    for x in xs {
        t += d[x]
    }
    return t
}

fn int_members(d: dict[int, int], xs: list[int]) -> int {
    var n = 0
    for x in xs {
        if x in d { n += 1 }
        if x not in d { n += 10 }
    }
    return n
}

fn int_store(d: dict[int, int], xs: list[int]) -> void {
    for x in xs {
        d[x] = x * 2
    }
}

fn int_aug(d: dict[int, int], xs: list[int]) -> void {
    for x in xs {
        d[x] += 3
    }
}

pub fn test_augmented_add() -> void {
    var d = {5: 0, 6: 1}
    var call = 0
    while call < CALLS {
        int_aug(d, [5, 6, 5])
        call += 1
    }
    assert_eq(d[5], 6 * CALLS)
    assert_eq(d[6], 1 + 3 * CALLS)
    assert_throws(KeyError, fn() -> void { int_aug(d, [7]) }, "`+=` on a missing int key")
}
