#: Calls whose result is `T?`, a `str?`, or an instance of a class the call
#: site has seen more than one of, inside compiled loops.
#:
#: The tier used to refuse every one of these: a nullable instance whose
#: shape had not stayed fixed, a nullable string, and any instance whose class
#: had fallen out of the shape cache. Each now reaches the stack under a guard
#: (null-or-shape, null-or-object, or object-is-instance), so what matters
#: here is that the guards are right when they fire. Every helper is called
#: past the threshold with one kind of result first and the other after, so
#: the flip happens in compiled code, not while feedback is still gathered.
# jit-compiles: nr_sum_pick, nr_count_nulls, nr_sum_either, nr_label_hits, nr_free_pick_sum, nr_label_length, nr_dict_value_sum
from std.test import assert_eq, assert_true

class NrFoo {
    pub var v: int

    pub fn init(self, v: int) -> void {
        self.v = v
    }

    pub fn value(self) -> int {
        return self.v
    }
}

class NrBar {
    pub var v: int

    pub fn init(self, v: int) -> void {
        self.v = v
    }

    pub fn value(self) -> int {
        return self.v * 10
    }
}

class NrBox {
    pub var foo: NrFoo
    pub var bar: NrBar
    pub var null_every: int
    pub var bar_every: int

    pub fn init(self) -> void {
        self.foo = NrFoo(3)
        self.bar = NrBar(4)
        self.null_every = 0
        self.bar_every = 0
    }

    pub fn pick(self, i: int) -> NrFoo? {
        if self.null_every > 0 and i % self.null_every == 0 { return null }
        return self.foo
    }

    pub fn either(self, i: int) -> any {
        if self.bar_every > 0 and i % self.bar_every == 0 { return self.bar }
        return self.foo
    }

    pub fn label(self, i: int) -> str? {
        if self.null_every > 0 and i % self.null_every == 0 { return null }
        if i % 2 == 0 { return "even" }
        return "odd"
    }
}

fn nr_free_pick(box: NrBox, i: int) -> NrFoo? {
    if box.null_every > 0 and i % box.null_every == 0 { return null }
    return box.foo
}

fn nr_sum_pick(box: NrBox, n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        let r = box.pick(i)
        if r != null { s += r.v }
        i += 1
    }
    return s
}

fn nr_count_nulls(box: NrBox, n: int) -> int {
    var c = 0
    var i = 0
    while i < n {
        if box.pick(i) is null { c += 1 }
        i += 1
    }
    return c
}

fn nr_sum_either(box: NrBox, n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        s += box.either(i).value()
        i += 1
    }
    return s
}

fn nr_label_hits(box: NrBox, n: int) -> int {
    var hits = 0
    var i = 0
    while i < n {
        if box.label(i) == "even" { hits += 1 }
        if box.label(i) == null { hits += 100 }
        if box.label(i) is null { hits += 10000 }
        i += 1
    }
    return hits
}

fn nr_free_pick_sum(box: NrBox, n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        let r = nr_free_pick(box, i)
        if r is not null { s += r.value() }
        i += 1
    }
    return s
}

fn nr_dict_value_sum(d: dict[str, NrFoo], keys: list[str]) -> int {
    var s = 0
    var i = 0
    while i < keys.len() {
        if d.get(keys[i]) is not null { s += d.get(keys[i]).value() }
        i += 1
    }
    return s
}

fn nr_label_length(box: NrBox, i: int) -> int {
    return box.label(i).len()
}

fn expected_pick_sum(null_every: int, n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        if null_every == 0 or i % null_every != 0 { s += 3 }
        i += 1
    }
    return s
}

fn test_an_instance_result_that_starts_returning_null() -> void {
    let box = NrBox()
    var round = 0
    while round < 200 {
        assert_eq(nr_sum_pick(box, 20), 60)
        assert_eq(nr_free_pick_sum(box, 20), 60)
        round += 1
    }
    box.null_every = 3
    round = 0
    while round < 200 {
        assert_eq(nr_sum_pick(box, 20), expected_pick_sum(3, 20))
        assert_eq(nr_free_pick_sum(box, 20), expected_pick_sum(3, 20))
        round += 1
    }
}

fn test_a_null_result_that_starts_returning_an_instance() -> void {
    let box = NrBox()
    box.null_every = 1
    var round = 0
    while round < 200 {
        assert_eq(nr_count_nulls(box, 20), 20)
        round += 1
    }
    box.null_every = 4
    round = 0
    while round < 200 {
        assert_eq(nr_count_nulls(box, 20), 5)
        round += 1
    }
    box.null_every = 0
    assert_eq(nr_count_nulls(box, 20), 0)
}

fn test_a_result_that_flips_between_two_classes() -> void {
    let box = NrBox()
    var round = 0
    while round < 200 {
        assert_eq(nr_sum_either(box, 20), 60)
        round += 1
    }
    box.bar_every = 2
    round = 0
    while round < 200 {
        assert_eq(nr_sum_either(box, 20), 10 * 3 + 10 * 40)
        round += 1
    }
    box.bar_every = 1
    assert_eq(nr_sum_either(box, 20), 20 * 40)
}

fn test_a_nullable_string_result_compares_by_value_and_with_null() -> void {
    let box = NrBox()
    var round = 0
    while round < 200 {
        assert_eq(nr_label_hits(box, 20), 10)
        round += 1
    }
    box.null_every = 5
    round = 0
    while round < 200 {
        assert_eq(nr_label_hits(box, 20), 8 + 4 * 10100)
        round += 1
    }
}

fn test_a_null_string_receiver_raises_rather_than_crashing() -> void {
    let box = NrBox()
    var i = 1
    var total = 0
    while i < 400 {
        total += nr_label_length(box, i)
        i += 1
    }
    assert_true(total > 0, "the labels had no length")
    box.null_every = 7
    var raised = false
    try {
        nr_label_length(box, 7)
    } catch e: Error {
        raised = true
    }
    assert_true(raised, "a null string receiver did not raise")
}

fn test_a_builtin_whose_result_is_an_instance_or_null() -> void {
    var d: dict[str, NrFoo] = {}
    d["a"] = NrFoo(1)
    d["b"] = NrFoo(2)
    let present = ["a", "b", "a"]
    let mixed = ["a", "zz", "b", "yy"]
    var round = 0
    while round < 200 {
        assert_eq(nr_dict_value_sum(d, present), 4)
        round += 1
    }
    round = 0
    while round < 200 {
        assert_eq(nr_dict_value_sum(d, mixed), 3)
        round += 1
    }
}
