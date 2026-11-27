# Shared constants, the Node statement tree, and the Probe and Program renderers for progen.
import copy

WARM_DEFAULT = 1500

TRIP_BUDGET = 2000

TRY_CALL_RATE = 0.3

DEOPT_CALL_RATE = 0.3

SELF_CALL_RATE = 0.3

LABELLED_ITER_RATE = 0.3

EDGE_INTS = [
    0, 1, -1, 2, 3, 7, 63, 64, 65, 255, 256, 1023, 65535, 65536,
    2147483647, -2147483648, 2147483648, 4294967295,
    4611686018427387904, 9223372036854775807, -9223372036854775808,
]

SMALL_INTS = [0, 1, 2, 3, 5, 7, 11, 16, 31, 100, 999, -1, -2, -7, -100]

FLOAT_LITS = ["0.0", "1.0", "0.5", "2.0", "-1.5", "3.25", "1e10", "-0.125",
              "1e-8", "100.0", "0.1", "-2.75"]

STR_LITS = ['""', '"a"', '"bc"', '"xyz"', '"jai"', '"0"', '"-"', '" "']

CMPS = ["==", "!=", "<", "<=", ">", ">="]

CLASS_METHODS = ["kind", "geta", "twice", "bump", "step"]

STEP_MOD = 1000003


SINK_MOD = 1000003

SINK_RATE = 0.6


def step_method(term):
    """`step`'s source, given the per-class term it folds in."""
    return (f"    pub fn step(self, x: int) -> int {{"
            f" return (x % {STEP_MOD} + {term}) % {STEP_MOD} }}")

COMMON_API = {"ctor": None, "int_methods": list(CLASS_METHODS), "fields": [],
              "float_field": False, "opt_int": None, "inst_field": None,
              "ops": False, "static": None, "maybe": False, "me": False,
              "mix": False, "walk": False, "base": None, "subs": [],
              "inst_type": None}


class Node:
    """One statement, possibly with nested blocks.

    `parts` interleaves literal lines at this node's own indent with lists one
    level deeper, which is enough for if/elif/else and for any loop. A list may
    hold Nodes or plain strings, and the difference is the whole safety story:
    THE SHRINKER DELETES NODES AND NEVER STRINGS, so anything a reduction must
    not be able to remove goes in as a string.

    A loop's counter increment is the case that matters. Written as a child
    Node it is deletable, and deleting it turns

        while w < 40 {
            w = w + 1          <- gone
            ...
        }

    into a program that never terminates -- which the runner then sees as a
    timeout under some configurations and not others, reads as a divergence,
    and adopts. That happened: a shrink ran twenty-five minutes on an infinite
    loop it had just created. As a string the line is part of the loop and no
    reduction can separate them.
    """

    __slots__ = ("parts",)

    def __init__(self, *parts):
        self.parts = list(parts)

    def blocks(self):
        return [p for p in self.parts if isinstance(p, list)]

    def render(self, out, depth):
        pad = "    " * depth
        for part in self.parts:
            if isinstance(part, str):
                out.append(pad + part)
            else:
                for kid in part:
                    if isinstance(kid, str):
                        out.append(pad + "    " + kid)
                    else:
                        kid.render(out, depth + 1)


MIX_RETURN_PAIRS = [
    ("1.5", '"s"'),
    ("true", "null"),
    ("7", '"t"'),
    ("2.25", "null"),
    ("[1, 2]", "9"),
    ('"u"', "null"),
    ("0.5", "3"),
    ("false", '"v"'),
    ("[3]", "null"),
    ("1.0", "true"),
]


def line(text):
    return Node(text)


def int_lit(v):
    """Source for an integer constant.

    `-9223372036854775808` is not a literal the front end takes in every
    position: the magnitude is read first, and 9223372036854775808 does not
    fit, so `x - -9223372036854775808` is rejected outright (E0005) while
    `-9223372036854775808 - x` is fine. A program that fails to compile fails
    the same way under all six configurations, so it is not a false positive
    -- it is worse, a seed that tests nothing. The most negative int is
    therefore written as the expression that reaches it.
    """
    if v == -9223372036854775808:
        return "(-9223372036854775807 -% 1)"
    return str(v)


class Probe:
    """One function full of generated statements.

    A program carries several rather than one big one, because a single
    unsupported construct stops the whole-function tier for the WHOLE function
    it appears in. With one 9-statement `probe` per program that tier reached
    it 6 times in 60; split into four short ones, whatever blocks the third
    leaves the other three compiling, and a divergence names its function
    before the shrinker starts.
    """

    def __init__(self, name):
        self.name = name
        self.body = []
        self.use_dict = False

    def render(self, out):
        out.append(f"fn {self.name}(n: int) -> str {{")
        out.append("    var acc = 0")
        out.append("    var a0 = 0")
        out.append("    var a1 = 0")
        out.append("    var f = 0.5")
        out.append('    var text = ""')
        out.append("    var xs = [1, 2, 3]")
        if self.use_dict:
            out.append('    var d = {"k": 1}')
        for node in self.body:
            node.render(out, 1)
        extra = " +% d.len()" if self.use_dict else ""
        out.append("    let z = acc *% 31 +% (a0 *% 7) +% a1 +% text.len()"
                   " +% sfold(text) +% lfold(xs)" + extra)
        out.append('    return f"{z}|{f}"')
        out.append("}")


class Program:
    """A generated program, kept as parts the shrinker can drop one at a time."""

    def __init__(self, seed, warm):
        self.seed = seed
        self.warm = warm
        self.classes = []
        self.helpers = []
        self.probes = []

    def clone(self):
        dup = Program(self.seed, self.warm)
        dup.classes = list(self.classes)
        dup.helpers = list(self.helpers)
        dup.probes = copy.deepcopy(self.probes)
        return dup

    def render(self):
        out = []
        out.append(f"#: Generated by tests/fuzz/progen.py --seed {self.seed}"
                   f" --warm {self.warm}. Do not edit.")
        out.append("")
        for block in self.classes:
            out.append(block.rstrip())
            out.append("")
        out.append("fn sfold(s: str) -> int {")
        out.append("    var h = 0")
        out.append("    var j = 0")
        out.append("    while j < s.len() {")
        out.append("        h = h *% 131 +% ord(s[j])")
        out.append("        j = j + 1")
        out.append("    }")
        out.append("    return h")
        out.append("}")
        out.append("")
        out.append("fn lfold(v: list) -> int {")
        out.append("    var h = 0")
        out.append("    for x in v { h = h *% 31 +% x }")
        out.append("    return h")
        out.append("}")
        out.append("")
        for block in self.helpers:
            out.append(block.rstrip())
            out.append("")
        for probe in self.probes:
            probe.render(out)
            out.append("")
        out.append("fn main() -> void {")
        out.append("    var h = 0")
        out.append('    var tail = ""')
        out.append("    var i = 0")
        out.append(f"    while i < {self.warm} {{")
        for k, probe in enumerate(self.probes):
            out.append(f"        let r{k} = {probe.name}(i)")
            out.append(f"        h = h *% 1000003 +% sfold(r{k})")
        joined = ' + "/" + '.join(f"r{k}" for k in range(len(self.probes)))
        if joined:
            out.append(f"        if i >= {max(0, self.warm - 3)} "
                       '{ tail = tail + ' + joined + ' + ";" }')
        out.append("        i = i + 1")
        out.append("    }")
        out.append('    print(f"{h}|{tail}")')
        out.append("}")
        return "\n".join(out) + "\n"
