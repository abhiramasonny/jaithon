#!/usr/bin/env python3
"""Differential fuzzer for the typed tier: random fully typed `@compile` programs must print
exactly what the interpreter prints, under the arm64 backend and the C backend; random
`@kernel` programs over float32, i32 and vec3 must leave the same bits on the GPU and the CPU.

Each program has a few typed functions (int, float and bool scalars, list[float] and
list[int] views, loops, branches, early returns, calls between them) and a `@compile`
main whose typed loops the tier outlines. Arguments are chosen to hit the guards too:
short lists, negative and out-of-range indices, zero divisors, values near overflow, and
the same list passed twice. Functions also take float32 scalars and `list[f32]` buffers (native
single-precision arithmetic, rounded per operation in the interpreter too), and some are
`@ieee`, where NaN compares false and division by zero gives infinities on both sides.
Some programs move the first functions into a `helpers` module
that main imports, so compiled code calls compiled code of another module. Every call is wrapped so an exception prints its class and
message, and every list is printed afterwards, so a trap that loses a store shows up.
Every third seed is an object program instead (`progen_tier_obj.py`): a class hierarchy,
instances, lists of instances and int-keyed dicts, with their compile rate reported apart.

    python3 tests/fuzz/tier_differential.py                 # 150 programs
    python3 tests/fuzz/tier_differential.py --count 1000
    python3 tests/fuzz/tier_differential.py --seed 42 --keep

Modes: `interp` (JAITHON_TIER=0, the reference), `tier` (arm64), `c` (the tier's C backend
through clang). A program the tier compiled nothing from still counts as agreeing, but the
run fails when fewer than --min-rate of the `@compile` functions compiled.
"""

import argparse
import concurrent.futures
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from progen_tier_obj import ObjGen  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JAITHON = os.environ.get("JAITHON", os.path.join(ROOT, "jaithon"))

MODES = [
    ("interp", {"JAITHON_TIER": "0"}),
    ("tier", {"JAITHON_TIER_REPORT": "1"}),
    ("direct", {"JAITHON_TIER_INLINE": "0"}),
    ("c", {"JAITHON_TIER_BACKEND": "c", "JAITHON_TIER_REPORT": "1"}),
]

INT, FLOAT, BOOL, LF, LI = "int", "float", "bool", "list[float]", "list[int]"
F32, LG = "f32", "list[f32]"
BY = "bytes"


class Gen:
    def __init__(self, rng):
        self.r = rng
        self.fns = []
        self.depth = 0
        self.serial = 0
        self.helpers = None
        self.ieee = False

    def fresh(self, stem):
        self.serial += 1
        return f"{stem}{self.serial}"

    def pick(self, xs):
        return self.r.choice(xs)

    def int_lit(self):
        r = self.r.random()
        if r < 0.7:
            return str(self.r.randint(-9, 20))
        if r < 0.85:
            return str(self.r.randint(-1000, 1000))
        return self.pick(["4611686018427387904", "9223372036854775807", "3037000500"])

    def lit(self, ty):
        if ty == INT:
            return self.int_lit()
        if ty == BOOL:
            return self.pick(["true", "false"])
        return self.float_lit()

    def float_lit(self):
        return self.pick(
            ["0.0", "0.5", "1.0", "-1.5", "2.25", "3.0", "0.125", "-0.75", "10.0", "0.1", "1e-39", "3.4e38"]
        )

    def expr(self, ty, scope, d=0):
        ints = [n for n, t in scope if t == INT]
        floats = [n for n, t in scope if t == FLOAT]
        bools = [n for n, t in scope if t == BOOL]
        lfs = [n for n, t in scope if t == LF]
        lis = [n for n, t in scope if t == LI]
        bys = [n for n, t in scope if t == BY]
        f32s = [n for n, t in scope if t == F32]
        lgs = [n for n, t in scope if t == LG]
        r = self.r.random()
        deep = d >= 3
        if ty == F32:
            if deep or r < 0.25:
                return self.pick(f32s) if f32s and self.r.random() < 0.7 else self.float_lit()
            if r < 0.6:
                op = self.pick(["+", "-", "*", "/", "*", "+"])
                other = self.expr(F32, scope, d + 1) if self.r.random() < 0.85 else str(self.r.randint(-3, 9))
                return f"({self.expr(F32, scope, d + 1)} {op} {other})"
            if r < 0.72 and lgs:
                return f"{self.pick(lgs)}[{self.index(scope, d)}]"
            if r < 0.78:
                return f"sqrt({'abs(' if not self.ieee else '('}{self.expr(F32, scope, d + 1)}))"
            if r < 0.83:
                return f"{self.pick(['min', 'max'])}({self.expr(F32, scope, d + 1)}, {self.expr(F32, scope, d + 1)})"
            if r < 0.88:
                return f"-{self.expr(F32, scope, d + 1)}"
            if r < 0.92:
                return f"{self.pick(['sin', 'cos', 'atan', 'exp'])}({self.expr(F32, scope, d + 1)})"
            if r < 0.96 and floats:
                return self.pick(floats)
            return self.call(F32, scope, d)
        if ty == INT:
            if deep or r < 0.25:
                return (
                    self.pick(ints)
                    if ints and self.r.random() < 0.7
                    else self.int_lit()
                )
            if r < 0.6:
                op = self.pick(["+", "-", "*", "+", "-", "//", "%", "&", "|", "^"])
                return f"({self.expr(INT, scope, d + 1)} {op} {self.expr(INT, scope, d + 1)})"
            if r < 0.68:
                return f"({self.expr(INT, scope, d + 1)} {self.pick(['<<', '>>'])} {self.r.randint(0, 5)})"
            if r < 0.3 and bys and self.r.random() < 0.3:
                b = self.pick(bys)
                return self.pick([f"{b}[{self.index(scope, d)}]", f"len({b})"])
            if r < 0.78 and lis:
                return f"{self.pick(lis)}[{self.index(scope, d)}]"
            if r < 0.84:
                return f"int({self.expr(FLOAT, scope, d + 1)})"
            if r < 0.87:
                return f"abs({self.expr(INT, scope, d + 1)})"
            if r < 0.9:
                a = self.expr(INT, scope, d + 1)
                b = self.expr(INT, scope, d + 1)
                return f"{self.pick(['min', 'max'])}({a}, {b})"
            if r < 0.94 and lis:
                return f"len({self.pick(lis)})"
            if r < 0.96:
                fn = self.pick(
                    ["popcount", "popcount32", "clz", "ctz", "wrap_u32", "wrap_i32"]
                )
                return f"{fn}({self.expr(INT, scope, d + 1)})"
            if r < 0.98:
                fn = self.pick(["rotl", "rotr", "rotl32", "rotr32", "ushr"])
                return f"{fn}({self.expr(INT, scope, d + 1)}, {self.expr(INT, scope, d + 1)})"
            return self.call(INT, scope, d)
        if ty == FLOAT:
            if deep or r < 0.25:
                return (
                    self.pick(floats)
                    if floats and self.r.random() < 0.7
                    else self.float_lit()
                )
            if r < 0.6:
                op = self.pick(["+", "-", "*", "/", "*"])
                return f"({self.expr(FLOAT, scope, d + 1)} {op} {self.expr(FLOAT, scope, d + 1)})"
            if r < 0.72 and lfs:
                return f"{self.pick(lfs)}[{self.index(scope, d)}]"
            if r < 0.76 and (f32s or lgs):
                return self.expr(F32, scope, d + 1)
            if r < 0.8:
                return f"float({self.expr(INT, scope, d + 1)})"
            if r < 0.86:
                return f"sqrt(abs({self.expr(FLOAT, scope, d + 1)}))"
            if r < 0.9:
                return f"{self.pick(['min', 'max'])}({self.expr(FLOAT, scope, d + 1)}, {self.expr(FLOAT, scope, d + 1)})"
            if r < 0.94:
                return f"-{self.expr(FLOAT, scope, d + 1)}"
            if r < 0.97:
                fn = self.pick(
                    ["sin", "cos", "tan", "exp", "log", "asin", "acos", "atan"]
                )
                return f"{fn}({self.expr(FLOAT, scope, d + 1)})"
            if r < 0.98:
                return f"atan2({self.expr(FLOAT, scope, d + 1)}, {self.expr(FLOAT, scope, d + 1)})"
            return self.call(FLOAT, scope, d)
        if deep or r < 0.2:
            return (
                self.pick(bools)
                if bools and self.r.random() < 0.6
                else self.pick(["true", "false"])
            )
        if r < 0.6:
            t = self.pick([INT, FLOAT, F32] if f32s or lgs else [INT, FLOAT])
            op = self.pick(["<", "<=", ">", ">=", "==", "!="])
            return f"({self.expr(t, scope, d + 1)} {op} {self.expr(t, scope, d + 1)})"
        if r < 0.8:
            return f"({self.expr(BOOL, scope, d + 1)} {self.pick(['and', 'or'])} {self.expr(BOOL, scope, d + 1)})"
        return f"not {self.expr(BOOL, scope, d + 1)}"

    def index(self, scope, d):
        ints = [n for n, t in scope if t == INT]
        r = self.r.random()
        if r < 0.4 and ints:
            return self.pick(ints)
        if r < 0.7:
            return str(self.r.randint(-2, 6))
        return f"({self.pick(ints) if ints else '0'} + {self.r.randint(-1, 3)})"

    def call(self, ty, scope, d):
        cands = [f for f in self.fns if f[2] == ty]
        if not cands or d >= 2:
            return self.lit(ty)
        name, params, _ret = self.pick(cands)
        args = []
        for pty in params:
            if pty in (LF, LI, BY, LG):
                lists = [n for n, t in scope if t == pty]
                if not lists:
                    return self.lit(ty)
                args.append(self.pick(lists))
            else:
                args.append(self.expr(pty, scope, d + 2))
        return f"{name}({', '.join(args)})"

    def block(self, scope, ret, ind, n, in_loop):
        lines = []
        scope = list(scope)
        for _ in range(n):
            lines += self.stmt(scope, ret, ind, in_loop)
        return lines

    def stmt(self, scope, ret, ind, in_loop):
        pad = "    " * ind
        r = self.r.random()
        mut = [
            (n, t) for n, t in scope if t in (INT, FLOAT, BOOL, F32) and n.startswith("v")
        ]
        lists = [(n, t) for n, t in scope if t in (LF, LI, LG)]
        if self.r.random() < 0.08:
            t = self.pick([LF, LI])
            et = FLOAT if t == LF else INT
            name = self.fresh("loc")
            if self.r.random() < 0.5:
                items = ", ".join(
                    self.expr(et, scope, 2) for _ in range(self.r.randint(1, 5))
                )
                init = f"[{items}]"
            elif self.r.random() < 0.5:
                init = f"[{self.expr(et, scope, 2)}] * {self.r.randint(0, 9)}"
            else:
                cv = self.fresh("c")
                lo = self.r.randint(-2, 3)
                hi = lo + self.r.randint(0, 9)
                it = f"{lo}..{hi}" if self.r.random() < 0.7 else f"range({lo}, {hi})"
                body = self.expr(et, scope + [(cv, INT)], 2)
                init = f"[{body} for {cv} in {it}]"
            scope.append((name, t))
            return [f"{pad}var {name}: {t} = {init}"]
        if r < 0.22 or self.depth >= 3:
            t = self.pick([INT, FLOAT, INT, BOOL, F32])
            name = self.fresh("v")
            line = f"{pad}var {name}: {t} = {self.expr(t, scope)}"
            scope.append((name, t))
            return [line]
        if r < 0.42 and mut:
            name, t = self.pick(mut)
            if t != BOOL and self.r.random() < 0.5:
                op = self.pick(["+=", "-=", "*="] + (["/="] if self.ieee and t != INT else []))
                return [f"{pad}{name} {op} {self.expr(t, scope)}"]
            return [f"{pad}{name} = {self.expr(t, scope)}"]
        if r < 0.54 and lists:
            name, t = self.pick(lists)
            et = FLOAT if t == LF else F32 if t == LG else INT
            op = self.pick(["=", "=", "+="])
            return [f"{pad}{name}[{self.index(scope, 0)}] {op} {self.expr(et, scope)}"]
        if r < 0.66:
            self.depth += 1
            out = [f"{pad}if {self.expr(BOOL, scope)} {{"]
            out += self.block(scope, ret, ind + 1, self.r.randint(1, 3), in_loop)
            if self.r.random() < 0.5:
                out.append(f"{pad}}} else {{")
                out += self.block(scope, ret, ind + 1, self.r.randint(1, 2), in_loop)
            out.append(f"{pad}}}")
            self.depth -= 1
            return out
        if r < 0.8:
            self.depth += 1
            iv = self.fresh("i")
            ints = [n for n, t in scope if t == INT and not n.startswith("v")]
            stop = str(self.r.randint(0, 7))
            if lists and self.r.random() < 0.4:
                stop = f"len({self.pick(lists)[0]})"
            elif ints and self.r.random() < 0.3:
                stop = f"min({self.pick(ints)}, 9)"
            out = [f"{pad}for {iv} in {self.r.randint(0, 2)}..{stop} {{"]
            out += self.block(
                scope + [(iv, INT)], ret, ind + 1, self.r.randint(1, 4), True
            )
            out.append(f"{pad}}}")
            self.depth -= 1
            return out
        lfs = [n for n, t in scope if t == LF]
        if r < 0.83 and lfs:
            dst = self.pick(lfs)
            src = self.pick(lfs)
            iv = self.fresh("i")
            k = self.fresh("k")
            off = self.r.randint(0, 2)
            fl = [n for n, t in scope if t == FLOAT]
            kv = self.pick(fl) if fl and self.r.random() < 0.5 else self.float_lit()
            op = self.pick(["+", "-", "*", "/"])
            stop = (
                f"len({dst}) - {off}"
                if self.r.random() < 0.7
                else f"min(len({dst}), len({src})) - {off}"
            )
            rhs = self.pick(
                [
                    f"{src}[{iv}] {op} {kv}",
                    f"{dst}[{iv} + {off}] * {kv} {op} {src}[{iv}]",
                    f"-{src}[{iv}]",
                    kv,
                ]
            )
            return [
                f"{pad}let {k}: float = {kv}",
                f"{pad}for {iv} in 0..{stop} {{",
                f"{pad}    {dst}[{iv}] = {rhs}",
                f"{pad}}}",
            ]
        if r < 0.86:
            self.depth += 1
            w = self.fresh("w")
            out = [
                f"{pad}var {w}: int = 0",
                f"{pad}while {w} < {self.r.randint(1, 6)} {{",
                f"{pad}    {w} += 1",
            ]
            out += self.block(
                scope + [(w, INT)], ret, ind + 1, self.r.randint(1, 3), True
            )
            out.append(f"{pad}}}")
            self.depth -= 1
            return out
        if r < 0.9 and in_loop:
            return [
                f"{pad}if {self.expr(BOOL, scope)} {{ {self.pick(['break', 'continue'])} }}"
            ]
        if r < 0.95 and ret is not None:
            if ret == "void":
                return [f"{pad}if {self.expr(BOOL, scope)} {{ return }}"]
            return [
                f"{pad}if {self.expr(BOOL, scope)} {{ return {self.expr(ret, scope)} }}"
            ]
        t = self.pick([INT, FLOAT])
        name = self.fresh("v")
        line = f"{pad}var {name}: {t} = {self.expr(t, scope)}"
        scope.append((name, t))
        return [line]

    def function(self, k):
        params = []
        for j in range(self.r.randint(1, 4)):
            params.append((f"p{j}", self.pick([INT, INT, FLOAT, BOOL, LF, LI, BY, F32, LG])))
        ret = self.pick([INT, FLOAT, BOOL, "void", F32])
        name = f"f{k}"
        self.depth = 0
        self.ieee = self.r.random() < 0.3
        body = self.block(params, ret, 1, self.r.randint(2, 6), False)
        if ret != "void":
            body.append(f"    return {self.expr(ret, params)}")
        sig = ", ".join(f"{n}: {t}" for n, t in params)
        head = ["@compile", "@ieee"] if self.ieee else ["@compile"]
        self.ieee = False
        src = head + [f"fn {name}({sig}) -> {ret} {{"] + body + ["}"]
        self.fns.append((name, [t for _, t in params], ret))
        return "\n".join(src)

    def arg(self, ty, lists):
        if ty == INT:
            return self.pick(
                [
                    "0",
                    "1",
                    "3",
                    "-2",
                    "7",
                    "100",
                    "9223372036854775807",
                    "-9223372036854775807",
                ]
            )
        if ty in (FLOAT, F32):
            return self.pick(["0.0", "1.5", "-2.0", "0.25", "1e300", "0.1", "1e-40"])
        if ty == BOOL:
            return self.pick(["true", "false"])
        return self.pick([n for n, t in lists if t == ty])

    def program(self):
        parts = [
            "from std.math import sqrt, sin, cos, tan, exp, log, asin, acos, atan, atan2",
            "from std.bits import popcount, popcount32, clz, ctz, rotl, rotr, rotl32, rotr32, ushr, wrap_u32, wrap_i32",
            "from std.linalg import f32, float32, zeros32",
            "",
            "@compile",
            "fn rec(n: int, x: float) -> float {",
            "    if n <= 0 { return x }",
            "    return rec(n - 1, x * 1.5 - float(n)) + 0.25",
            "}",
            "",
        ]
        made = [self.function(k) for k in range(self.r.randint(2, 4))]
        moved = self.r.randint(1, len(made) - 1) if self.r.random() < 0.4 else 0
        if moved:
            self.helpers = "\n".join(parts[:3] + [""] + [m + "\n" for m in made[:moved]])
            parts.append("from helpers import " + ", ".join(f"f{k}" for k in range(moved)))
            parts.append("")
        for m in made[moved:]:
            parts.append(m)
            parts.append("")
        lists = [("lf0", LF), ("lf1", LF), ("lf2", LF), ("li0", LI), ("li1", LI), ("li2", LI), ("by0", BY), ("by1", BY), ("lg0", LG), ("lg1", LG)]
        main = [
            "fn show(label: str, f: fn() -> any) -> void {",
            "    try {",
            '        print(f"{label}: {f()}")',
            "    } catch e: IndexError {",
            '        print(f"{label}: IndexError {e.message}")',
            "    } catch e: OverflowError {",
            '        print(f"{label}: OverflowError {e.message}")',
            "    } catch e: DivisionByZeroError {",
            '        print(f"{label}: DivisionByZeroError {e.message}")',
            "    } catch e: ValueError {",
            '        print(f"{label}: ValueError {e.message}")',
            "    } catch e: TypeError {",
            '        print(f"{label}: TypeError {e.message}")',
            "    }",
            "}",
            "",
            "@compile",
            "fn main() -> int {",
            f"    var lf0: list[float] = [0.5] * {self.r.randint(0, 9)}",
            f"    var lf1: list[float] = [1.0, -2.0, 3.5, 0.25, 4.0, -0.5, 8.0]",
            f"    var li0: list[int] = [3] * {self.r.randint(0, 9)}",
            f"    var lf2: list[float] = [float(c) * 0.5 - 1.0 for c in 0..{self.r.randint(0, 9)}]",
            f"    var li2: list[int] = [c * 3 - 4 for c in 0..{self.r.randint(0, 9)}]",
            f"    var li1: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]",
            '    let by0: bytes = bytes("tier\\x01\\xff")',
            '    let by1: bytes = bytes("")',
            f"    var lg0: list[f32] = zeros32({self.r.randint(0, 9)})",
            "    var lg1 = zeros32(6)",
            "    for c in 0..6 { lg1[c] = float(c) * 0.3 - 0.7 }",
            "    var acc: int = 0",
            "    var facc: float = 0.0",
        ]
        for k in range(self.r.randint(1, 3)):
            main.append(f"    for k{k} in 0..{self.r.randint(1, 6)} {{")
            main.append(f"        acc += k{k} * {self.r.randint(1, 5)}")
            main.append(f"        if len(lf1) > k{k} {{ facc += lf1[k{k}] }}")
            main.append(f"        li1[k{k} % 8] += acc")
            main.append("    }")
        for name, params, ret in self.fns:
            for _rep in range(self.r.randint(1, 3)):
                args = ", ".join(self.arg(t, lists) for t in params)
                main.append(f'    show("{name}", || {name}({args}))')
                main.append("    print(lf0, lf1, lf2, li0, li1, li2, lg0, lg1)")
        main += [
            "    try {",
            f"        for t0 in 0..{self.r.randint(1, 6)} {{",
            f"            acc += t0 * {self.pick(['3', '4611686018427387904', '-2'])}",
            "            facc += float(t0) / float(acc)",
            "        }",
            "    } catch e: OverflowError {",
            '        print(f"loop: OverflowError {e.message}")',
            "    } catch e: DivisionByZeroError {",
            '        print(f"loop: DivisionByZeroError {e.message}")',
            "    }",
            '    show("rec", || rec(5, 1.5))',
            "    print(acc, facc)",
            "    return 0",
            "}",
        ]
        parts += main
        return "\n".join(parts) + "\n"


def raised(err):
    keep = []
    for ln in err.splitlines():
        if (
            not ln
            or ln[0].isspace()
            or ln.startswith("tier:")
            or ln.startswith("Traceback")
        ):
            continue
        keep.append(ln)
    return "\n".join(keep)


def run(path, extra, timeout):
    env = dict(os.environ)
    env["JAITHON_PATH"] = os.path.join(ROOT, "lib")
    for _n, e in MODES:
        for key in e:
            env.pop(key, None)
    env.update(extra)
    try:
        done = subprocess.run(
            [JAITHON, "run", path], capture_output=True, env=env, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ("<timeout>", "", "", None)
    out = done.stdout.decode("utf-8", "replace").strip()
    err = done.stderr.decode("utf-8", "replace")
    return (
        f"exit={done.returncode}\n{out}\n--raised--\n{raised(err)}",
        out,
        err,
        done.returncode,
    )


def one(seed, timeout, keep):
    gen = ObjGen(random.Random(seed)) if seed % 3 == 0 else Gen(random.Random(seed))
    src = gen.program()
    work = tempfile.mkdtemp(prefix="tierfz")
    path = os.path.join(work, "case.jai")
    with open(path, "w") as fh:
        fh.write(src)
    if gen.helpers is not None:
        with open(os.path.join(work, "helpers.jai"), "w") as fh:
            fh.write(gen.helpers)
    results = {name: run(path, extra, timeout) for name, extra in MODES}
    wanted = len(re.findall(r"^@compile", src + (gen.helpers or ""), re.M))
    tier_err = results["tier"][2]
    compiled = len(
        set(re.findall(r": (?:compiled (\w+)|outlined \w+ from (\w+))", tier_err))
    )
    ref = results["interp"][0]
    off = [name for name in results if results[name][0] != ref]
    if not off and not keep:
        shutil.rmtree(work, ignore_errors=True)
    return seed, off, results, wanted, compiled, path


F32, I32, V3 = "float32", "i32", "vec3"


class KernelGen:
    """Random `@kernel` programs over float32, i32 and vec3 values; GPU and CPU must agree."""

    def __init__(self, rng):
        self.r = rng
        self.serial = 0

    def fresh(self):
        self.serial += 1
        return f"t{self.serial}"

    def pick(self, xs):
        return self.r.choice(xs)

    def flit(self):
        return self.pick(
            [
                "0.0",
                "0.5",
                "1.0",
                "-1.5",
                "2.25",
                "3.0",
                "0.1",
                "-0.75",
                "1e-30",
                "1e30",
            ]
        )

    def ilit(self):
        return str(self.r.choice([0, 1, 2, 3, -1, 7, 100, -100000, 2147483647]))

    def expr(self, ty, scope, d=0):
        names = [n for n, t in scope if t == ty]
        r = self.r.random()
        deep = d >= 3
        if ty == F32:
            if deep or r < 0.25:
                return (
                    self.pick(names) if names and self.r.random() < 0.7 else self.flit()
                )
            if r < 0.55:
                op = self.pick(["+", "-", "*", "/", "*"])
                return f"({self.expr(F32, scope, d + 1)} {op} {self.expr(F32, scope, d + 1)})"
            if r < 0.62:
                return f"a[{self.idx(scope)}]"
            if r < 0.68:
                return f"sqrt(abs({self.expr(F32, scope, d + 1)}))"
            if r < 0.74:
                return f"{self.pick(['min', 'max'])}({self.expr(F32, scope, d + 1)}, {self.expr(F32, scope, d + 1)})"
            if r < 0.8:
                return f"float({self.expr(I32, scope, d + 1)})"
            if r < 0.86:
                return f"{self.expr(V3, scope, d + 1)}.{self.pick(['x', 'y', 'z'])}"
            if r < 0.9:
                return (
                    f"dot({self.expr(V3, scope, d + 1)}, {self.expr(V3, scope, d + 1)})"
                )
            if r < 0.93:
                return f"length({self.expr(V3, scope, d + 1)})"
            if r < 0.96:
                return f"floor({self.expr(F32, scope, d + 1)})"
            return f"-{self.expr(F32, scope, d + 1)}"
        if ty == I32:
            if deep or r < 0.25:
                return (
                    self.pick(names) if names and self.r.random() < 0.7 else self.ilit()
                )
            if r < 0.6:
                op = self.pick(["+", "-", "*", "&", "|", "^", "+", "-"])
                return f"({self.expr(I32, scope, d + 1)} {op} {self.expr(I32, scope, d + 1)})"
            if r < 0.66:
                return f"({self.expr(I32, scope, d + 1)} {self.pick(['<<', '>>'])} {self.r.randint(0, 40)})"
            if r < 0.72:
                return f"c[{self.idx(scope)}]"
            if r < 0.8:
                return f"int({self.expr(F32, scope, d + 1)})"
            if r < 0.86:
                return f"({self.expr(I32, scope, d + 1)} {self.pick(['//', '%'])} {self.pick(['3', '7', '-5', '16'])})"
            if r < 0.92:
                return f"{self.pick(['min', 'max'])}({self.expr(I32, scope, d + 1)}, {self.expr(I32, scope, d + 1)})"
            return f"abs({self.expr(I32, scope, d + 1)})"
        if deep or r < 0.3:
            if names and self.r.random() < 0.7:
                return self.pick(names)
            return f"vec3({self.expr(F32, scope, 3)}, {self.expr(F32, scope, 3)}, {self.expr(F32, scope, 3)})"
        if r < 0.55:
            op = self.pick(["+", "-"])
            return f"({self.expr(V3, scope, d + 1)} {op} {self.expr(V3, scope, d + 1)})"
        if r < 0.7:
            return f"({self.expr(V3, scope, d + 1)} * {self.expr(F32, scope, d + 1)})"
        if r < 0.8:
            return (
                f"cross({self.expr(V3, scope, d + 1)}, {self.expr(V3, scope, d + 1)})"
            )
        if r < 0.9:
            return f"v[{self.idx(scope)}]"
        return f"-{self.expr(V3, scope, d + 1)}"

    def idx(self, scope):
        return self.pick(["i", "(i + 1) % n", "(i * 7) % n", "n - 1 - i"])

    def cond(self, scope):
        t = self.pick([F32, I32])
        return f"{self.expr(t, scope)} {self.pick(['<', '<=', '>', '>=', '==', '!='])} {self.expr(t, scope)}"

    def block(self, scope, ind, n):
        lines = []
        scope = list(scope)
        pad = "    " * ind
        for _ in range(n):
            r = self.r.random()
            if r < 0.45 or ind > 2:
                t = self.pick([F32, I32, V3])
                name = self.fresh()
                lines.append(f"{pad}var {name}: {t} = {self.expr(t, scope)}")
                scope.append((name, t))
            elif r < 0.6:
                muts = [(n, t) for n, t in scope if n.startswith("t")]
                if muts:
                    name, t = self.pick(muts)
                    lines.append(f"{pad}{name} = {self.expr(t, scope)}")
            elif r < 0.75:
                lines.append(f"{pad}if {self.cond(scope)} {{")
                lines += self.block(scope, ind + 1, self.r.randint(1, 3))
                lines.append(f"{pad}}}")
            elif r < 0.88:
                iv = "j" + self.fresh()
                lines.append(f"{pad}for {iv} in 0..{self.r.randint(0, 4)} {{")
                lines += self.block(scope + [(iv, I32)], ind + 1, self.r.randint(1, 3))
                lines.append(f"{pad}}}")
            else:
                lines.append(f"{pad}if {self.cond(scope)} {{ return }}")
        outs = {F32: "of", I32: "oi", V3: "ov"}
        for name, t in scope:
            if name.startswith("t") and t in outs and self.r.random() < 0.5:
                op = "+" if t != I32 else self.pick(["+", "^"])
                lines.append(f"{pad}{outs[t]}[i] = {outs[t]}[i] {op} {name}")
        return lines

    def program(self):
        scope = [("i", I32), ("n", I32), ("s", F32), ("k", I32), ("p", F32), ("q", I32)]
        body = [f"    let i = tid()", "    let p = a[i] * s", "    let q = c[i] + k"]
        body += self.block(scope, 1, self.r.randint(3, 8))
        n = self.r.randint(1, 300)
        src = (
            [
                "from std.gpu import kernel, launch, array, tid, F32, I32, CPU, GPU, is_available",
                "from std.linalg import vec3, float32, i32, dot, cross, length",
                "from std.math import sqrt, floor",
                "",
                "@kernel",
                "fn fz(a: array[float32], c: array[i32], v: array[vec3], of: array[float32], oi: array[i32], ov: array[vec3], n: int, s: float32, k: int) {",
            ]
            + body
            + [
                "}",
                "",
                "fn fill(dev: int, seed: int) -> list[array[any]] {",
                f"    let n = {n}",
                "    let a = array(F32, n, device: dev)",
                "    let c = array(I32, n, device: dev)",
                "    let v = array(vec3, n, device: dev)",
                "    var x = seed",
                "    for j in 0..n {",
                "        x = (x * 1103515245 + 12345) % 2147483648",
                "        a[j] = float(x % 2001 - 1000) * 0.0137",
                "        c[j] = x % 100003 - 50000",
                "        v[j] = vec3(float(x % 97) * 0.25, float(x % 89) - 40.0, float(x % 13) * -0.5)",
                "    }",
                "    return [a, c, v, array(F32, n, device: dev), array(I32, n, device: dev), array(vec3, n, device: dev)]",
                "}",
                "",
                "fn main() {",
                "    if not is_available() {",
                '        print("no gpu")',
                "        return",
                "    }",
                f"    let n = {n}",
                f"    let s = {self.flit()}",
                f"    let k = {self.ilit()}",
                "    let g = fill(GPU, 7)",
                "    let h = fill(CPU, 7)",
                '    var gerr = ""',
                '    var cerr = ""',
                "    try {",
                "        launch(fz, dim: n, inputs: [g[0], g[1], g[2], g[3], g[4], g[5], n, s, k], device: GPU).wait()",
                "    } catch e: Error {",
                '        gerr = f"{type_of(e)}: {e.message}"',
                "    }",
                "    try {",
                "        launch(fz, dim: n, inputs: [h[0], h[1], h[2], h[3], h[4], h[5], n, s, k], device: CPU)",
                "    } catch e: Error {",
                '        cerr = f"{type_of(e)}: {e.message}"',
                "    }",
                '    if gerr != "" or cerr != "" { print(f"error {gerr} vs {cerr}") }',
                '    if gerr == "" {',
                "        for slot in 3..6 {",
                "            let x = g[slot].raw()",
                "            let y = h[slot].raw()",
                "            for j in 0..x.len() {",
                '                if x[j] != y[j] and not (x[j] != x[j] and y[j] != y[j]) { print(f"slot {slot} item {j}: {x[j]} vs {y[j]}") }',
                "            }",
                "        }",
                "    }",
                '    print("done")',
                "}",
            ]
        )
        return "\n".join(src) + "\n"


def one_kernel(seed, timeout, keep):
    src = KernelGen(random.Random(seed)).program()
    work = tempfile.mkdtemp(prefix="tierkz")
    path = os.path.join(work, "case.jai")
    with open(path, "w") as fh:
        fh.write(src)
    env = dict(os.environ)
    env["JAITHON_PATH"] = os.path.join(ROOT, "lib")
    try:
        done = subprocess.run(
            [JAITHON, "run", path], capture_output=True, env=env, timeout=timeout
        )
        out = done.stdout.decode("utf-8", "replace").strip()
        err = done.stderr.decode("utf-8", "replace")
        ok = (
            done.returncode == 0
            and out.endswith("done")
            and out.count("\n") == 0
            or out == "no gpu"
        )
        if not ok:
            out = f"exit={done.returncode} {out}"
    except subprocess.TimeoutExpired:
        out, err, ok = "<timeout>", "", False
    if ok and not keep:
        shutil.rmtree(work, ignore_errors=True)
    return seed, ok, out, err, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--min-rate", type=float, default=0.6)
    ap.add_argument("--kernels", type=int, default=None)
    args = ap.parse_args()
    seeds = (
        [args.seed]
        if args.seed is not None
        else list(range(args.start, args.start + args.count))
    )
    bad = 0
    wanted = 0
    compiled = 0
    obj_wanted = 0
    obj_compiled = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for seed, off, results, w, c, path in pool.map(
            lambda s: one(s, args.timeout, args.keep), seeds
        ):
            wanted += w
            compiled += c
            if seed % 3 == 0:
                obj_wanted += w
                obj_compiled += c
            if off:
                bad += 1
                print(
                    f"MISMATCH seed {seed}: {', '.join(off)} disagree with interp ({path})"
                )
                for name in results:
                    print(f"  {name:7s} {results[name][0][:300]!r}")
    kernels = args.kernels if args.kernels is not None else max(1, len(seeds) // 3)
    kbad = 0
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.jobs // 2)
    ) as pool:
        for seed, ok, out, err, path in pool.map(
            lambda s: one_kernel(s, args.timeout, args.keep),
            range(args.start, args.start + kernels),
        ):
            if not ok:
                kbad += 1
                print(f"KERNEL MISMATCH seed {seed} ({path})")
                print(f"  {out[:400]!r}")
                print(f"  {err.strip()[-400:]!r}")
    print(f"tier-fuzz: {kernels} kernels on GPU and CPU, {kbad} mismatches")
    bad += kbad
    rate = compiled / wanted if wanted else 0.0
    obj_rate = obj_compiled / obj_wanted if obj_wanted else 0.0
    print(f"tier-fuzz: object programs: {obj_compiled}/{obj_wanted} @compile functions compiled ({obj_rate:.0%})")
    print(
        f"tier-fuzz: {len(seeds)} programs, {bad} mismatches, {compiled}/{wanted} @compile functions compiled ({rate:.0%})"
    )
    if bad or rate < args.min_rate:
        sys.exit(1)


if __name__ == "__main__":
    main()
