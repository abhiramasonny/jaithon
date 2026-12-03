#!/usr/bin/env python3
"""Differential fuzzer for the typed tier: random fully typed `@compile` programs must print
exactly what the interpreter prints, under the arm64 backend and the C backend.

Each program has a few typed functions (int, float and bool scalars, list[float] and
list[int] views, loops, branches, early returns, calls between them) and a `@compile`
main whose typed loops the tier outlines. Arguments are chosen to hit the guards too:
short lists, negative and out-of-range indices, zero divisors, values near overflow, and
the same list passed twice. Every call is wrapped so an exception prints its class and
message, and every list is printed afterwards, so a trap that loses a store shows up.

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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JAITHON = os.environ.get("JAITHON", os.path.join(ROOT, "jaithon"))

MODES = [
    ("interp", {"JAITHON_TIER": "0"}),
    ("tier", {"JAITHON_TIER_REPORT": "1"}),
    ("direct", {"JAITHON_TIER_INLINE": "0"}),
    ("c", {"JAITHON_TIER_BACKEND": "c", "JAITHON_TIER_REPORT": "1"}),
]

INT, FLOAT, BOOL, LF, LI = "int", "float", "bool", "list[float]", "list[int]"


class Gen:
    def __init__(self, rng):
        self.r = rng
        self.fns = []
        self.depth = 0
        self.serial = 0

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

    def float_lit(self):
        return self.pick(
            ["0.0", "0.5", "1.0", "-1.5", "2.25", "3.0", "0.125", "-0.75", "10.0"]
        )

    def expr(self, ty, scope, d=0):
        ints = [n for n, t in scope if t == INT]
        floats = [n for n, t in scope if t == FLOAT]
        bools = [n for n, t in scope if t == BOOL]
        lfs = [n for n, t in scope if t == LF]
        lis = [n for n, t in scope if t == LI]
        r = self.r.random()
        deep = d >= 3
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
            if r < 0.8:
                return f"float({self.expr(INT, scope, d + 1)})"
            if r < 0.86:
                return f"sqrt(abs({self.expr(FLOAT, scope, d + 1)}))"
            if r < 0.9:
                return f"{self.pick(['min', 'max'])}({self.expr(FLOAT, scope, d + 1)}, {self.expr(FLOAT, scope, d + 1)})"
            if r < 0.94:
                return f"-{self.expr(FLOAT, scope, d + 1)}"
            return self.call(FLOAT, scope, d)
        if deep or r < 0.2:
            return (
                self.pick(bools)
                if bools and self.r.random() < 0.6
                else self.pick(["true", "false"])
            )
        if r < 0.6:
            t = self.pick([INT, FLOAT])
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
            return self.int_lit() if ty == INT else self.float_lit()
        name, params, _ret = self.pick(cands)
        args = []
        for pty in params:
            if pty in (LF, LI):
                lists = [n for n, t in scope if t == pty]
                if not lists:
                    return self.int_lit() if ty == INT else self.float_lit()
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
            (n, t) for n, t in scope if t in (INT, FLOAT, BOOL) and n.startswith("v")
        ]
        lists = [(n, t) for n, t in scope if t in (LF, LI)]
        if r < 0.22 or self.depth >= 3:
            t = self.pick([INT, FLOAT, INT, BOOL])
            name = self.fresh("v")
            line = f"{pad}var {name}: {t} = {self.expr(t, scope)}"
            scope.append((name, t))
            return [line]
        if r < 0.42 and mut:
            name, t = self.pick(mut)
            if t != BOOL and self.r.random() < 0.5:
                op = self.pick(["+=", "-=", "*="])
                return [f"{pad}{name} {op} {self.expr(t, scope)}"]
            return [f"{pad}{name} = {self.expr(t, scope)}"]
        if r < 0.54 and lists:
            name, t = self.pick(lists)
            et = FLOAT if t == LF else INT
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
            params.append((f"p{j}", self.pick([INT, INT, FLOAT, BOOL, LF, LI])))
        ret = self.pick([INT, FLOAT, BOOL, "void"])
        name = f"f{k}"
        self.depth = 0
        body = self.block(params, ret, 1, self.r.randint(2, 6), False)
        if ret != "void":
            body.append(f"    return {self.expr(ret, params)}")
        sig = ", ".join(f"{n}: {t}" for n, t in params)
        src = ["@compile", f"fn {name}({sig}) -> {ret} {{"] + body + ["}"]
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
        if ty == FLOAT:
            return self.pick(["0.0", "1.5", "-2.0", "0.25", "1e300"])
        if ty == BOOL:
            return self.pick(["true", "false"])
        return self.pick([n for n, t in lists if t == ty])

    def program(self):
        parts = ["from std.math import sqrt", "",
                 "@compile",
                 "fn rec(n: int, x: float) -> float {",
                 "    if n <= 0 { return x }",
                 "    return rec(n - 1, x * 1.5 - float(n)) + 0.25",
                 "}", ""]
        for k in range(self.r.randint(2, 4)):
            parts.append(self.function(k))
            parts.append("")
        lists = [("lf0", LF), ("lf1", LF), ("li0", LI), ("li1", LI)]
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
            "    }",
            "}",
            "",
            "@compile",
            "fn main() -> int {",
            f"    var lf0: list[float] = [0.5] * {self.r.randint(0, 9)}",
            f"    var lf1: list[float] = [1.0, -2.0, 3.5, 0.25, 4.0, -0.5, 8.0]",
            f"    var li0: list[int] = [3] * {self.r.randint(0, 9)}",
            f"    var li1: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]",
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
                main.append("    print(lf0, lf1, li0, li1)")
        main += ["    try {",
                 f"        for t0 in 0..{self.r.randint(1, 6)} {{",
                 f"            acc += t0 * {self.pick(['3', '4611686018427387904', '-2'])}",
                 "            facc += float(t0) / float(acc)",
                 "        }",
                 "    } catch e: OverflowError {",
                 "        print(f\"loop: OverflowError {e.message}\")",
                 "    } catch e: DivisionByZeroError {",
                 "        print(f\"loop: DivisionByZeroError {e.message}\")",
                 "    }",
                 "    show(\"rec\", || rec(5, 1.5))",
                 "    print(acc, facc)", "    return 0", "}"]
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
    src = Gen(random.Random(seed)).program()
    work = tempfile.mkdtemp(prefix="tierfz")
    path = os.path.join(work, "case.jai")
    with open(path, "w") as fh:
        fh.write(src)
    results = {name: run(path, extra, timeout) for name, extra in MODES}
    wanted = len(re.findall(r"^@compile", src, re.M))
    tier_err = results["tier"][2]
    compiled = len(
        set(re.findall(r": (?:compiled (\w+)|outlined \w+ from (\w+))", tier_err))
    )
    ref = results["interp"][0]
    off = [name for name in results if results[name][0] != ref]
    if not off and not keep:
        shutil.rmtree(work, ignore_errors=True)
    return seed, off, results, wanted, compiled, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--min-rate", type=float, default=0.6)
    args = ap.parse_args()
    seeds = (
        [args.seed]
        if args.seed is not None
        else list(range(args.start, args.start + args.count))
    )
    bad = 0
    wanted = 0
    compiled = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for seed, off, results, w, c, path in pool.map(
            lambda s: one(s, args.timeout, args.keep), seeds
        ):
            wanted += w
            compiled += c
            if off:
                bad += 1
                print(
                    f"MISMATCH seed {seed}: {', '.join(off)} disagree with interp ({path})"
                )
                for name in results:
                    print(f"  {name:7s} {results[name][0][:300]!r}")
    rate = compiled / wanted if wanted else 0.0
    print(
        f"tier-fuzz: {len(seeds)} programs, {bad} mismatches, {compiled}/{wanted} @compile functions compiled ({rate:.0%})"
    )
    if bad or rate < args.min_rate:
        sys.exit(1)


if __name__ == "__main__":
    main()
