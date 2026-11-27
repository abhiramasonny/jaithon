#!/usr/bin/env python3
"""Generator of small random Jaithon programs for the JIT differential fuzzer.

The compiled tier is an accelerator that may always decline (src/vm/jit/jit.h),
so for ANY program every configuration of it has to print the same thing as the
interpreter. That makes a random program a test case on its own, with no
expected output to write down: differential.py runs one program six ways and
diffs. This file is the half that invents the programs.

What a generated program looks like, and why it is shaped that way:

    class ... / fn helper ...            a few of each, shared by the probes
    fn probe0(n: int) -> str { ...the random part... }
    fn probe1(n: int) -> str { ...more of it... }
    fn main() -> void {
        var h = 0
        var i = 0
        while i < WARM {
            let r0 = probe0(i)
            h = h *% 1000003 +% sfold(r0)
            ...
        }
        print(f"{h}|{tail}")
    }

`main` is called for us -- naming a function `main` runs it, so a generated
program must NOT also call it or every line prints twice. The while loop is
what makes anything compile at all: JAI_JIT_THRESHOLD is 64 CALLS and there is
no environment variable that lowers it, so warming has to happen inside the
program. WARM defaults to 1500, comfortably past 64 for every probe and every
helper it calls, and long enough that the 1kHz sampler gets its ticks into the
OSR loop tier as well.

Two to five probes rather than one, because one unsupported construct stops the
whole-function tier for the whole function holding it -- see Probe below, where
splitting took that tier's reach from 19% of generated functions to 42%.

Each probe returns a string and `main` folds every one of them into a single
integer digest, so a divergence on ANY iteration is caught, not just the last
one -- a deopt-stress run can differ for one call and recover. The last three
raw strings are printed alongside the digest so a hit says roughly where it
went wrong before the shrinker is even started.

Everything is biased toward what the tier actually compiles and toward the
shapes that have broken it before:

  - a `fn init(self) {}` that must still evaluate to the new object, not null
  - a local assigned on only one branch and read afterwards
  - integer arithmetic at the int64 edges, both wrapping and checked
  - loops of every form, which is the only way into the OSR tier
  - an early `return` out of a loop, which OSR handles separately
  - field reads and writes, methods, `self.m()` calls, and overrides
  - a variable holding one class on one branch and another on the next, which
    is the inline cache's own path; every generated class answers kind(),
    geta(), twice(), bump(k) and step(x) precisely so that any two of them are
    legal at the same call site and only the run-time value says which arrived
  - a `for` over a list holding two or more classes, which is the ONLY source
    shape that reaches the polymorphic inline cache in src/vm/jit (see
    st_inst_list, and src/vm/jit/README.md for why every other candidate
    misses). Before it was generated deliberately the arm was reached by 0 of
    100 generated programs; it is now reached by 76. tests/fuzz/pic_rate.py
    is the census that says so
  - a nullable instance conditionally assigned, and an `any` that is an int on
    one path and an object on the other
  - a TERNARY whose two edges carry different KINDS, which is the only shape
    that reaches the join check. It is here because a corpus was blind to it:
    200 generated programs and 159 checked-in files all passed while a body
    returning `1.5` on one edge and a string on the other compiled to a
    SIGSEGV, since the join packed two bits of a fifteen-value SlotKind and
    four pairs collided. Nothing drew two kinds out of one expression, so
    nothing ever reached the check. With the old signature restored
    (`JAITHON_JIT_JOIN=0`) it was 0 of 200; it is now 3 of 60. Note the shape
    has to be a ternary and it has to be in the PROBE: two `return`s are
    mergeReturnKind's path, not the join's, and a helper only reaches the
    join if it happens to get hot
  - lists, dicts, strings, indexing, recursion, match, lambdas
  - a `try` around a CALL whose compiled callee raises, directly, through a
    function parameter, through a function value in a local, and inside a
    loop (Gen.try_call). Before it was generated nothing here made a call
    inside a `try` or called a function value at all, and the closure-call
    arm let such a raise skip its handler; with that arm reverted it now
    disagrees on 6 of the first 12 programs that draw one
  - a loop that builds an instance of a simple-init class and only reads its
    fields, which is the only shape src/vm/jit/jit_sink.c sinks (see
    gen_sink_family). Before it was generated deliberately 0 of 200 programs
    compiled a sunk local; `pic_rate.py --sink` is the census
  - a callee that WRITES -- a list push, a global, a field -- and then reads
    a field off a global whose class is swapped part-way through the run, so
    its compiled form deoptimises after the write (Gen.deopt_call). Reached
    through a function parameter, a function value in a local, a direct
    call, a method, a caller that deoptimises AFTER the call, a forwarder
    inlined into a loop, and a parameter the callee never read. The
    closure-call arm re-ran such a call from the top and every write before
    the guard happened twice (tests/lang/test_jit_deopt_runs_once.jai)

Two invariants keep every generated program legal and terminating, since a
program that dies the same way five times proves nothing:

  - `xs` never empties (pops are guarded), so `xs[k % xs.len()]` cannot raise,
    and never passes 64 elements (pushes are capped); `d["k"]` is only ever
    read for a key seeded into the literal;
  - every loop carries its own counter increment as the FIRST statement of its
    body, outside anything the generator or the shrinker can delete, so no
    body and no `continue` can stop it terminating;
  - trip counts multiply, so they are drawn against TRIP_BUDGET, an iteration
    allowance one probe CALL may spend and nested loops share out. A program
    the runner cannot finish inside its timeout is reported as a divergence,
    and the two hits in a 3,000-program run were both only that: seed 300 grew
    xs to 25,200 elements, seed 1111 nested two 200-trip ranges. 66s and 69s
    respectively, now 1.3s and 1.1s, and neither was ever a miscompile.

Integer expressions combine with the wrapping operators `+% -% *%` so an edge
literal can never raise; the checked `+ - *` arms are still covered, on
subexpressions bounded by a `%` so they provably cannot overflow. Float
division is only ever by a nonzero literal (Jaithon raises rather than giving
IEEE infinity), but overflow to `inf` is left in on purpose -- it prints, and
both tiers have to print it the same.

    python3 tests/fuzz/progen.py --seed 7            # print program 7
    python3 tests/fuzz/progen.py --seed 7 --warm 200

Same seed, same program, always.
"""

import argparse
import random
import sys

from progen_program import (
    WARM_DEFAULT, TRIP_BUDGET, TRY_CALL_RATE, DEOPT_CALL_RATE, SELF_CALL_RATE,
    LABELLED_ITER_RATE, Probe, Program,
)
from progen_expr import Expressions
from progen_decl import Declarations
from progen_stmt import Statements
from progen_family import Families
from progen_sink import SinkFamily


class Gen(Expressions, Declarations, Statements, Families, SinkFamily):
    """Everything random about one program, driven by one seeded Random."""

    def __init__(self, seed, warm):
        self.rng = random.Random(seed)
        self.prog = Program(seed, warm)
        self.ints = ["n", "acc", "a0", "a1"]   # int-typed names readable here
        # A loop variable is an immutable binding, so what may be READ and what
        # may be ASSIGNED are two different lists.
        self.assignable = ["acc", "a0", "a1"]
        self.floats = ["f"]
        self.strs = ["text"]
        # Containers being walked right now. Pushing to a list mid-`for` is a
        # RuntimeError, and every config would raise it, so it tests nothing.
        self.iterating = set()
        # Two features the whole-function tier refuses outright. Both are worth
        # generating -- they are the OSR tier's problem and the decline path's
        # -- but a program carrying one never reaches the compiled tier at all,
        # so they are rationed rather than mixed into everything.
        self.use_dict = False
        self.use_pow = False
        self.insts = []                 # (varname, classname) in scope
        self.classes = {}               # name -> dict describing its API
        self.helpers = {}               # name -> (arity, return kind)
        self.uid = 0
        # How many mixed-class dispatch loops the grammar happened to draw.
        # Counted because a program with none reaches jit_call_pic.c nowhere;
        # see build().
        self.dispatch_loops = 0
        self.loop_depth = 0
        # Iterations still affordable at this point in the probe, per CALL.
        # Trip counts multiply, and the probe is called `warm` times on top of
        # that, so an unbudgeted `for .. 0..200` inside another one is 60
        # million iterations and a program that takes a minute. A minute under
        # the runner's parallel load is a timeout, and the runner reads a
        # timeout as a divergence -- seeds 300 and 1111 were both exactly that
        # and neither was a miscompile. 2000 x 1500 calls is a second or so.
        self.trip_budget = TRIP_BUDGET
        # `xs`, `d` and `text` are locals of `probe`. A helper body is
        # generated with the same expression machinery but must not reach
        # them, so every atom that names one is gated on this.
        self.containers = True

    def fresh(self, stem):
        self.uid += 1
        return f"{stem}{self.uid}"

    def scoped(self, ints, floats, strs):
        """Swap the visible names while a helper body is generated."""
        saved = (self.ints, self.assignable, self.floats, self.strs,
                 self.insts, self.containers, self.loop_depth)
        self.ints, self.floats, self.strs = ints, floats, strs
        self.assignable = []
        self.insts, self.containers, self.loop_depth = [], False, 0
        return saved

    def unscope(self, saved):
        (self.ints, self.assignable, self.floats, self.strs, self.insts,
         self.containers, self.loop_depth) = saved

    def build(self):
        r = self.rng
        self.mixers = []
        self.gen_classes()
        self.gen_helpers()
        for k in range(r.randint(2, 5)):
            probe = Probe(f"probe{k}")
            # Per PROBE, not per program: a blocker confined to one function
            # leaves the others compiling.
            self.use_dict = r.random() < 0.25
            self.use_pow = r.random() < 0.20
            probe.use_dict = self.use_dict
            self.ints = ["n", "acc", "a0", "a1"]
            self.assignable = ["acc", "a0", "a1"]
            self.floats = ["f"]
            self.strs = ["text"]
            self.insts = []
            self.iterating = set()
            self.containers = True
            self.loop_depth = 0
            self.trip_budget = TRIP_BUDGET
            probe.body = [self.stmt(0) for _ in range(r.randint(1, 4))]
            self.prog.probes.append(probe)
        # The polymorphic inline cache is the most intricate arm in
        # src/vm/jit and the weighted grammar alone left three programs in
        # five with no site that reaches it at all -- a program is 2-5 probes
        # of 1-4 statements, so a weight-9 statement is simply absent more
        # often than not. One is appended when none was drawn, outside the
        # grammar for the same reason st_late_raise is: some shapes are worth
        # having in EVERY program rather than in a third of them. The scope
        # state still belongs to the last probe, which is the one that gets it.
        if self.dispatch_loops == 0:
            self.prog.probes[-1].body.append(self.st_inst_list(0))
        if r.random() < 0.12:
            self.prog.probes[0].body.append(self.st_late_raise(0))
        # From a Random of its own, after everything else, so a program that
        # does not draw one is byte-identical to what its seed always made.
        tr = random.Random(f"try-call/{self.prog.seed}")
        if tr.random() < TRY_CALL_RATE:
            helpers, node = self.try_call(tr)
            self.prog.helpers.extend(helpers)
            probes = self.prog.probes
            probes[tr.randrange(len(probes))].body.append(node)
        self.gen_sink_family()
        # Last, on a stream of its own again, so every program that does not
        # draw one -- sink family included -- is what its seed always made.
        dr = random.Random(f"deopt-call/{self.prog.seed}")
        if dr.random() < DEOPT_CALL_RATE:
            classes, helpers, node = self.deopt_call(dr)
            self.prog.classes.extend(classes)
            self.prog.helpers.extend(helpers)
            probes = self.prog.probes
            probes[dr.randrange(len(probes))].body.append(node)
        # After it, on a stream of its own, for the same reason.
        sr = random.Random(f"self-call/{self.prog.seed}")
        if sr.random() < SELF_CALL_RATE:
            classes, helpers, node = self.self_call(sr)
            self.prog.classes.extend(classes)
            self.prog.helpers.extend(helpers)
            probes = self.prog.probes
            probes[sr.randrange(len(probes))].body.append(node)
        # Last of all, on a stream of its own, for the same reason.
        lr = random.Random(f"labelled-iter/{self.prog.seed}")
        if lr.random() < LABELLED_ITER_RATE:
            helper, node = self.labelled_iter(lr)
            self.prog.helpers.append(helper)
            probes = self.prog.probes
            probes[lr.randrange(len(probes))].body.append(node)
        return self.prog


def generate(seed, warm=WARM_DEFAULT):
    """The whole contract of this module: seed in, identical program out."""
    return Gen(seed, warm).build()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--warm", type=int, default=WARM_DEFAULT)
    args = ap.parse_args()
    sys.stdout.write(generate(args.seed, args.warm).render())
    return 0


if __name__ == "__main__":
    sys.exit(main())
