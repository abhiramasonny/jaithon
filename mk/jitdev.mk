# Working ON the JIT: coverage, decline censuses, fuzzers, split checks.
#
# Deliberately NOT in `test`. These read probes under docs/ that are untracked,
# or they measure rather than assert, or they are slow enough that making them a
# gate would get them skipped. They are for the person changing the tier.

# Loop repetitions before `make kind-fuzz` changes a kind; must exceed the
# tier's hotness threshold or nothing under test compiles.
KIND_FUZZ_WARM ?= 3000
# `make jit-fuzz`: programs, and calls per generated function. FUZZ_WARM must
# clear JAI_JIT_THRESHOLD (64) with room to spare.
FUZZ_COUNT ?= 400
FUZZ_WARM  ?= 1500
# Generated bodies for match-fuzz (four per program), programs for
# dictfmt-fuzz (about 90s at 400) and flow-fuzz.
MATCH_FUZZ_COUNT   ?= 200
DICTFMT_FUZZ_COUNT ?= 400
FLOW_FUZZ_COUNT    ?= 200


# What the tier covers, one ordinary idiom at a time. Each probe in docs/probes/
# is a single hot loop; the script runs it with the tier on and with
# JAITHON_NO_JIT=1 and reads the ratio. It answers the question the decline
# census cannot: a census ranks by FREQUENCY and is not hotness-correct -- it
# put 168 `dict.get` refusals at the top, every one in a setup path that runs
# once per process. Probes are hot by construction.
#
# Not in `test`: docs/ is untracked, so the probes are not guaranteed present,
# and one probe is a KNOWN gap (a nullable scalar, see
# docs/research/PLAN-nullable-scalars.md) that would fail a gate for ever.
.PHONY: jit-coverage
jit-coverage: $(TARGET)
	@./scripts/dev/jit_coverage.sh

# The JIT's decline census, collapsed to distinct reasons and compared against a
# recorded baseline. A NEW reason means the tier stopped compiling something it
# used to; a reason that disappears is fine and needs no commit. Coverage only:
# roadmap.md §7 is explicit that clearing a decline is not itself a speedup.
# Runs the benchmark suite twice (warm, then measure), so it is not in `test`.
.PHONY: jit-declines-check
jit-declines-check:
	@./scripts/dev/jit_declines.sh check

# A `test_jit_*` case can pass with its own fix reverted: `jaithon test` never
# makes the body it means to exercise hot enough to compile, so the test only
# ever proves the interpreter agrees with itself. Measured across six files in
# tests/lang, the fraction of their OWN functions that reached `[jit] compiled`
# or an OSR form ranged 9/18 down to 1/12 (docs/roadmap.md §7). Every author
# verified teeth by reverting and watching the test still pass, so the fixes
# are real -- but nothing enforced it, and an edit that drops a loop below
# JAI_JIT_THRESHOLD hollows the gate with no signal.
#
# scripts/gate/jit_compile_check.py closes that hole with a declaration next to the
# test rather than a separate list that drifts: a `# jit-compiles: name, ...`
# line naming the helpers (never the `test_*` wrappers) the file claims reach
# the compiled tier. It fails if a name is not a real top-level `fn` in that
# file (the marker rotted) and if a name never reaches `[jit] compiled` or
# `[jit] osr` under JAI_JIT_WHY=1 (the thing it claims stopped being true).
#
# Deliberately OUT of `test`. Two reasons, not one:
#
#   - It needs its own per-file `JAI_JIT_WHY=1` process, which is not the
#     single combined `jaithon test tests/lang ...` run_tests.sh already does
#     for the "unit" layer -- turning JAI_JIT_WHY on for that whole run would
#     bury the signal in decline spew from every file, marked or not.
#   - Some marked functions can only be reached through the sampler-driven OSR
#     tier (one has 5 arguments, past JIT_MAX_ARITY; a couple exist
#     specifically to test OSR's own entry mechanics, which the whole-function
#     tier does not share). That tier is not deterministic no matter how long
#     a loop runs -- roadmap.md §7 -- so even with generous warm-up this is a
#     coverage gate with an irreducibly small chance of a false alarm, and
#     tying that to every `make test` risks exactly the flaky-gate problem
#     roadmap.md §7 spends a page warning about. Run it deliberately instead,
#     the same way jit-declines-check and kind-fuzz are.
.PHONY: jit-compile-check
jit-compile-check: $(TARGET)
	@python3 scripts/gate/jit_compile_check.py

# The split operand bank makes the operand stack two runs of registers instead
# of one, and a site that adds an index to a base can then land one past the end
# of the first run -- silently, into a register nothing reads.
# JAITHON_JIT_SPLIT_STRESS=1 puts that boundary into every OSR body that can
# take one rather than only the ones that pay for it, and this runs the
# benchmarks against the interpreter under it. Not in `test`: it runs the
# benchmark suite four times over.
.PHONY: jit-split-check
jit-split-check:
	@./scripts/gate/jit_split_check.sh

# The kind-mutation fuzzer: 144 generated programs, each warming a loop until it
# compiles and then putting a different kind where the tier sampled one, run
# four ways and diffed against the interpreter.
#
# This is the gate for the class of bug that has cost this project the most.
# BOTH silent miscompiles found on 2026-08-12 were "the tier sampled a kind and
# the program changed it": a str in a list bound its POINTER as an integer, and
# a bool local was read eight bytes wide. Neither was caught by anything.
#
# Its teeth are established, not assumed: run against a tree built from d41ec16
# (before the list-element fix) it reports 6 of 144 mismatched, all of them
# list_for-add-int-to-*, printing raw pointers and IEEE bit patterns where the
# interpreter raises TypeError. Against the fixed tree, 0 of 144.
#
# Its companion, iter_mutation.py, asks the other half of the question: not
# "what if the KIND changes" but "what if the CONTAINER does". A compiled loop
# caches an iterator's index, its limit and a pointer to the backing array, and
# ObjList::version is the only thing that says the program moved the ground.
# Teeth established the same way: with that one branchOnDeopt removed from
# OP_FOR_ITER_BIND's list arm, 15 of 21 cases mismatch and the compiled loop
# silently returns 2115/65 -- walking a REALLOCATED array -- where the
# interpreter raises RuntimeError.
#
# Out of `make test` because it is ~4 minutes. Run it when touching the tier.
.PHONY: kind-fuzz
kind-fuzz: $(TARGET)
	@python3 tests/fuzz/kind_mutation.py --warm $(KIND_FUZZ_WARM)
	@python3 tests/fuzz/iter_mutation.py --warm $(KIND_FUZZ_WARM)

# The differential fuzzer: RANDOM whole programs rather than a fixed matrix.
#
# kind-fuzz above enumerates two known bug shapes exhaustively. This asks the
# complementary question -- what shape has nobody thought of -- by generating
# programs from a grammar biased at what the tier compiles, then running each
# one under five configurations of the tier and diffing. The oracle needs no
# expected output: jit.h calls the tier "an accelerator that may always
# decline", so declining is always legal and answering differently never is.
#
# Deliberately OUT of `test`, for the reason roadmap.md §7 gives at length: the
# OSR tier is sampler-driven and not deterministic, so a hit that depends on
# where a SIGPROF landed can appear and vanish between runs. That is exactly
# the flaky-gate problem, and tying it to every `make test` would buy the
# project a gate nobody trusts. Run it deliberately, like jit-declines-check.
#
# Teeth, HISTORICAL, on 2c3807cc (the tree this was written against): seeds
# 0..999 turned up 10 programs the tier got wrong. Seven SEGFAULTed, every one
# at the same instruction -- the `case SLOT_INST` kind check in jaiJitEnterOsr,
# reaching AS_OBJ(v)->type through a slot holding an object TAG over a null
# pointer. Three printed a different number; the smallest (seed 232) reduced to
# a nullable local read through `??` on the first iteration after its `if`
# stopped firing. Nothing in `make test` covered any of it.
#
# ALL TEN ARE GONE as of 2026-09-07 (a9d4b791). Re-measured after the 279
# commits that landed on main: seeds 0..2199, 2200 programs x 6 configurations
# at warm=1500, ZERO disagreements -- and seed 232 specifically passes. So do
# not read the paragraph above as a live expectation: a clean run today is the
# correct result, not a broken fuzzer. What it still records is the SHAPE of
# what this finds when it finds anything, which is why it is kept.
#
# The corollary matters more than the numbers: this fuzzer is now the only
# thing standing between that class of bug and a release, because the repros it
# already caught live in tests/fuzz/found/ and, until c5ecaa33 wired them into
# the gate, nothing ran them at all.
#
# 400 programs x 5 configurations at warm=1500 measured 257s wall on twelve
# cores; 600 more measured 507s on ten. A hit prints the seed; reduce it with
#     python3 tests/fuzz/differential.py --shrink SEED
.PHONY: jit-fuzz
jit-fuzz: $(TARGET)
	@python3 tests/fuzz/differential.py --count $(FUZZ_COUNT) \
	    --warm $(FUZZ_WARM)

# The enum-`match` differential: random enums, random match bodies over them,
# every subject the checker lets through, six configurations, diffed. Out of
# `make test` for the same reason kind-fuzz is -- minutes of subprocesses. Its
# own header says how its teeth were established.
.PHONY: match-fuzz
match-fuzz: $(TARGET)
	@python3 tests/fuzz/match_differential.py --count $(MATCH_FUZZ_COUNT)

# The f-string memo and inline dict differential: one-int-hole f-strings as
# keys of dicts that are counted, read, stored and removed through, with `is`
# on the results and collections in between, under eight configurations (nine
# with --gc). Out of `make test` for the same reason; its header says how its
# teeth were established.
.PHONY: dictfmt-fuzz
dictfmt-fuzz: $(TARGET)
	@python3 tests/fuzz/dictfmt_differential.py --count $(DICTFMT_FUZZ_COUNT)

# The control-flow differential: the SHAPES the other fuzzers never emit.
#
# kind_mutation and iter_mutation hold the shape fixed and vary a kind;
# differential.py generates from a grammar biased at what the tier compiles.
# This one varies the shape instead -- try/catch caught and propagating, defer
# on an early return and while an exception unwinds, labelled break and
# continue, match, returns from inside nested loops, closures called after the
# local they captured moved on, bounded recursion -- while keeping the tag-lie
# bias its header credits with finding the last three bugs: a `mode` parameter
# decides which branch writes a slot, and main warms ONE mode before calling
# the rest, so every compiled specialisation is built from mode 0 and then
# violated.
#
# It had no target until 2026-09-07 and so was never run from the build at all,
# which is how a fuzzer quietly stops being maintained. Out of `make test` for
# the same reason as its siblings.
.PHONY: flow-fuzz
flow-fuzz: $(TARGET)
	@python3 tests/fuzz/control_flow.py --count $(FLOW_FUZZ_COUNT)
