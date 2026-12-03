# vsc: Jaithon versus C

36 benchmark pairs, each `<name>/<name>.jai` plus `<name>/<name>.c`, printing identical output. Sizes are chosen so the C build runs about 0.1 to 1.5 s.

Run everything with `scripts/bench/vsc.sh`, or a subset with `scripts/bench/vsc.sh fft sieve`. `RUNS` (default 3) sets the number of timed runs per binary; the median CPU cycle count is used. `JAITHON` picks the interpreter (default `./jaithon`, built with `make -j16` only if missing). Full runs write `results-<date>.json` here; subset runs write `results-<date>-partial.json`.

C is built two ways: strict (`clang -O3 -mcpu=native -ffp-contract=off`, rounds like Jaithon) and default (`clang -O3 -mcpu=native`, FMA allowed). Ratios are Jaithon cycles over C cycles, so below 1.0 means Jaithon wins. Outputs are checked against the strict build: exact for integers, relative tolerance for floats (1e-9, or the `tol=` in the bench header). A crash or mismatch is flagged and left out of the geometric means.

Each `.jai` starts with `#: vsc category=<numeric|integer|data|strings|dynamic> typed=<yes|annot|dyn> [tol=<x>]`:

- `yes`: annotated and `@compile`d, hot code runs in the typed tier.
- `annot`: annotated but uses strings, objects or dicts, which the tier does not compile.
- `dyn`: Python-style code with no annotations on the hot path.

The first nine benches are copies of `tests/bench/cparity` with the header added. `matmul_f32` and `conv3x3` use f32 in C but plain float lists in Jaithon, since the CPU tier has no f32 arithmetic (hence their `tol`).
