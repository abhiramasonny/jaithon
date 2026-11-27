#: The testing framework the repository runs on: assertions, suites, a runner
#: and a benchmark harness.
#:
#: ```
#: describe("arithmetic", fn() {
#:     it("adds", fn() { assert_eq(2 + 2, 4) })
#:     it("divides by zero loudly", fn() {
#:         assert_throws(DivisionByZeroError, || 1 / 0)
#:     })
#: })
#: run_all(verbose: false).exit_code()    # 0
#: ```
#:
#: Every assertion failure names both values with `repr`, since a bare
#: "assertion failed" costs the reader the run they'd have to repeat.
from std.test.asserts import assert_contains, assert_eq, assert_false, assert_gt, assert_len
from std.test.asserts import assert_lt, assert_ne, assert_near, assert_sorted, assert_throws
from std.test.asserts import assert_true, fail, for_each_case
from std.test.bench import BenchmarkResult, Comparison, DEFAULT_ITERATIONS, benchmark, compare
from std.test.result import Outcome, TestResult
from std.test.runner import Report, Suite, Test, describe, it, reset, run_all

export { assert_contains, assert_eq, assert_false, assert_gt, assert_len, assert_lt }
export { assert_ne, assert_near, assert_sorted, assert_throws, assert_true, fail }
export { for_each_case }
export { BenchmarkResult, Comparison, DEFAULT_ITERATIONS, benchmark, compare }
export { Outcome, TestResult }
export { Report, Suite, Test, describe, it, reset, run_all }
