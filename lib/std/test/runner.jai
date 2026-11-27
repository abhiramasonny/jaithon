from std.core import noop
from std.fmt import bold, dim, green, red
from std.time import Duration, Instant
from std.test.asserts import assert_true
from std.test.result import Outcome, TestResult, _colored, _duration_text

#: One named test: a name, a body, and the ability to run it exactly once.
pub class Test {
    #: The name reported for this test.
    pub let name: str

    #: Whether the body is to be skipped rather than run.
    pub let skipped: bool

    let body: fn() -> any

    #: Create a test that runs `body`.
    pub fn init(self, name: str, body: fn() -> any, skipped: bool = false) {
        if name.len() == 0 { throw ValueError("a test needs a name") }
        self.name = name
        self.body = body
        self.skipped = skipped
    }

    #: Run the body between the two hooks and return what happened.
    #:
    #: Never raises: an `AssertionError` becomes `Outcome.Failed`, any other
    #: exception becomes `Outcome.Errored`; the teardown hook always runs.
    #:
    #: ```
    #: Test("passes", fn() { assert_true(true) }).run().outcome.is_passed()    # true
    #: Test("fails", fn() { assert_true(false) }).run().outcome.is_failure()   # true
    #: ```
    pub fn run(
        self,
        suite: str = "",
        before: fn() -> any = noop,
        after: fn() -> any = noop
    ) -> TestResult {
        if self.skipped {
            return TestResult(self.name, suite, Outcome.Skipped, Duration.zero(), "", "")
        }
        let start = Instant.now()
        var outcome = Outcome.Passed
        var message = ""
        var trace = ""
        try {
            before()
            self.body()
        } catch failure: AssertionError {
            outcome = Outcome.Failed
            message = failure.message
            trace = _current_trace()
        } catch error: Error {
            outcome = Outcome.Errored
            message = f"{type_of(error)}: {error.message}"
            trace = _current_trace()
        }
        try {
            after()
        } catch error: Error {
            if not outcome.is_failure() {
                outcome = Outcome.Errored
                message = f"teardown raised {type_of(error)}: {error.message}"
                trace = _current_trace()
            }
        }
        return TestResult(self.name, suite, outcome, start.elapsed(), message, trace)
    }
}

#: A named group of tests sharing setup and teardown hooks.
#:
#: ```
#: let suite = Suite("squares")
#: for value in [1, 2, 3] { suite.test(f"squares {value}", fn() { assert_true(true) }) }
#: suite.run().len()    # 3
#: ```
pub class Suite {
    #: The name reported for this suite.
    pub let name: str

    var tests: list[Test]
    var before_each: fn() -> any
    var after_each: fn() -> any
    var before_all: fn() -> any
    var after_all: fn() -> any

    #: Create an empty suite called `name`.
    pub fn init(self, name: str) {
        self.name = name
        self.tests = []
        self.before_each = noop
        self.after_each = noop
        self.before_all = noop
        self.after_all = noop
    }

    #: Add a test that runs `body`.
    pub fn test(self, name: str, body: fn() -> any, skip: bool = false) -> void {
        self.tests.push(Test(name, body, skip))
    }

    #: Run `hook` before every test in this suite.
    pub fn setup(self, hook: fn() -> any) -> void { self.before_each = hook }

    #: Run `hook` after every test in this suite, pass or fail.
    pub fn teardown(self, hook: fn() -> any) -> void { self.after_each = hook }

    #: Run `hook` once, before the suite's first test.
    #:
    #: Paid once, so put an expensive fixture here — but it's shared, and a
    #: test that mutates it affects every test after it.
    pub fn setup_all(self, hook: fn() -> any) -> void { self.before_all = hook }

    #: Run `hook` once, after the suite's last test.
    pub fn teardown_all(self, hook: fn() -> any) -> void { self.after_all = hook }

    #: The number of tests added so far.
    pub fn len(self) -> int { return self.tests.len() }

    #: Run every test in order and return their results.
    #:
    #: A `setup_all` failure fails every test in the suite instead of aborting
    #: the run, since those tests needed the fixture it never built.
    pub fn run(self) -> list[TestResult] {
        let results: list[TestResult] = []
        try {
            self.before_all()
        } catch error: Error {
            let reason = f"suite setup raised {type_of(error)}: {error.message}"
            let trace = _current_trace()
            for test in self.tests {
                results.push(
                    TestResult(
                        test.name,
                        self.name,
                        Outcome.Errored,
                        Duration.zero(),
                        reason,
                        trace
                    )
                )
            }
            return results
        }
        for test in self.tests {
            results.push(test.run(self.name, self.before_each, self.after_each))
        }
        try {
            self.after_all()
        } catch error: Error {
            results.push(
                TestResult(
                    "teardown_all",
                    self.name,
                    Outcome.Errored,
                    Duration.zero(),
                    f"{type_of(error)}: {error.message}",
                    _current_trace()
                )
            )
        }
        return results
    }

    fn __len__(self) -> int { return self.tests.len() }
}

#: The results of a whole run, and the summary printed from them.
pub class Report {
    #: Every result, in the order the tests ran.
    pub let results: list[TestResult]

    #: Collect `results` into a report.
    pub fn init(self, results: list[TestResult]) { self.results = results }

    #: How many tests passed.
    pub fn passed(self) -> int {
        var total = 0
        for result in self.results {
            if result.outcome.is_passed() { total += 1 }
        }
        return total
    }

    #: How many tests failed an assertion or raised.
    pub fn failed(self) -> int { return self.failures().len() }

    #: How many tests were declared but not run.
    pub fn skipped(self) -> int {
        var total = 0
        for result in self.results {
            if result.outcome.is_skipped() { total += 1 }
        }
        return total
    }

    #: How many results there are in all, skipped tests included.
    pub fn total(self) -> int { return self.results.len() }

    #: The results that failed, in the order they ran.
    pub fn failures(self) -> list[TestResult] {
        return [result for result in self.results if result.outcome.is_failure()]
    }

    #: The total time spent inside test bodies.
    pub fn duration(self) -> Duration {
        var nanos = 0
        for result in self.results { nanos += result.duration.to_nanos() }
        return Duration(nanos)
    }

    #: Return 0 when everything passed and 1 when anything did not.
    pub fn exit_code(self) -> int {
        if self.failed() > 0 { return 1 }
        return 0
    }

    #: Print the failures in full, then the counts.
    pub fn print_summary(self) -> void {
        let broken = self.failures()
        if broken.len() > 0 {
            print("")
            print(bold("FAILURES"))
            for result in broken {
                let heading = _colored(result.outcome, result.outcome.label())
                print("  " + heading + "  " + bold(result.full_name()))
                for line in result.message.split("\n") { print("        " + line) }
                for line in result.trace.split("\n") {
                    if line.len() > 0 { print(dim("        " + line)) }
                }
            }
        }
        print("")
        let skipped = self.skipped()
        let tail = skipped > 0 ? f", {skipped} skipped" : ""
        let counts = f"{self.passed()} passed, {self.failed()} failed{tail}, " +
            f"{self.total()} total"
        let paint = self.failed() > 0 ? red : green
        print(paint(counts) + dim(" in " + _duration_text(self.duration())))
    }
}

# --- Declaring and running tests ----------------------------------------------
var _suites: list[Suite] = []
var _current: Suite? = null

#: Declare a suite named `name`, whose body calls `it` for each of its tests.
#:
#: Registered for `run_all` but also returned, for a caller that wants to run
#: it alone. Describes may nest: an inner `it` attaches to the inner suite.
#:
#: ```
#: let suite = describe("empty", fn() { })
#: suite.len()    # 0
#: ```
pub fn describe(name: str, body: fn() -> any) -> Suite {
    let suite = Suite(name)
    let enclosing = _current
    _current = suite
    defer { _current = enclosing }
    body()
    _suites.push(suite)
    return suite
}

#: Declare a test inside the enclosing `describe`.
#:
#: Raises `RuntimeError` outside a describe block. `skip: true` declares a
#: test without running it, still counted rather than silently missing.
pub fn it(name: str, body: fn() -> any, skip: bool = false) -> void {
    let suite = _current
    if suite is null {
        throw RuntimeError(f"it({repr(name)}) must be called inside a describe block")
    }
    suite.test(name, body, skip)
}

#: Run every registered suite, print the results, and return the report.
#:
#: The registry is cleared on the way out, so a second call won't re-run the
#: same suites.
pub fn run_all(verbose: bool = true) -> Report {
    let results: list[TestResult] = []
    for suite in _suites {
        if verbose and suite.len() > 0 { print(bold(suite.name)) }
        for result in suite.run() {
            results.push(result)
            if verbose { print("  " + result.to_str()) }
        }
    }
    reset()
    let report = Report(results)
    report.print_summary()
    return report
}

#: Forget every registered suite.
#:
#: Public so the framework's own tests can reset the registry without leaking
#: their suites into the run that's testing them.
pub fn reset() -> void {
    _suites = []
    _current = null
}

#: Return the interpreter's traceback for the exception being handled.
#:
#: The primitive may return either text or a list of frames; both are folded
#: into one string here.
fn _current_trace() -> str {
    let raw = __prim__.traceback()
    if raw is null { return "" }
    if isinstance(raw, list) { return "\n".join([str(frame) for frame in raw]) }
    return str(raw)
}
