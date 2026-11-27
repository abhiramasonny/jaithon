from std.fmt import dim, fixed, green, red, yellow
from std.time import Duration

#: How a single test ended.
pub enum Outcome {
    #: The body ran to the end without raising.
    Passed,
    #: An assertion in the body was not met, so the body raised
    #: `AssertionError`. The failure is the test doing its job.
    Failed,
    #: The body raised something that was not an `AssertionError`, or a hook
    #: around it did. The fault could be in the test as much as the code it
    #: was checking, since no verdict was reached.
    Errored,
    #: The test was declared with `skip: true` and never run. It is counted
    #: separately from passes, so a disabled test stays visible instead of
    #: vanishing from the totals.
    Skipped,

    #: Report whether this outcome should turn the run red.
    pub fn is_failure(self) -> bool {
        return match self {
            Outcome.Failed => true,
            Outcome.Errored => true,
            Outcome.Passed => false,
            Outcome.Skipped => false,
        }
    }

    #: Report whether the test ran and passed.
    pub fn is_passed(self) -> bool {
        return match self {
            Outcome.Passed => true,
            _ => false,
        }
    }

    #: Report whether the test was declared but not run.
    pub fn is_skipped(self) -> bool {
        return match self {
            Outcome.Skipped => true,
            _ => false,
        }
    }

    #: Return the short label the runner prints in its left column.
    pub fn label(self) -> str {
        return match self {
            Outcome.Passed => "pass",
            Outcome.Failed => "FAIL",
            Outcome.Errored => "ERROR",
            Outcome.Skipped => "skip",
        }
    }
}

#: What one test did, and how long it took doing it.
pub class TestResult {
    #: The name given to `it` or `Suite.test`.
    pub let name: str

    #: The name of the suite the test belongs to, empty when it has none.
    pub let suite: str

    #: How the test ended.
    pub let outcome: Outcome

    #: How long the body ran, its setup and teardown hooks included.
    pub let duration: Duration

    #: The failure message, empty when the test passed.
    pub let message: str

    #: The interpreter traceback for the failure, empty when the test passed.
    pub let trace: str

    #: Record the outcome of one test.
    pub fn init(
        self,
        name: str,
        suite: str,
        outcome: Outcome,
        duration: Duration,
        message: str,
        trace: str
    ) {
        self.name = name
        self.suite = suite
        self.outcome = outcome
        self.duration = duration
        self.message = message
        self.trace = trace
    }

    #: Return the test's name qualified by its suite.
    #:
    #: ```
    #: let result = TestResult("adds", "math", Outcome.Passed, Duration.zero(), "", "")
    #: result.full_name()    # "math > adds"
    #: ```
    pub fn full_name(self) -> str {
        if self.suite.len() == 0 { return self.name }
        return self.suite + " > " + self.name
    }

    #: Return the one-line form the runner prints as the suite runs.
    pub fn to_str(self) -> str {
        let label = _colored(self.outcome, self.outcome.label())
        return f"{label}  {self.name}  " + dim(_duration_text(self.duration))
    }

    fn __str__(self) -> str { return self.to_str() }
}

pub fn _colored(outcome: Outcome, text: str) -> str {
    return match outcome {
        Outcome.Passed => green(text),
        Outcome.Failed => red(text),
        Outcome.Errored => red(text),
        Outcome.Skipped => yellow(text),
    }
}

pub fn _duration_text(duration: Duration) -> str { return _duration_of(duration.to_seconds()) }

#: Render `seconds` in the largest unit that leaves it above 1.
pub fn _duration_of(seconds: float) -> str {
    if seconds < 1e-6 { return fixed(seconds * 1e9, 1) + "ns" }
    if seconds < 1e-3 { return fixed(seconds * 1e6, 2) + "us" }
    if seconds < 1.0 { return fixed(seconds * 1e3, 3) + "ms" }
    return fixed(seconds, 3) + "s"
}
