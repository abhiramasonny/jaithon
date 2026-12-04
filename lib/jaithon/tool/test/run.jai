from jaithon.tool.doc import module_name_of
from std.fmt import green, red
from std.io import read_file
from std.test import Outcome, Test, TestResult
from std.time import Duration
from .discover import _SCAN_NAMES, _scan_test_names, test_functions

#: A `parse` result for `path` when it does not parse, else nothing: the
#: answer the runner gave before it found names without parsing.
fn _unless_unparseable(source: str, path: str, suite: str) -> list[TestResult] {
    if not _SCAN_NAMES { return [] }
    try {
        let _names = test_functions(source, path)
    } catch error: ParseError {
        return [_broken(suite, "parse", error.message)]
    }
    return []
}

#: Run every test in one file and return the results.
#:
#: `filter`, when given, keeps only tests whose `module:name` contains it.
#:
#: Each file runs in a namespace of its own: run in the runner's namespace, a
#: test file's `import std.str as str` would rebind the runner's own `str`
#: and break the next report, and files could no longer be run in any order.
pub fn run_file(path: str, filter: str?, verbose: bool) -> list[TestResult] {
    let source = read_file(path)
    let suite = module_name_of(path)
    #: The names come from the tokens when they can: the parse that used to
    #: find them was the second full compile of every file. Anything the scan
    #: cannot settle -- no test wanted, or a file that will not load -- goes
    #: back to the parse, so what is reported is the same either way.
    var names = if _SCAN_NAMES { _scan_test_names(source) } else { null }
    if names is null {
        try {
            names = test_functions(source, path)
        } catch error: ParseError {
            return [_broken(suite, "parse", error.message)]
        }
    }

    let wanted = [name for name in names ?? [] if _matches(suite, name, filter)]
    if wanted.len() == 0 { return _unless_unparseable(source, path, suite) }

    let namespace = f"<test {path}>"
    try {
        __prim__.exec(source, namespace, path)
    } catch error: Error {
        let unparseable = _unless_unparseable(source, path, suite)
        if unparseable.len() > 0 { return unparseable }
        return [_broken(suite, "load", f"{type_of(error)}: {error.message}")]
    }

    let results: list[TestResult] = []
    for name in wanted {
        let call = name + "()"
        let result = Test(name, fn() -> any { return __prim__.exec(call, namespace) }).run(suite)
        if verbose { print("  " + result.to_str()) }
        results.push(result)
    }
    return results
}

pub fn _matches(suite: str, name: str, filter: str?) -> bool {
    if filter is null { return true }
    return f"{suite}:{name}".contains(filter)
}

pub fn _broken(suite: str, stage: str, message: str) -> TestResult {
    return TestResult(stage, suite, Outcome.Errored, Duration.zero(), message, "")
}

pub fn _file_line(path: str, results: list[TestResult]) -> str {
    var passed = 0
    var failed = 0
    for result in results {
        if result.outcome.is_passed() { passed += 1 }
        if result.outcome.is_failure() { failed += 1 }
    }
    let counts = if failed == 0 {
        green(f"{passed} ok")
    } else {
        red(f"{passed} ok, {failed} failed")
    }
    return module_name_of(path) + "  " + counts
}
