#: The test runner behind `jaithon test`.
#:
#: Discovery is by convention only — a file and its top-level, no-argument
#: functions named `test_*` — so there is no registration list to forget.
#: `--doc` instead runs every fenced block in a `#:` comment as a test; a
#: line with a trailing `# value` comment asserts that value, which is what
#: keeps stale examples from passing silently.
#:
#: ```
#: expected_of("f(1)   # 2")          # "2"
#: expected_of("f(1)")                # null
#: is_test_name("test_adds")          # true
#: is_test_name("tester")             # false
#: ```
from .test.discover import TEST_PREFIX, _scan_test_names, is_test_file, is_test_name
from .test.discover import test_functions
from .test.driver import main
from .test.examples import code_of, example_program, expected_of, run_doc_examples
from .test.run import run_file

export { TEST_PREFIX, _scan_test_names, is_test_file, is_test_name, test_functions }
export { main }
export { code_of, example_program, expected_of, run_doc_examples }
export { run_file }
