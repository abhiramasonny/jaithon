from jaithon.tool.doc import module_name_of
from std.fmt import bold
from std.io import Path, print_err, read_bytes
from std.os import argv, env, spawn, temp_dir
from std.test import TestResult
from .examples import run_doc_examples
from .history import _History
from .options import _Options
from .run import _broken, _file_line, run_file
from .shard import _emit_shard, _parse_shard

#: Run each path in its own process, `limit` at a time.
#:
#: MEASURED: the jaicv suite is 100.0s in one process and 37.2s across eight,
#: and 37.2s is what `test_against_opencv.jai` costs on its own -- so the
#: parallelism is near-perfect and that one file is the whole remaining
#: ceiling. Per-process startup does not eat it: three files cost 40.1s run
#: separately against 41.6s in one process, because loading a module twice is
#: cheaper than the suite is long.
#:
#: Processes rather than threads: the VM has one heap and one collector, and
#: nothing about it is thread-safe.
pub fn _run_sharded(exe: str, paths: list[str], options: _Options, limit: int) -> list[TestResult] {
    var running: list[any] = []
    var captured: dict[str, str] = {}
    #: Warnings a test file raises while compiling go to the CHILD's stderr.
    #: Dropping them would make a parallel run quieter than a sequential one,
    #: which is a real difference in output and was caught by diffing the two.
    var noise: dict[str, str] = {}
    var failures: dict[str, int] = {}
    var next_path = 0

    fn launch(path: str) -> void {
        let process = spawn(_worker_command(exe, path, options))
        #: Nothing is ever written to it; a test reading it gets end of input.
        process.close_stdin()
        running.push((path, process))
    }

    while next_path < paths.len() or running.len() > 0 {
        while running.len() < limit and next_path < paths.len() {
            launch(paths[next_path])
            next_path += 1
        }
        #: `read_stdout` blocks until the child closes it, which is what makes
        #: this a wait as well as a read. Draining the oldest first keeps the
        #: reported order the same as the sequential runner's.
        let (path, process) = running[0]
        captured[path] = process.read_stdout()
        noise[path] = process.read_stderr()
        let status = process.wait()
        if status != 0 { failures[path] = status }
        running = running[1:]
    }
    return _report_shards(paths, captured, noise, failures, options)
}

#: The command that runs `path` alone in a worker process.
#:
#: The tool's own flags come from `options`: argv() here is only the binary,
#: so a worker rebuilt from it ran without `--doc` or `--filter` -- a parallel
#: `test --doc` found no tests at all, and `--filter` filtered nothing. What
#: argv() does carry past the binary is still passed on, so a CLI flag that
#: ever shows up there reaches the worker too.
fn _worker_command(exe: str, path: str, options: _Options) -> list[str] {
    let own = argv()
    var command = [exe]
    #: A forked worker inherits this process's collector; one started from
    #: scratch only knows the cadence if it is told, and without it a stress
    #: run ran every such file (all of the GPU ones) unstressed.
    let every = _stress_every()
    if every > 0 { command.push(f"--gc-stress={every}") }
    command.extend(["test", "--_shard", "--jobs=1"])
    if options.doc { command.push("--doc") }
    let filter = options.filter
    if filter is not null { command.push("--filter=" + filter) }
    var index = 1
    while index < own.len() {
        let argument = own[index]
        #: `test` itself, the paths, and the flags rebuilt above.
        let is_path = not argument.starts_with("-")
        let is_jobs = argument.starts_with("--jobs") or argument.starts_with("-j")
        let is_own = argument == "--doc" or argument.starts_with("--filter") or argument == "-k"
        if not is_path and not is_jobs and not is_own { command.push(argument) }
        index += 1
    }
    command.push(path)
    return command
}

#: Print each file's results in path order, as the sequential runner would.
#:
#: `failures` maps a path to the status its worker died with; a file that
#: died before reporting anything is an error rather than a silent omission.
fn _report_shards(
    paths: list[str],
    captured: dict[str, str],
    noise: dict[str, str],
    failures: dict[str, int],
    options: _Options
) -> list[TestResult] {
    let results: list[TestResult] = []
    for path in paths {
        let text = captured.get(path) ?? ""
        var found = _parse_shard(text)
        let status = failures.get(path)
        if found.len() == 0 and status is not null {
            let message = f"the test process exited with status {status} before reporting"
            found = [_broken(module_name_of(path), "crash", message)]
        }
        let complaints = noise.get(path) ?? ""
        if complaints.len() > 0 {
            #: Standard output is buffered and standard error is not: without
            #: the flush, a reader of both through one pipe (run_tests.sh uses
            #: 2>&1) got a warning spliced into the middle of a result line,
            #: wherever the buffer happened to fill, and misnamed that test.
            __prim__.io_flush(1)
            print_err(complaints.rstrip())
        }
        #: Same shape as the sequential runner: per-test lines when verbose,
        #: the one-line summary when not. Printing the summary either way made
        #: a parallel run unparseable to anything reading for `  pass  `. The
        #: sequential runner names every file when verbose, tests or not.
        if options.verbose { print(bold(module_name_of(path))) }
        if found.len() == 0 { continue }
        if options.verbose {
            for result in found { print("  " + result.to_str()) }
        } else {
            print(_file_line(path, found))
        }
        results.extend(found)
    }
    return results
}

#: JAITHON_TEST_FORK=0 goes back to starting a fresh `jaithon test --_shard`
#: process per file; read once.
pub let _FORK_WORKERS: bool = (env("JAITHON_TEST_FORK") ?? "1") != "0"

#: Run each path in a forked copy of this process, `limit` at a time.
#:
#: A spawned worker spends ~42M cycles loading the front end and the runner
#: and ~130M more having the checker parse the signatures of `std.test`'s
#: import closure -- for a small test file that is three quarters of its cost
#: (tests/lang: 21.7G cycles across 107 workers against 6.3G in one process).
#: A fork starts from this runner with all of that already done, and is still
#: a process of its own, so a file gets fresh module state, a crash or a call
#: to exit takes out only that file, and the result is attributed to it.
#:
#: A forked child cannot use the GPU (see _NEEDS_EXEC), so a file that loads
#: a native framework is run again in a worker started from scratch.
#:
#: Children are reaped in the order they finish, not the order they started:
#: draining the oldest first left every free core idle behind one slow file
#: (the unit list: 33.8s wall for 82s of CPU on 12 cores). Output goes to two
#: files per child rather than pipes, so no child can block on a full pipe,
#: and is printed in path order at the end.
pub fn _run_forked(exe: str, paths: list[str], options: _Options, limit: int) -> list[TestResult] {
    let scratch = _scratch_dir()
    if scratch is null {
        #: Nowhere to put the children's output -- TMPDIR missing, read-only
        #: or full. Workers started from scratch report over pipes and need no
        #: files, so run every file that way instead.
        return _run_sharded(exe, paths, options, limit)
    }
    _warm_for_children()
    let history = _History.load(paths, options)
    let order = history.slowest_first(paths)
    var captured: dict[str, str] = {}
    var noise: dict[str, str] = {}
    var failures: dict[str, int] = {}
    var running: dict[int, int] = {}
    var started: dict[int, int] = {}
    var spawned: set[int] = set()
    #: Files whose forked child exited with _NEEDS_EXEC in this run.
    var refused: set[int] = set()
    var again: list[int] = []
    #: A build with Metal linked in refuses to fork, and every file is spawned.
    var can_fork = true
    #: The output files go whatever happens here; a runner that died part way
    #: used to leave its directory under TMPDIR behind.
    try {
        var next_order = 0
        while next_order < order.len() or again.len() > 0 or running.len() > 0 {
            while running.len() < limit and (again.len() > 0 or next_order < order.len()) {
                let from_queue = again.len() == 0
                let index = if from_queue { order[next_order] } else { again.pop() }
                if from_queue { next_order += 1 }
                let base = f"{scratch}/{index}"
                started[index] = __prim__.time_mono()
                if not from_queue or not can_fork or history.needs_exec(paths[index]) {
                    let command = _worker_command(exe, paths[index], options)
                    let child = __prim__.os_spawn_to(command, base + ".out", base + ".err")
                    running[child] = index
                    spawned.add(index)
                    continue
                }
                var child = -1
                try {
                    child = __prim__.os_fork_to(base + ".out", base + ".err")
                } catch _refused: OSError {
                    can_fork = false
                    again.push(index)
                    continue
                }
                if child == 0 { _run_child(paths[index], options) }
                running[child] = index
            }
            let done = __prim__.os_wait_any()
            let index = running.get(done[0])
            if index is null { continue }
            running.remove(done[0])
            if done[1] == _NEEDS_EXEC and index not in spawned {
                refused.add(index)
                again.push(index)
                continue
            }
            let path = paths[index]
            let base = f"{scratch}/{index}"
            history.record_time(path, __prim__.time_mono() - (started.get(index) ?? 0))
            if index in refused {
                history.needed_exec(path)
            } elif index in spawned {
                history.spawned_on_record(path)
            } else {
                history.forked(path)
            }
            captured[path] = _take_file(base + ".out")
            noise[path] = _take_file(base + ".err")
            if done[1] != 0 { failures[path] = done[1] }
        }
    } finally {
        _remove_quietly(Path(scratch), true)
    }
    history.save()
    return _report_shards(paths, captured, noise, failures, options)
}

#: The status a forked child exits with when it was about to load a native
#: framework. Frameworks that talk to a system service over XPC refuse a
#: process that was forked and not exec'd -- Metal's shader compiler reports
#: "the process is unavailable" and every GPU test fails -- so the loader
#: stops the child before it tries (JAI_EXIT_NEEDS_EXEC in native.h).
const _NEEDS_EXEC: int = 75

#: The collector's stress cadence in this process, 0 when not stressed.
fn _stress_every() -> int {
    let stats: dict[str, any] = __prim__.gc_stats()
    if stats.get("stress") != true { return 0 }
    let every = stats.get("stress_every")
    return if every is int { every } else { 1 }
}

#: The child's whole life: run one file, print its `@@R` lines, exit. It must
#: never return into the parent's loop, whatever goes wrong.
fn _run_child(path: str, options: _Options) -> void {
    var code = 70
    #: The exit is in a `finally` so that nothing, caught or not, can carry
    #: this child up into the parent's loop -- where it would run the parent's
    #: cleanup and delete the directory every other child is writing to.
    try {
        let found = if options.doc {
            run_doc_examples(path, options.filter, false)
        } else {
            run_file(path, options.filter, false)
        }
        _emit_shard(found)
        code = 0
    } catch error: Error {
        print_err(f"jaithon test: {path}: {type_of(error)}: {error.message}")
    } finally {
        __prim__.os_exit(code)
    }
}

#: Have the checker parse `std.test`'s signatures once, here, so every child
#: inherits them instead of parsing them again. Only signatures: running a
#: test module's imports here would share their state between files.
fn _warm_for_children() -> void {
    try {
        __prim__.exec("from std.test import assert_eq\nlet _ = assert_eq\n", "<test warm-up>")
    } catch _error: Error {
    }
}

const _SCRATCH_ATTEMPTS: int = 16

#: A fresh directory under the temp dir for the children's output files, or
#: null when none can be made. Bounded: a missing or read-only temp dir fails
#: every attempt, and retrying without end hung the runner with no output.
fn _scratch_dir() -> str? {
    let base = temp_dir() + "/jaithon-test-" + str(__prim__.time_wall())
    for attempt in 0.._SCRATCH_ATTEMPTS {
        let candidate = if attempt == 0 { base } else { f"{base}-{attempt}" }
        if Path(candidate).exists() { continue }
        try {
            Path(candidate).mkdir()
            return candidate
        } catch _error: Error {
        }
    }
    return null
}

fn _take_file(path: str) -> str {
    let file = Path(path)
    if not file.exists() { return "" }
    let text = _text_of(file)
    _remove_quietly(file, false)
    return text
}

#: A child's output as text. A test may print bytes that are not UTF-8; then
#: every byte past ASCII shows as U+FFFD, rather than a decoding error taking
#: the whole runner down with every other file's results.
fn _text_of(file: Path) -> str {
    try {
        return file.read_text()
    } catch _error: Error {
    }
    let shown: list[str] = []
    for byte in read_bytes(file.text).to_list() {
        shown.push(if byte < 128 { chr(byte) } else { "\u{FFFD}" })
    }
    return "".join(shown)
}

fn _remove_quietly(path: Path, recursive: bool) -> void {
    try {
        path.remove(recursive)
    } catch _error: Error {
    }
}
