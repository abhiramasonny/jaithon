from jaithon.tool.doc import module_name_of
from jaithon.tool.fmt import expand_paths, tail_arguments
from std.fmt import bold
from std.io import print_err
from std.os import argv, cpu_count
from std.test import Report, TestResult
from .discover import is_test_file
from .examples import run_doc_examples
from .options import _Options
from .run import _file_line, run_file
from .shard import _emit_shard
from .workers import _FORK_WORKERS, _run_forked, _run_sharded

#: Run `jaithon test`.
#:
#: ```text
#: jaithon test [--verbose] [--doc] [--filter=substring] [paths...]
#: ```
#:
#: With no path, `tests` is searched (or `lib` when `--doc` is given). Exits
#: 1 when anything failed — what the CI gate reads.
pub fn main(args: list[str]) -> int {
    let options = _Options.parse(tail_arguments(args, "test"))
    if options.usage_error is not null {
        print_err(f"jaithon test: {options.usage_error}")
        print_err("usage: jaithon test [--verbose] [--doc] [--filter=substring] [paths...]")
        return 2
    }

    let paths = if options.doc {
        expand_paths(options.paths)
    } else {
        expand_paths(options.paths, is_test_file)
    }
    #: One file per core unless asked otherwise. A worker is always 1, which
    #: is what stops it spawning workers of its own.
    let wanted = if options.shard { 1 } else { options.jobs }
    #: `--gc-stress` is the CLI's, and it never reached this tool's argv(),
    #: which holds only the binary: the check here read argv() and was always
    #: false, so a stress run went parallel and its spawned workers -- started
    #: without the flag -- ran every test unstressed (tests/stdlib at
    #: `--gc-stress=20`: 2.4s; actually stressed, 75s). The collector's own
    #: state says whether this process is stressed. A forked worker inherits
    #: it, and runs with a heap of its own file's size, so a stress run stays
    #: parallel there; a spawned one would not, so without forking it is
    #: sequential, as it was always meant to be.
    let stats: dict[str, any] = __prim__.gc_stats()
    let stressed = stats.get("stress") == true
    let limit = if stressed and not _FORK_WORKERS {
        1
    } elif wanted > 0 {
        wanted
    } else {
        min(cpu_count(), paths.len())
    }

    if limit > 1 and paths.len() > 1 {
        #: `args` here is the tool's own arguments, not the process's, so the
        #: binary has to come from os.argv().
        let exe = argv()[0]
        let results = if _FORK_WORKERS {
            _run_forked(exe, paths, options, limit)
        } else {
            _run_sharded(exe, paths, options, limit)
        }
        if results.len() == 0 {
            print_err("jaithon test: no tests found")
            return 1
        }
        let report = Report(results)
        report.print_summary()
        return report.exit_code()
    }

    if options.shard {
        #: A worker prints `@@R` lines and nothing else; the parent formats
        #: the file lines and the summary so the output is byte-identical to
        #: the sequential runner's.
        var shard_results: list[TestResult] = []
        for path in paths {
            let found = if options.doc {
                run_doc_examples(path, options.filter, false)
            } else {
                run_file(path, options.filter, false)
            }
            shard_results.extend(found)
        }
        _emit_shard(shard_results)
        return 0
    }

    let results: list[TestResult] = []
    for path in paths {
        if options.verbose { print(bold(module_name_of(path))) }
        let found = if options.doc {
            run_doc_examples(path, options.filter, options.verbose)
        } else {
            run_file(path, options.filter, options.verbose)
        }
        if found.len() == 0 { continue }
        if not options.verbose { print(_file_line(path, found)) }
        results.extend(found)
    }

    if results.len() == 0 {
        print_err("jaithon test: no tests found")
        return 1
    }
    let report = Report(results)
    report.print_summary()
    return report.exit_code()
}
