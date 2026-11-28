#: `std.os`'s process surface, over the `os_spawn` primitive (spec §10).
#:
#: The primitive was specified and never implemented, so `run`, `run_checked`,
#: `shell`, `spawn` and every `Process` method raised `NameError` — and so did
#: `hostname`, `username` and `pid`, which all derive their answer from a child
#: process. These pin the contract the module documents: PATH lookup, the exit
#: status, the two output streams captured separately, `cwd` and `environment`,
#: standard input, and a live child that can be read, waited for and signalled.
from std.os import SIGTERM, cpu_count, hostname, pid, run, run_checked
from std.os import shell, spawn, username, which
from std.test import assert_eq, assert_false, assert_gt, assert_throws, assert_true

#: A live child: write to it, read what it answers, wait for its status.
fn test_spawn_talks_to_a_running_child() -> void {
    let child = spawn(["sh", "-c", "read line; echo got $line; exit 7"])
    assert_gt(child.pid, 0)
    child.write_line("ping")
    child.close_stdin()
    assert_eq(child.read_line(), "got ping")
    assert_eq(child.wait(), 7)
    assert_eq(child.wait(), 7)
    assert_eq(child.poll(), 7)
    assert_false(child.is_running())
}
