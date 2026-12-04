from std.test import assert_eq, assert_true
from std.tty import Pty, cbreak, read_key, ready

fn test_cbreak_turns_echo_off_and_restore_turns_it_on() {
    let pty = Pty()
    let mode = cbreak(pty.slave)
    pty.type_keys("a")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "a")
    assert_eq(pty.output(), "")
    mode.restore()
    mode.restore()
    pty.type_keys("b")
    assert_true(ready(pty.master, 500))
    assert_eq(pty.output(), "b")
    pty.close()
}
