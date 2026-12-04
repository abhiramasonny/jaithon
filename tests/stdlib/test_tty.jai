from std.io import open
from std.os import isatty as os_isatty
from std.test import assert_eq, assert_false, assert_throws, assert_true
from std.tty import Pty, cbreak, isatty, raw, read_key, ready, with_cbreak, with_raw

fn test_a_pty_slave_is_a_terminal_and_a_pipe_is_not() {
    let pty = Pty()
    assert_true(isatty(pty.slave))
    assert_true(os_isatty(pty.master))
    assert_false(isatty(1234))
    pty.close()
}

fn test_a_file_knows_it_is_not_a_tty() {
    let file = open("/dev/null")
    assert_false(file.is_tty())
    file.close()
    assert_false(file.is_tty())
}

fn test_cbreak_reads_one_key_without_a_newline() {
    let pty = Pty()
    let mode = cbreak(pty.slave)
    pty.type_keys("a")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "a")
    assert_eq(read_key(timeout_ms: 0, fd: pty.slave), null)
    mode.restore()
    pty.close()
}

fn test_arrow_keys_and_escape_are_named() {
    let pty = Pty()
    let mode = raw(pty.slave)
    pty.type_keys("\u{1b}[A\u{1b}[D\u{1b}[3~x\u{1b}")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "up")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "left")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "delete")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "x")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "escape")
    mode.restore()
    pty.close()
}

fn test_multibyte_keys_arrive_whole() {
    let pty = Pty()
    let mode = raw(pty.slave)
    pty.type_keys("\u{e9}")
    assert_eq(read_key(timeout_ms: 500, fd: pty.slave), "\u{e9}")
    mode.restore()
    pty.close()
}

fn test_a_read_with_a_timeout_returns_null_when_nothing_comes() {
    let pty = Pty()
    let mode = cbreak(pty.slave)
    assert_false(ready(pty.slave, 0))
    assert_eq(read_key(timeout_ms: 20, fd: pty.slave), null)
    mode.restore()
    pty.close()
}

fn test_the_scoped_forms_restore_the_terminal() {
    let pty = Pty()
    let seen = with_cbreak(fn() -> any {
        pty.type_keys("q")
        return read_key(timeout_ms: 500, fd: pty.slave)
    }, pty.slave)
    assert_eq(seen, "q")
    let again = with_raw(fn() -> any {
        pty.type_keys("w")
        return read_key(timeout_ms: 500, fd: pty.slave)
    }, pty.slave)
    assert_eq(again, "w")
    pty.close()
}

fn test_modes_need_a_low_descriptor() {
    assert_throws(ValueError, || cbreak(1234))
}
