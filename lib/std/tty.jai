#: Terminals: detecting one, cbreak and raw mode that put the settings back, and
#: key reads that never block unless asked to.
#:
#: Keys are read straight from the descriptor, so do not mix them with
#: `std.io.read_line` on the same stream: that reader reads ahead.
#:
#: ```
#: if isatty(0) {
#:     with_cbreak(fn() -> any {
#:         let key = read_key(timeout_ms: 1000)
#:         return key
#:     })
#: }
#: ```
#:
#: `Pty` opens a pseudo terminal, which is how the tests drive all of this
#: without a real terminal.

#: Keep Ctrl-C and the other signal keys, read a byte at a time without echo.
pub const CBREAK = 1

#: Pass every byte through, signal keys included.
pub const RAW = 2

let _KEYS: dict[str, str] = {
    "[A": "up",
    "[B": "down",
    "[C": "right",
    "[D": "left",
    "OA": "up",
    "OB": "down",
    "OC": "right",
    "OD": "left",
    "[H": "home",
    "[F": "end",
    "OH": "home",
    "OF": "end",
    "[3~": "delete",
    "[5~": "page_up",
    "[6~": "page_down",
}

#: Whether descriptor `fd`, or an open `File`, is a terminal.
pub fn isatty(fd: any) -> bool { return __prim__.os_isatty(fd) }

#: A terminal's saved settings, restored by `restore` and at process exit.
pub class TerminalMode {
    pub let fd: int
    var active: bool

    pub fn init(self, fd: int, mode: int) {
        let _changed = __prim__.os_tty_mode(fd, mode)
        self.fd = fd
        self.active = true
    }

    #: Put the settings back as they were. Safe to call twice.
    pub fn restore(self) -> void {
        if not self.active { return }
        self.active = false
        let _restored = __prim__.os_tty_restore(self.fd)
    }
}

#: Switch `fd` to cbreak mode. Raises `OSError` when it is not a terminal.
pub fn cbreak(fd: int = 0) -> TerminalMode { return TerminalMode(fd, CBREAK) }

#: Switch `fd` to raw mode. Raises `OSError` when it is not a terminal.
pub fn raw(fd: int = 0) -> TerminalMode { return TerminalMode(fd, RAW) }

#: Run `body` in cbreak mode and restore the terminal however it ends.
pub fn with_cbreak(body: fn() -> any, fd: int = 0) -> any {
    let mode = cbreak(fd)
    try {
        return body()
    } finally {
        mode.restore()
    }
}

#: Run `body` in raw mode and restore the terminal however it ends.
pub fn with_raw(body: fn() -> any, fd: int = 0) -> any {
    let mode = raw(fd)
    try {
        return body()
    } finally {
        mode.restore()
    }
}

#: Whether a byte can be read from `fd` within `timeout_ms` (0 asks without waiting).
pub fn ready(fd: int = 0, timeout_ms: int = 0) -> bool {
    return __prim__.os_fd_poll(fd, timeout_ms)
}

fn _utf8_length(lead: int) -> int {
    if lead >= 0xF0 { return 4 }
    if lead >= 0xE0 { return 3 }
    if lead >= 0xC0 { return 2 }
    return 1
}

#: The next key as text, or null when none arrives within `timeout_ms`
#: (the default 0 never waits) or the stream has ended.
#:
#: A printable key is its character, a control key its control byte as a
#: one-character string. Arrows and the like are named: `up`, `down`, `left`,
#: `right`, `home`, `end`, `delete`, `page_up` and `page_down`; a lone Escape
#: is `escape`.
pub fn read_key(timeout_ms: int = 0, fd: int = 0) -> str? {
    if not __prim__.os_fd_poll(fd, timeout_ms) { return null }
    let first = __prim__.os_fd_read(fd, 1)
    if first.len() == 0 { return null }
    let lead = first[0]
    if lead == 27 {
        var tail = ""
        while tail.len() < 8 and __prim__.os_fd_poll(fd, 25) {
            let more = __prim__.os_fd_read(fd, 1)
            if more.len() == 0 { break }
            tail += chr(more[0])
            if more[0] >= 64 and more[0] <= 126 and tail != "[" and tail != "O" { break }
        }
        if tail == "" { return "escape" }
        return _KEYS.get(tail, "escape")
    }
    var data = first
    let wanted = _utf8_length(lead)
    while data.len() < wanted {
        let more = __prim__.os_fd_read(fd, 1)
        if more.len() == 0 { break }
        data = data + more
    }
    return data.decode()
}

#: A pseudo terminal. `slave` is the end a program sees as its terminal;
#: `master` is the end that plays the person at the keyboard.
pub class Pty {
    pub let master: int
    pub let slave: int
    var closed: bool

    pub fn init(self) {
        let pair = __prim__.os_openpty()
        self.master = pair[0]
        self.slave = pair[1]
        self.closed = false
    }

    #: Type `text` at the terminal.
    pub fn type_keys(self, text: str) -> void {
        let _written = __prim__.os_fd_write(self.master, text)
    }

    #: Whatever the program wrote to the terminal so far, without waiting.
    pub fn output(self) -> str {
        var data = bytes([])
        while __prim__.os_fd_poll(self.master, 0) {
            let more = __prim__.os_fd_read(self.master, 4096)
            if more.len() == 0 { break }
            data = data + more
        }
        return data.decode()
    }

    #: Close both ends.
    pub fn close(self) -> void {
        if self.closed { return }
        self.closed = true
        let _slave = __prim__.os_fd_close(self.slave)
        let _master = __prim__.os_fd_close(self.master)
    }
}
