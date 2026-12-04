#: Readiness polling over many sockets: kqueue on macOS, epoll on Linux.
from std.net.errors import check, fail, to_ns

#: The socket has data to read, or a connection to accept.
pub const READABLE = 1

#: The socket can take more data to write.
pub const WRITABLE = 2

#: The peer hung up. Also reported as `READABLE`; the read returns the rest.
pub const HUP = 4

#: The socket has a pending error; read `get_option("error")`.
pub const FAULT = 8

#: Watches many sockets at once and reports the ready ones.
#:
#: Level triggered: a socket stays in the result until it is drained.
#:
#: ```
#: let poller = Poller()
#: poller.register(listener, READABLE)
#: poller.wait(1.0)             # [(listener fd, READABLE)] once a client connects
#: ```
pub class Poller {
    var fd: int

    #: Create an empty poller.
    pub fn init(self) { self.fd = check(__prim__.net_poller_new(), "poller") }

    #: The poller's descriptor. Other threads may register on it while it waits.
    pub fn fileno(self) -> int { return self.fd }

    #: Watch `target` (a socket or a descriptor) for `events`; call again to change them.
    pub fn register(self, target: any, events: int = 1) -> void {
        let _done = check(__prim__.net_poller_set(self.fd, _descriptor(target), events), "register")
    }

    #: Stop watching `target`.
    pub fn unregister(self, target: any) -> void {
        let _done = check(__prim__.net_poller_set(self.fd, _descriptor(target), 0), "unregister")
    }

    #: Wait up to `timeout` seconds and return `(descriptor, events)` pairs.
    #:
    #: An empty list means the timeout expired or a signal interrupted the wait.
    pub fn wait(self, timeout: float? = null, max_events: int = 64) -> list[tuple[int, int]] {
        let raw = __prim__.net_poller_wait(self.fd, to_ns(timeout), max_events)
        if isinstance(raw, int) { fail(raw, "poller wait") }
        var ready: list[tuple[int, int]] = []
        var i = 0
        while i < raw.len() {
            ready.push((raw[i], raw[i + 1]))
            i += 2
        }
        return ready
    }

    #: Close the poller. Closing twice is harmless.
    pub fn close(self) -> void {
        if self.fd >= 0 {
            let _ignored = __prim__.net_close(self.fd)
            self.fd = -1
        }
    }
}

fn _descriptor(target: any) -> int {
    if isinstance(target, int) { return target }
    return target.fileno()
}
