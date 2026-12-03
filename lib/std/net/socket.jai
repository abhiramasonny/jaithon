#: The socket base class shared by UDP and TCP, and address resolution.
from std.net.errors import check, fail, to_ns

#: Stream (TCP) sockets, as the `kind` of `resolve`.
pub const STREAM = 1

#: Datagram (UDP) sockets, as the `kind` of `resolve`.
pub const DATAGRAM = 0

#: A socket file descriptor with the options both protocols share.
#:
#: Timeouts are seconds as a `float`: `null` waits forever, `0.0` polls.
#: A socket is not closed when collected; call `close`.
pub class Socket {
    #: The file descriptor, -1 once closed.
    pub var fd: int

    #: 4 for IPv4 or 6 for IPv6.
    pub let family: int

    #: Adopt the open descriptor `fd` of address family `family`.
    fn init(self, fd: int, family: int) {
        self.fd = fd
        self.family = family
    }

    #: The file descriptor, for `Poller`.
    pub fn fileno(self) -> int { return self.fd }

    #: Whether `close` has not been called.
    pub fn is_open(self) -> bool { return self.fd >= 0 }

    #: Close the socket. Closing twice is harmless.
    pub fn close(self) -> void {
        if self.fd >= 0 {
            let _ignored = __prim__.net_close(self.fd)
            self.fd = -1
        }
    }

    #: The `(host, port)` this socket is bound to.
    pub fn local_addr(self) -> tuple[str, int] {
        let found = __prim__.net_sockname(self.fd)
        if isinstance(found, int) { fail(found, "local_addr") }
        return found
    }

    #: Set a socket option by name; see `get_option` for the names.
    pub fn set_option(self, name: str, value: int) -> void {
        let _done = check(__prim__.net_setopt(self.fd, name, value), f"set_option({name})")
    }

    #: Read a socket option by name.
    #:
    #: Names: `reuseaddr`, `reuseport`, `broadcast`, `keepalive`, `rcvbuf`,
    #: `sndbuf`, `nodelay`, `ttl`, `multicast_ttl`, `multicast_loop`,
    #: `v6only`, `nonblock`, `error`.
    pub fn get_option(self, name: str) -> int {
        return check(__prim__.net_getopt(self.fd, name), f"get_option({name})")
    }

    #: Switch non-blocking mode. Reads and writes then raise `WouldBlockError`.
    pub fn set_nonblocking(self, on: bool = true) -> void {
        self.set_option("nonblock", if on { 1 } else { 0 })
    }

    #: Allow binding an address that is in `TIME_WAIT` or shared.
    pub fn set_reuse_addr(self, on: bool = true) -> void {
        self.set_option("reuseaddr", if on { 1 } else { 0 })
    }

    #: Allow several sockets to bind the same port.
    pub fn set_reuse_port(self, on: bool = true) -> void {
        self.set_option("reuseport", if on { 1 } else { 0 })
    }

    #: Ask for a receive buffer of `size` bytes; the OS may round it.
    pub fn set_recv_buffer(self, size: int) -> void { self.set_option("rcvbuf", size) }

    #: The receive buffer size the OS actually granted.
    pub fn recv_buffer(self) -> int { return self.get_option("rcvbuf") }

    #: Ask for a send buffer of `size` bytes; the OS may round it.
    pub fn set_send_buffer(self, size: int) -> void { self.set_option("sndbuf", size) }

    #: The send buffer size the OS actually granted.
    pub fn send_buffer(self) -> int { return self.get_option("sndbuf") }

    #: Set the IP time to live (hop limit) of outgoing packets.
    pub fn set_ttl(self, hops: int) -> void { self.set_option("ttl", hops) }

    #: Wait until the socket is readable. False when `timeout` expires first.
    pub fn wait_readable(self, timeout: float? = null) -> bool {
        return self._wait(1, timeout) != 0
    }

    #: Wait until the socket is writable. False when `timeout` expires first.
    pub fn wait_writable(self, timeout: float? = null) -> bool {
        return self._wait(2, timeout) != 0
    }

    fn _wait(self, events: int, timeout: float?) -> int {
        return check(__prim__.net_wait(self.fd, events, to_ns(timeout)), "wait")
    }
}

#: Resolve `host` to `(family, address, port)` tuples with `getaddrinfo`.
#:
#: `family` is 0 for any, 4 or 6; `kind` is `STREAM`, `DATAGRAM` or -1 for
#: either. An empty `host` gives the wildcard addresses. Raises `AddressError`
#: when the name does not resolve.
#:
#: ```
#: resolve("127.0.0.1", 80, 4)       # [(4, "127.0.0.1", 80)]
#: ```
pub fn resolve(
    host: str,
    port: int = 0,
    family: int = 0,
    kind: int = -1
) -> list[tuple[int, str, int]] {
    let found = __prim__.net_resolve(host, port, family, kind)
    if isinstance(found, int) { fail(found, f"resolve({host})") }
    return found
}
