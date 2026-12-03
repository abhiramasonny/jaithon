#: TCP streams and listeners.
from std.net.errors import check, fail, is_retry, to_ns
from std.net.socket import STREAM, Socket, resolve

#: A connected TCP socket.
#:
#: ```
#: let listener = TcpListener.bind("127.0.0.1", 0)
#: let client = TcpStream.connect("127.0.0.1", listener.local_addr()[1])
#: let server = listener.accept(1.0)
#: client.send_all(bytes("ping"))
#: server.recv_exact(4, 1.0)         # the bytes of "ping"
#: ```
pub class TcpStream extends Socket {
    #: Adopt the connected descriptor `fd`; use `connect` or `TcpListener.accept`.
    fn init(self, fd: int, family: int) { super(fd, family) }

    #: Connect to `host`:`port`, trying each resolved address in turn.
    #:
    #: `timeout` seconds applies to each attempt. Raises the last error when
    #: every address fails.
    pub static fn connect(host: str, port: int, timeout: float? = null) -> TcpStream {
        let candidates = resolve(host, port, 0, STREAM)
        var last = -1
        for (family, address, _port) in candidates {
            let fd = __prim__.net_socket(family, 1)
            if fd < 0 {
                last = fd
                continue
            }
            let done = __prim__.net_connect(fd, address, port, to_ns(timeout))
            if done >= 0 { return TcpStream(fd, family) }
            let _closed = __prim__.net_close(fd)
            last = done
        }
        fail(last, f"connect({host}:{port})")
        return TcpStream(-1, 4)
    }

    #: Send some of `data` and return how many bytes were taken.
    pub fn send(self, data: bytes) -> int { return check(__prim__.net_send(self.fd, data), "send") }

    #: Send all of `data`, waiting for buffer space for at most `timeout` seconds.
    pub fn send_all(self, data: bytes, timeout: float? = null) -> void {
        let _done = check(__prim__.net_send_all(self.fd, data, to_ns(timeout)), "send_all")
    }

    #: Receive up to `size` bytes. An empty result means the peer closed.
    pub fn recv(self, size: int = 65536, timeout: float? = null) -> bytes {
        let got = __prim__.net_recv(self.fd, size, to_ns(timeout))
        if isinstance(got, int) { fail(got, "recv") }
        return got
    }

    #: Like `recv`, but return `null` instead of raising when nothing arrives.
    pub fn try_recv(self, size: int = 65536, timeout: float = 0.0) -> bytes? {
        let got = __prim__.net_recv(self.fd, size, to_ns(timeout))
        if isinstance(got, int) {
            if is_retry(got) { return null }
            fail(got, "recv")
        }
        return got
    }

    #: Receive exactly `size` bytes within `timeout` seconds in total.
    #:
    #: Raises `ConnectionError` if the peer closes first.
    pub fn recv_exact(self, size: int, timeout: float? = null) -> bytes {
        let got = __prim__.net_recv_exact(self.fd, size, to_ns(timeout))
        if isinstance(got, int) { fail(got, "recv_exact") }
        return got
    }

    #: Shut down reading (`how` 0), writing (1) or both (2).
    pub fn shutdown(self, how: int = 2) -> void {
        let _done = check(__prim__.net_shutdown(self.fd, how), "shutdown")
    }

    #: Turn off Nagle's algorithm so small writes go out immediately.
    pub fn set_nodelay(self, on: bool = true) -> void {
        self.set_option("nodelay", if on { 1 } else { 0 })
    }

    #: The `(host, port)` of the other end.
    pub fn peer_addr(self) -> tuple[str, int] {
        let found = __prim__.net_peername(self.fd)
        if isinstance(found, int) { fail(found, "peer_addr") }
        return found
    }
}

#: A listening TCP socket.
pub class TcpListener extends Socket {
    #: Adopt the open descriptor `fd`; use `bind`.
    fn init(self, fd: int, family: int) { super(fd, family) }

    #: Listen on `host`:`port` (port 0 picks one) with `SO_REUSEADDR` set.
    pub static fn bind(
        host: str = "",
        port: int = 0,
        backlog: int = 128,
        ipv6: bool = false
    ) -> TcpListener {
        let family = if ipv6 { 6 } else { 4 }
        let fd = check(__prim__.net_socket(family, 1), "tcp socket")
        let listener = TcpListener(fd, family)
        listener.set_reuse_addr(true)
        let bound = __prim__.net_bind(fd, host, port)
        if bound < 0 {
            listener.close()
            fail(bound, f"bind({host}:{port})")
        }
        let listening = __prim__.net_listen(fd, backlog)
        if listening < 0 {
            listener.close()
            fail(listening, "listen")
        }
        return listener
    }

    #: Accept one connection, waiting at most `timeout` seconds.
    pub fn accept(self, timeout: float? = null) -> TcpStream {
        let fd = __prim__.net_accept(self.fd, to_ns(timeout))
        if fd < 0 { fail(fd, "accept") }
        return TcpStream(fd, self.family)
    }

    #: Like `accept`, but return `null` instead of raising when nobody is waiting.
    pub fn try_accept(self, timeout: float = 0.0) -> TcpStream? {
        let fd = __prim__.net_accept(self.fd, to_ns(timeout))
        if fd < 0 {
            if is_retry(fd) { return null }
            fail(fd, "accept")
        }
        return TcpStream(fd, self.family)
    }
}
