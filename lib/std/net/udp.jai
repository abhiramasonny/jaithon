#: UDP sockets: bind, connect, send, receive, broadcast and multicast.
from std.net.errors import check, fail, is_retry, to_ns
from std.net.socket import Socket

fn _family(ipv6: bool) -> int {
    if ipv6 { return 6 }
    return 4
}

fn _open(ipv6: bool) -> int { return check(__prim__.net_socket(_family(ipv6), 0), "udp socket") }

#: A UDP socket over IPv4 or IPv6.
#:
#: ```
#: let a = UdpSocket()
#: a.bind("127.0.0.1", 0)
#: let b = UdpSocket()
#: b.send_to(bytes("hi"), "127.0.0.1", a.local_addr()[1])
#: a.recv_from(1024, 1.0)[0]        # the bytes of "hi"
#: ```
pub class UdpSocket extends Socket {
    #: Open a datagram socket, IPv6 when `ipv6` is true.
    fn init(self, ipv6: bool = false) {
        super(_open(ipv6), _family(ipv6))
    }

    #: Bind to `host` and `port`. An empty host is the wildcard; port 0 picks one.
    pub fn bind(self, host: str = "", port: int = 0) -> void {
        let _done = check(__prim__.net_bind(self.fd, host, port), f"bind({host}:{port})")
    }

    #: Fix the default peer so `send` and `recv` only talk to it.
    pub fn connect(self, host: str, port: int) -> void {
        let _done = check(__prim__.net_connect(self.fd, host, port, -1), f"connect({host}:{port})")
    }

    #: Send one datagram to the connected peer and return the bytes sent.
    pub fn send(self, data: bytes) -> int { return check(__prim__.net_send(self.fd, data), "send") }

    #: Send one datagram to `host`:`port` and return the bytes sent.
    pub fn send_to(self, data: bytes, host: str, port: int) -> int {
        return check(__prim__.net_send_to(self.fd, data, host, port), "send_to")
    }

    #: Receive one datagram of at most `size` bytes.
    #:
    #: Raises `TimeoutError` when `timeout` seconds pass first, and
    #: `WouldBlockError` on a non-blocking socket with nothing queued.
    pub fn recv(self, size: int = 65535, timeout: float? = null) -> bytes {
        let got = __prim__.net_recv(self.fd, size, to_ns(timeout))
        if isinstance(got, int) { fail(got, "recv") }
        return got
    }

    #: Receive one datagram and return `(data, host, port)` of its sender.
    pub fn recv_from(self, size: int = 65535, timeout: float? = null) -> tuple[bytes, str, int] {
        let got = __prim__.net_recv_from(self.fd, size, to_ns(timeout))
        if isinstance(got, int) { fail(got, "recv_from") }
        return got
    }

    #: Like `recv`, but return `null` instead of raising when nothing arrives.
    pub fn try_recv(self, size: int = 65535, timeout: float = 0.0) -> bytes? {
        let got = __prim__.net_recv(self.fd, size, to_ns(timeout))
        if isinstance(got, int) {
            if is_retry(got) { return null }
            fail(got, "recv")
        }
        return got
    }

    #: Like `recv_from`, but return `null` instead of raising when nothing arrives.
    pub fn try_recv_from(self, size: int = 65535, timeout: float = 0.0) -> tuple[bytes, str, int]? {
        let got = __prim__.net_recv_from(self.fd, size, to_ns(timeout))
        if isinstance(got, int) {
            if is_retry(got) { return null }
            fail(got, "recv_from")
        }
        return got
    }

    #: Allow sending to broadcast addresses.
    pub fn set_broadcast(self, on: bool = true) -> void {
        self.set_option("broadcast", if on { 1 } else { 0 })
    }

    #: Join multicast `group` on `interface`: an IPv4 address or interface
    #: name, or for IPv6 a name or index. Empty picks the default.
    pub fn join_multicast(self, group: str, interface: str = "") -> void {
        let _done = check(
            __prim__.net_multicast(self.fd, 1, group, interface),
            f"join_multicast({group})"
        )
    }

    #: Leave multicast `group` on `interface`.
    pub fn leave_multicast(self, group: str, interface: str = "") -> void {
        let _done = check(
            __prim__.net_multicast(self.fd, 0, group, interface),
            f"leave_multicast({group})"
        )
    }

    #: Choose the interface outgoing multicast datagrams leave through.
    pub fn set_multicast_interface(self, interface: str) -> void {
        let _done = check(__prim__.net_multicast_if(self.fd, interface), "set_multicast_interface")
    }

    #: Set how many router hops outgoing multicast datagrams may cross.
    pub fn set_multicast_ttl(self, hops: int) -> void { self.set_option("multicast_ttl", hops) }

    #: Choose whether this host's own multicast datagrams loop back to it.
    pub fn set_multicast_loop(self, on: bool = true) -> void {
        self.set_option("multicast_loop", if on { 1 } else { 0 })
    }
}
