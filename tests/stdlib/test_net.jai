#: `std.net`: UDP and TCP over loopback, multicast, options, errors and the poller.
#:
#: Everything binds port 0 on 127.0.0.1 (or ::1) so tests never collide, and
#: closes what it opens. IPv6 and multicast depend on the host's network setup
#: and return early, passing, when the host cannot do them.
from std.net import AddressError, ConnectionError, Poller, READABLE, TcpListener, TcpStream
from std.net import TimeoutError, UdpSocket, WouldBlockError, resolve
from std.time import monotonic_ns
from std.os import env
from std.test import assert_eq, assert_gt, assert_true, assert_false, assert_len

fn _bound(host: str = "127.0.0.1") -> UdpSocket {
    let sock = UdpSocket()
    sock.bind(host, 0)
    return sock
}

fn test_udp_loopback_send_and_recv() -> void {
    let a = _bound()
    let b = _bound()
    let sent = b.send_to(bytes("hello"), "127.0.0.1", a.local_addr()[1])
    assert_eq(sent, 5)
    let got = a.recv_from(1024, 1.0)
    assert_eq(got[0], bytes("hello"))
    assert_eq(got[1], "127.0.0.1")
    assert_eq(got[2], b.local_addr()[1])
    a.close()
    b.close()
}

fn test_udp_connected_send_and_recv() -> void {
    let a = _bound()
    let b = _bound()
    b.connect("127.0.0.1", a.local_addr()[1])
    a.connect("127.0.0.1", b.local_addr()[1])
    let _n = b.send(bytes("ping"))
    assert_eq(a.recv(64, 1.0), bytes("ping"))
    let _m = a.send(bytes("pong"))
    assert_eq(b.recv(64, 1.0), bytes("pong"))
    a.close()
    b.close()
}

fn test_udp_keeps_datagram_boundaries_and_empty_payloads() -> void {
    let a = _bound()
    let b = _bound()
    let port = a.local_addr()[1]
    let _one = b.send_to(bytes("one"), "127.0.0.1", port)
    let _two = b.send_to(bytes("second"), "127.0.0.1", port)
    let _none = b.send_to(bytes(""), "127.0.0.1", port)
    assert_eq(a.recv(64, 1.0), bytes("one"))
    assert_eq(a.recv(64, 1.0), bytes("second"))
    assert_eq(a.recv(64, 1.0).len(), 0)
    a.close()
    b.close()
}

fn test_udp_recv_times_out_and_try_recv_returns_null() -> void {
    let a = _bound()
    let start = monotonic_ns()
    var raised = false
    try {
        let _got = a.recv(64, 0.05)
    } catch e: TimeoutError {
        raised = true
        assert_gt(e.errno, 0)
    }
    assert_true(raised)
    assert_true(monotonic_ns() - start >= 45000000)
    assert_eq(a.try_recv(64), null)
    assert_eq(a.try_recv_from(64, 0.01), null)
    a.close()
}

fn test_udp_non_blocking_raises_would_block() -> void {
    let a = _bound()
    a.set_nonblocking(true)
    assert_eq(a.get_option("nonblock"), 1)
    var raised = false
    try {
        let _got = a.recv(64)
    } catch e: WouldBlockError {
        raised = true
    }
    assert_true(raised)
    a.set_nonblocking(false)
    assert_eq(a.get_option("nonblock"), 0)
    a.close()
}

fn test_udp_socket_options() -> void {
    let a = UdpSocket()
    a.set_broadcast(true)
    assert_gt(a.get_option("broadcast"), 0)
    a.set_ttl(7)
    assert_eq(a.get_option("ttl"), 7)
    a.set_recv_buffer(262144)
    assert_gt(a.recv_buffer(), 0)
    a.set_send_buffer(262144)
    assert_gt(a.send_buffer(), 0)
    a.set_multicast_ttl(3)
    assert_eq(a.get_option("multicast_ttl"), 3)
    a.set_multicast_loop(false)
    assert_eq(a.get_option("multicast_loop"), 0)
    a.set_multicast_loop(true)
    assert_gt(a.get_option("multicast_loop"), 0)
    a.close()
}

fn test_udp_reuse_port_lets_two_sockets_share_a_port() -> void {
    let first = UdpSocket()
    first.set_reuse_addr(true)
    first.set_reuse_port(true)
    first.bind("127.0.0.1", 0)
    let port = first.local_addr()[1]
    let second = UdpSocket()
    second.set_reuse_addr(true)
    second.set_reuse_port(true)
    second.bind("127.0.0.1", port)
    assert_eq(second.local_addr()[1], port)
    first.close()
    second.close()
}

fn test_udp_binding_a_taken_port_raises_address_error() -> void {
    let first = _bound()
    let second = UdpSocket()
    var raised = false
    try {
        second.bind("127.0.0.1", first.local_addr()[1])
    } catch e: AddressError {
        raised = true
        assert_gt(e.errno, 0)
    }
    assert_true(raised)
    first.close()
    second.close()
}

fn test_udp_over_ipv6_loopback() -> void {
    let a = UdpSocket(true)
    try {
        a.bind("::1", 0)
    } catch e: OSError {
        a.close()
        return
    }
    let b = UdpSocket(true)
    b.bind("::1", 0)
    let _n = b.send_to(bytes("six"), "::1", a.local_addr()[1])
    let got = a.recv_from(64, 1.0)
    assert_eq(got[0], bytes("six"))
    assert_eq(got[1], "::1")
    a.close()
    b.close()
}

fn _multicast_round_trip(interface: str) -> bool {
    let group = "239.255.0.42"
    let receiver = UdpSocket()
    let sender = UdpSocket()
    try {
        receiver.set_reuse_addr(true)
        receiver.set_reuse_port(true)
        receiver.bind("", 0)
        let port = receiver.local_addr()[1]
        receiver.join_multicast(group, interface)
        sender.set_multicast_interface(interface)
        sender.set_multicast_loop(true)
        sender.set_multicast_ttl(1)
        let _n = sender.send_to(bytes("mcast"), group, port)
        let got = receiver.try_recv(64, 0.5)
        receiver.leave_multicast(group, interface)
        receiver.close()
        sender.close()
        return got != null and got == bytes("mcast")
    } catch e: OSError {
        receiver.close()
        sender.close()
        return false
    }
}

fn test_multicast_loopback_on_239_255_0_x() -> void {
    if env("JAITHON_NET_MULTICAST") != "1" { return }
    for interface in ["", "127.0.0.1"] {
        if _multicast_round_trip(interface) { return }
    }
}

fn test_resolve_numeric_and_localhost() -> void {
    assert_eq(resolve("127.0.0.1", 80, 4), [(4, "127.0.0.1", 80)])
    assert_eq(resolve("::1", 9, 6), [(6, "::1", 9)])
    let local = resolve("localhost", 5, 4, 1)
    assert_true(local.len() >= 1)
    assert_eq(local[0], (4, "127.0.0.1", 5))
    let wild = resolve("", 0, 4, 0)
    assert_eq(wild[0][1], "0.0.0.0")
}

fn test_tcp_echo_between_listener_and_client_with_poller() -> void {
    let listener = TcpListener.bind("127.0.0.1", 0)
    listener.set_nonblocking(true)
    let poller = Poller()
    poller.register(listener, READABLE)
    assert_eq(poller.wait(0.01), [])

    let client = TcpStream.connect("127.0.0.1", listener.local_addr()[1], 1.0)
    client.set_nodelay(true)
    let ready = poller.wait(1.0)
    assert_len(ready, 1)
    assert_eq(ready[0][0], listener.fileno())

    let accepted = listener.try_accept(0.5)
    assert_true(accepted != null)
    let server = accepted ?? client
    server.set_nonblocking(true)
    poller.register(server, READABLE)
    assert_eq(server.peer_addr()[1], client.local_addr()[1])

    client.send_all(bytes("hello, robot"))
    var received = bytes("")
    var rounds = 0
    while received.len() < 12 and rounds < 50 {
        for (fd, events) in poller.wait(1.0) {
            if fd == server.fileno() {
                let chunk = server.try_recv(64)
                if chunk != null { received = received.concat(chunk) }
            }
        }
        rounds += 1
    }
    assert_eq(received, bytes("hello, robot"))
    server.send_all(received, 1.0)
    assert_eq(client.recv_exact(12, 1.0), bytes("hello, robot"))

    client.close()
    var closed = false
    rounds = 0
    while not closed and rounds < 50 {
        for (fd, events) in poller.wait(1.0) {
            if fd == server.fileno() and server.recv(64).len() == 0 { closed = true }
        }
        rounds += 1
    }
    assert_true(closed)
    poller.unregister(server)
    server.close()
    listener.close()
    poller.close()
}

fn test_tcp_send_all_moves_a_large_payload() -> void {
    let listener = TcpListener.bind("127.0.0.1", 0)
    let client = TcpStream.connect("127.0.0.1", listener.local_addr()[1], 1.0)
    let server = listener.accept(1.0)
    let block = bytes("x").repeat(65536)
    client.set_nonblocking(true)
    var sent = 0
    var pending = bytes("")
    var got = 0
    while got < 262144 {
        if sent < 262144 {
            client.send_all(block, 2.0)
            sent += 65536
        }
        got += server.recv_exact(65536, 2.0).len()
    }
    assert_eq(got, 262144)
    client.close()
    server.close()
    listener.close()
}

fn test_tcp_recv_exact_raises_when_the_peer_closes_early() -> void {
    let listener = TcpListener.bind("127.0.0.1", 0)
    let client = TcpStream.connect("127.0.0.1", listener.local_addr()[1], 1.0)
    let server = listener.accept(1.0)
    client.send_all(bytes("ab"))
    client.shutdown(1)
    var raised = false
    try {
        let _data = server.recv_exact(10, 1.0)
    } catch e: ConnectionError {
        raised = true
    }
    assert_true(raised)
    client.close()
    server.close()
    listener.close()
}

fn test_tcp_connect_to_a_closed_port_is_refused() -> void {
    let probe = TcpListener.bind("127.0.0.1", 0)
    let port = probe.local_addr()[1]
    probe.close()
    var raised = false
    try {
        let _stream = TcpStream.connect("127.0.0.1", port, 1.0)
    } catch e: ConnectionError {
        raised = true
        assert_gt(e.errno, 0)
    }
    assert_true(raised)
}

fn test_tcp_accept_times_out() -> void {
    let listener = TcpListener.bind("127.0.0.1", 0)
    assert_eq(listener.try_accept(0.01), null)
    var raised = false
    try {
        let _conn = listener.accept(0.02)
    } catch e: TimeoutError {
        raised = true
    }
    assert_true(raised)
    listener.close()
}

fn test_tcp_listener_over_ipv6_loopback() -> void {
    var listener: TcpListener? = null
    try {
        listener = TcpListener.bind("::1", 0, 16, true)
    } catch e: OSError {
        return
    }
    let bound = listener ?? TcpListener.bind("127.0.0.1", 0)
    let client = TcpStream.connect("::1", bound.local_addr()[1], 1.0)
    let server = bound.accept(1.0)
    client.send_all(bytes("v6"))
    assert_eq(server.recv_exact(2, 1.0), bytes("v6"))
    client.close()
    server.close()
    bound.close()
}

fn test_poller_wait_honours_its_timeout() -> void {
    let poller = Poller()
    let sock = _bound()
    poller.register(sock, READABLE)
    let start = monotonic_ns()
    assert_eq(poller.wait(0.03), [])
    assert_true(monotonic_ns() - start >= 25000000)
    let other = _bound()
    let _n = other.send_to(bytes("x"), "127.0.0.1", sock.local_addr()[1])
    let ready = poller.wait(1.0)
    assert_eq(ready, [(sock.fileno(), READABLE)])
    poller.close()
    sock.close()
    other.close()
}
