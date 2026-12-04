#: gz-transport wire protocol: names, ZMTP framing, a PUB/SUB exchange over loopback TCP, and (with
#: JAITHON_NET_MULTICAST=1) discovery and pub/sub between two wires.
from std.net import TcpListener, TcpStream
from std.os import env as os_env
from std.test import assert_eq, assert_true
from jaizebo.gz.gzwire import ZmtpConn, GzWire, qualify, unqualify, zmtp_frame, zmtp_greeting
from jaizebo.gz.gzbus import GzBus, GzNode
from jaizebo.gz.gzmsgs import GzMsg

fn test_names() {
    assert_eq(qualify("part", "/a/b"), "@/part@/a/b")
    assert_eq(qualify("/part/", "/a"), "@/part@/a")
    assert_eq(unqualify("@/part@/a/b"), ("part", "/a/b"))
    assert_true(unqualify("/a") is null)
}

fn test_frames() {
    assert_eq(zmtp_frame(bytes("ab")).hex(), "00026162")
    assert_eq(zmtp_frame(bytes("ab"), more: true).hex(), "01026162")
    let long = zmtp_frame(bytes([7] * 300))
    assert_eq(long.slice(0, 9).hex(), "02000000000000012c")
    let g = zmtp_greeting()
    assert_eq(g.len(), 64)
    assert_eq(g[0], 255)
    assert_eq(g[9], 127)
    assert_eq(g[10], 3)
    assert_eq(g.slice(12, 16).decode(), "NULL")
}

fn test_pub_sub_over_loopback() {
    let l = TcpListener.bind("127.0.0.1", 0)
    let port = l.local_addr()[1]
    let sub = ZmtpConn(TcpStream.connect("127.0.0.1", port, 1.0), "SUB")
    let pubc = ZmtpConn(l.accept(1.0), "PUB")
    sub.subscribe(bytes("@/p@/topic"))
    var k = 0
    while k < 200 and pubc.subscriptions.len() == 0 {
        sub.pump()
        pubc.pump()
        k += 1
    }
    assert_eq(pubc.peer_type, "SUB")
    assert_eq(sub.peer_type, "PUB")
    assert_true(pubc.wants(bytes("@/p@/topic")))
    assert_true(not pubc.wants(bytes("@/p@/other")))
    let payload = bytes([1] * 1000)
    pubc.send([bytes("@/p@/topic"), bytes("tcp://x"), payload, bytes("gz.msgs.Bytes")])
    k = 0
    while k < 200 and sub.inbox.len() == 0 {
        pubc.pump()
        sub.pump()
        k += 1
    }
    assert_eq(sub.inbox.len(), 1)
    assert_eq(sub.inbox[0].len(), 4)
    assert_eq(sub.inbox[0][2], payload)
    sub.close()
    pubc.close()
    l.close()
}

fn test_discovery_between_two_wires() {
    if (os_env("JAITHON_NET_MULTICAST") ?? "") != "1" { return }
    let part = "jzwiretest" + str(__prim__.bytes_random(4).hex())
    let a = GzBus(part)
    let b = GzBus(part)
    let wa = GzWire(a, "127.0.0.1")
    let wb = GzWire(b, "127.0.0.1")
    let na = GzNode(a)
    let nb = GzNode(b)
    let p = na.advertise("/chatter", "gz.msgs.StringMsg") ?? (throw RuntimeError("advertise"))
    let got: list[str] = []
    let _s = nb.subscribe("/chatter", |m| got.push(m.get("data")))
    var k = 0
    while k < 400 and got.len() == 0 {
        wa.poll()
        wb.poll()
        let _o = p.publish(GzMsg("gz.msgs.StringMsg", {"data": "hi"}))
        let _w = __prim__.time_sleep_until_ns(__prim__.time_monotonic_ns() + 5000000)
        k += 1
    }
    assert_true(got.len() > 0)
    assert_eq(got[0], "hi")
    wa.close()
    wb.close()
}
