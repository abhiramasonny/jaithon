#: The DDS participant: two of ours on loopback find each other through SPDP and learn each
#: other's endpoints through reliable SEDP, including ones announced after discovery.
from jairos.dds import DdsParticipant
from jairos.discovery import Endpoint, dds_type, RELIABLE, TRANSIENT_LOCAL
from jairos.testing import claim_test_domain
from std.time import monotonic_ns
from std.test import assert_eq, assert_true

let DOMAIN: int = claim_test_domain()

fn spin(a: DdsParticipant, b: DdsParticipant, ms: int, done: any) -> bool {
    let end = monotonic_ns() + ms * 1_000_000
    while not done() and monotonic_ns() < end {
        a.receive()
        b.receive()
        a.tick()
        b.tick()
        __prim__.sleep(0.002)
    }
    return done()
}

fn endpoint(p: DdsParticipant, key: int, topic: str, writer: bool) -> Endpoint {
    let e = Endpoint(p.prefix.concat(bytes([0, 0, key, if writer { 3 } else { 4 }])), writer)
    e.topic = topic
    e.type_name = dds_type("std_msgs/msg/String")
    e.reliability = RELIABLE
    e.durability = TRANSIENT_LOCAL
    e.depth = 5
    return e
}

fn test_two_participants_discover_each_other_and_their_endpoints() -> void {
    let a = DdsParticipant(DOMAIN)
    let b = DdsParticipant(DOMAIN)
    assert_true(a.index != b.index)
    a.announce(endpoint(a, 1, "rt/early", true))
    assert_true(
        spin(a, b, 5000, || a.participants.len() == 1 and b.participants.len() == 1),
        "SPDP"
    )
    assert_true(spin(a, b, 5000, || b.endpoints.len() == 1), f"early endpoint: {b.endpoints.len()}")
    b.announce(endpoint(b, 2, "rt/late", false))
    a.announce(endpoint(a, 3, "rt/later", true))
    assert_true(
        spin(a, b, 5000, || a.endpoints.len() == 1 and b.endpoints.len() == 2),
        f"late endpoints: {a.endpoints.len()} {b.endpoints.len()}"
    )
    var topics: list[str] = []
    for e in b.endpoints.values() { topics.push(e.topic) }
    assert_eq(sorted(topics, |x| x), ["rt/early", "rt/later"])
    let late = a.endpoints.values()[0]
    assert_eq(
        [late.topic, late.writer, late.reliability, late.durability, late.depth],
        ["rt/late", false, RELIABLE, TRANSIENT_LOCAL, 5]
    )
    a.close()
    b.close()
}
