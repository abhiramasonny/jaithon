#: DDS discovery data: real SPDP announcements captured from ROS 2 Jazzy (rmw_cyclonedds_cpp and
#: rmw_fastrtps_cpp talkers, domain 77, LOCALHOST) parse, and our own participant and endpoint data
#: round trip; ROS names and types map to DDS ones and back.
from jairos.rtps import parse, DATA, VENDOR_CYCLONE, VENDOR_FASTDDS, SPDP_WRITER
from jairos.discovery import Participant, Endpoint, parse_participant, parse_endpoint, meta_unicast_port, user_unicast_port, spdp_multicast_port
from jairos.discovery import dds_topic, ros_topic, dds_type, ros_type, RELIABLE, BEST_EFFORT, TRANSIENT_LOCAL, KEEP_LAST
from std.test import assert_eq, assert_true

let CYCLONE_SPDP: str = "".join(
    [
        "52545053020101100110486704af9366ffa0bb68090108004e56126be6cc7615150590010000100000000000000100c2",
        "0000000001000000000300002c0010000a000000656e636c6176653d2f3b000059008000030000000e0000005f5f5072",
        "6f636573734e616d650000000700000074616c6b65720000060000005f5f506964000000060000003234383132000000",
        "0b0000005f5f486f73746e616d6500002a000000776972656c6573732d31302d3134382d3130362d3233302e7075626c",
        "69632e7574657861732e6564750000000000000015000400020100001600040001100000020008000a00000000000000",
        "500010000110486704af9366ffa0bb68000001c1580004003ffc00000f0004004d000000310018000100000029680000",
        "0000000000000000000000000a946ae63200180001000000286800000000000000000000000000000a946ae607805800",
        "000000002c0000000000000000000000000000003f000000776972656c6573732d31302d3134382d3130362d3233302e",
        "7075626c69632e7574657861732e6564752f302e31302e352f44617277696e2f44617277696e00001980040000001000",
        "01000000",
    ]
)

let FASTDDS_SPDP: str = "".join(
    [
        "525450530202010f010f5b8f816478e000000000090108005356126bc59448021505500200001000000100c7000100c2",
        "000000000100000000030000150004000202000016000400010f000050001000010f5b8f816478e000000000000001c1",
        "07800400010000003200180001000000286800000000000000000000000000000a946ae6320018000100000028680000",
        "000000000000000000000000647ee54a320018000100000028680000000000000000000000000000c0a88b0332001800",
        "0100000028680000000000000000000000000000c0a8d700310018001000000029680000555b8f000000000000000000",
        "000000003100180001000000296800000000000000000000000000000a946ae631001800010000002968000000000000",
        "0000000000000000647ee54a310018000100000029680000000000000000000000000000c0a88b030200080014000000",
        "00000000580004003f0c000062000800020000002f0000002c0010000b000000656e636c6176653d2f3b00005900f000",
        "04000000110000005041525449434950414e545f54595045000000000700000053494d504c4500001b00000066617374",
        "6464732e706879736963616c5f646174612e686f737400003e000000776972656c6573732d31302d3134382d3130362d",
        "3233302e7075626c69632e7574657861732e6564753a343533313030343036303535343033353230300000001b000000",
        "666173746464732e706879736963616c5f646174612e7573657200000e0000006162686972616d61736f6e6e79000000",
        "1e000000666173746464732e706879736963616c5f646174612e70726f63657373000000060000003235373239000000",
        "010000008001380001000000246800000000000000000000000000007f0000015356126b360a49020100000000000000",
        "b0020000000000000000000000000000",
    ]
)

fn spdp_of(hex: str) -> Participant {
    let m = parse(__prim__.bytes_from_hex(hex))
    assert_true(m != null)
    for s in m.subs {
        if s.kind == DATA and s.writer == SPDP_WRITER {
            let p = parse_participant(s.payload)
            if p != null { return p }
        }
    }
    throw RuntimeError("no SPDP data in the capture")
}

fn test_cyclone_dds_participant_announcement() -> void {
    let p = spdp_of(CYCLONE_SPDP)
    assert_eq(p.vendor, VENDOR_CYCLONE)
    assert_eq(p.domain, 77)
    assert_eq(p.meta.map(|l| l[1]), [meta_unicast_port(77, 2)])
    assert_eq(p.user.map(|l| l[1]), [user_unicast_port(77, 2)])
    assert_eq(p.user_data, "enclave=/;")
    assert_eq(p.lease_ns, 10_000_000_000)
    assert_true(p.endpoints & 0x0C3F == 0x0C3F, f"builtin endpoints {p.endpoints}")
}

fn test_fast_dds_participant_announcement() -> void {
    let p = spdp_of(FASTDDS_SPDP)
    assert_eq(p.vendor, VENDOR_FASTDDS)
    assert_true(p.meta.len() >= 1 and p.meta.all(|l| l[1] == meta_unicast_port(77, 2)), f"{p.meta}")
    assert_eq(p.user_data, "enclave=/;")
    assert_eq(p.lease_ns, 20_000_000_000)
}

fn test_our_participant_and_endpoints_round_trip() -> void {
    let prefix = bytes([1, 0xFA, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    let me = Participant(prefix)
    me.domain = 77
    me.meta = [("127.0.0.1", meta_unicast_port(77, 0))]
    me.user = [("127.0.0.1", user_unicast_port(77, 0))]
    me.endpoints = 0x0C3F
    me.user_data = "enclave=/;"
    let back = parse_participant(me.payload())
    assert_eq(back.prefix, prefix)
    assert_eq(back.domain, 77)
    assert_eq(back.meta, me.meta)
    assert_eq(back.user, me.user)
    assert_eq(back.user_data, "enclave=/;")
    let w = Endpoint(prefix.concat(bytes([0, 0, 0x12, 0x03])), true)
    w.topic = "rt/chatter"
    w.type_name = "std_msgs::msg::dds_::String_"
    w.reliability = RELIABLE
    w.durability = TRANSIENT_LOCAL
    w.history = KEEP_LAST
    w.depth = 7
    w.type_hash = "RIHS01_df668c740482bbd48fb39d76a70dfd4bd59db1288021743503259e948f6b1a18"
    let e = parse_endpoint(w.payload(), true)
    assert_eq([e.topic, e.type_name, e.type_hash], [w.topic, w.type_name, w.type_hash])
    assert_eq(
        [e.reliability, e.durability, e.history, e.depth],
        [RELIABLE, TRANSIENT_LOCAL, KEEP_LAST, 7]
    )
    assert_eq(e.guid, w.guid)
    assert_eq(e.deadline_ns, -1)
}

fn test_ros_names_map_to_dds_and_back() -> void {
    assert_eq(dds_topic("/chatter"), "rt/chatter")
    assert_eq(ros_topic("rt/ns/chatter"), "/ns/chatter")
    assert_eq(ros_topic("rq/add_two_intsRequest"), null)
    assert_eq(dds_type("std_msgs/msg/String"), "std_msgs::msg::dds_::String_")
    assert_eq(
        ros_type("example_interfaces::srv::dds_::AddTwoInts_Request_"),
        "example_interfaces/srv/AddTwoInts_Request"
    )
    assert_eq(spdp_multicast_port(0), 7400)
    assert_eq(meta_unicast_port(0, 0), 7410)
    assert_eq(user_unicast_port(0, 1), 7413)
}
