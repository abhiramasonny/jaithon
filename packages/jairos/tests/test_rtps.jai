#: RTPS codecs: every submessage kind, parameter lists, locators and times round trip, and the
#: parser keeps the source, destination and timestamp context.
from jairos.rtps import Builder, ParamList, parse, params_at, payload_params, param_str, locator_bytes, locator_at
from jairos.rtps import duration_bytes, duration_at, entity_bytes, entity_at
from jairos.rtps import DATA, DATA_FRAG, HEARTBEAT, ACKNACK, GAP, NACK_FRAG, HEARTBEAT_FRAG
from jairos.rtps import SPDP_WRITER, SPDP_READER, SEDP_PUB_WRITER, ENTITY_UNKNOWN, PID_TOPIC_NAME, PID_USER_DATA, PID_KEY_HASH
from std.test import assert_eq, assert_true, assert_false

let PREFIX: bytes = bytes([1, 0xFA, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
let OTHER: bytes = bytes([1, 16, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9])

fn test_data_with_inline_qos_and_payload_round_trips() -> void {
    let b = Builder(PREFIX)
    b.info_dst(OTHER)
    b.info_ts(1_700_000_000_250_000_000)
    let q = ParamList()
    q.add(PID_KEY_HASH, bytes([7] * 16))
    let payload = bytes([0, 1, 0, 0, 5, 0, 0, 0, 104, 101, 108, 108, 111])
    b.data(ENTITY_UNKNOWN, 0x00001203, 1 << 33 | 5, payload, q.take())
    let m = parse(b.take())
    assert_true(m != null)
    assert_eq(m.prefix, PREFIX)
    assert_eq(m.vendor, 0x01FA)
    assert_eq(m.subs.len(), 1)
    let s = m.subs[0]
    assert_eq(s.kind, DATA)
    assert_eq(s.writer, 0x00001203)
    assert_eq(s.reader, ENTITY_UNKNOWN)
    assert_eq(s.sn, 1 << 33 | 5)
    assert_eq(s.dst, OTHER)
    assert_eq(s.src, PREFIX)
    assert_true((s.ts - 1_700_000_000_250_000_000).abs() < 2, f"timestamp {s.ts}")
    assert_eq(s.qos[PID_KEY_HASH][0], bytes([7] * 16))
    assert_eq(s.payload.slice(0, payload.len()), payload)
}

fn test_reliability_submessages_round_trip() -> void {
    let b = Builder(PREFIX)
    b.heartbeat(SPDP_READER, SPDP_WRITER, 3, 40, 7, true)
    b.acknack(SPDP_READER, SPDP_WRITER, 10, [10, 12, 300 - 50], 9)
    b.gap(SPDP_READER, SPDP_WRITER, 4, 8)
    let m = parse(b.take())
    assert_eq(m.subs.map(|s| s.kind), [HEARTBEAT, ACKNACK, GAP])
    let hb = m.subs[0]
    assert_eq([hb.first, hb.last, hb.count], [3, 40, 7])
    assert_true(hb.final())
    let an = m.subs[1]
    assert_eq(an.first, 10)
    assert_eq(an.members, [10, 12, 250])
    assert_eq(an.count, 9)
    assert_false(an.final())
    let gap = m.subs[2]
    assert_eq([gap.first, gap.last], [4, 8])
}

fn test_fragments_round_trip() -> void {
    let b = Builder(PREFIX)
    let chunk = bytes([9] * 1001)
    b.data_frag(0, 0x00000503, 12, 4, 1, 1001, 5000, chunk)
    b.nack_frag(0x00000504, 0x00000503, 12, [2, 5, 40], 3)
    b.heartbeat_frag(0x00000504, 0x00000503, 12, 5, 4)
    let m = parse(b.take())
    let f = m.subs[0]
    assert_eq(f.kind, DATA_FRAG)
    assert_eq([f.sn, f.frag_start, f.frags, f.frag_size, f.sample_size], [12, 4, 1, 1001, 5000])
    assert_eq(f.payload.slice(0, 1001), chunk)
    let nf = m.subs[1]
    assert_eq(nf.kind, NACK_FRAG)
    assert_eq(nf.sn, 12)
    assert_eq(nf.members, [2, 5, 40])
    assert_eq(nf.count, 3)
    let hf = m.subs[2]
    assert_eq(hf.kind, HEARTBEAT_FRAG)
    assert_eq([hf.sn, hf.last, hf.count], [12, 5, 4])
}

fn test_parameter_lists_locators_and_durations() -> void {
    let pl = ParamList()
    pl.add_str(PID_TOPIC_NAME, "rt/chatter")
    pl.add(PID_USER_DATA, bytes("typehash=RIHS01_ab;"))
    let p: dict[int, list[bytes]] = payload_params(pl.payload()) ?? {}
    assert_true(p.len() == 2)
    assert_eq(param_str(p[PID_TOPIC_NAME][0]), "rt/chatter")
    assert_eq(p[PID_USER_DATA][0].slice(0, 19), bytes("typehash=RIHS01_ab;"))
    assert_eq(locator_at(locator_bytes("127.0.0.1", 7412), 0), ("127.0.0.1", 7412))
    let six = locator_at(locator_bytes("fd7a:115c::2b2b:222c", 7400), 0)
    assert_eq(six, ("fd7a:115c:0:0:0:0:2b2b:222c", 7400))
    assert_eq(duration_at(duration_bytes(1_500_000_000), 0), 1_500_000_000)
    assert_eq(duration_at(duration_bytes(-1), 0), -1)
    assert_eq(entity_at(entity_bytes(SEDP_PUB_WRITER), 0), SEDP_PUB_WRITER)
}

fn test_garbage_and_big_endian_submessages_are_skipped() -> void {
    assert_eq(parse(bytes("not rtps at all")), null)
    let b = Builder(PREFIX)
    b.heartbeat(0, SPDP_WRITER, 1, 1, 1)
    var raw: list[int] = []
    for x in b.take() { raw.push(x) }
    raw[21] = raw[21] & 0xFE
    let m = parse(bytes(raw))
    assert_eq(m.subs.len(), 0)
    let cut = b.take().slice(0, 30)
    assert_eq(parse(cut).subs.len(), 0)
}
