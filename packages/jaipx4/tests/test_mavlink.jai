#: The MAVLink codec against pymavlink's frames (`harness/mavlink/vectors.py`): every frame parses with its checksum,
#: decodes to the right message, and re-encodes from the decoded fields to the same bytes.
from std.io import read_lines
from std.test import assert_eq, assert_true
import jaipx4.mavlink as mav

fn _hex(b: bytes) -> str {
    let digits = "0123456789abcdef"
    var out = ""
    for x in b.to_list() { out += digits[x >> 4] + digits[x & 15] }
    return out
}

fn _nibble(c: str) -> int { return "0123456789abcdef".find(c) }

fn _unhex(s: str) -> bytes {
    let out: list[int] = []
    var i = 0
    while i < s.len() {
        out.push(_nibble(s[i]) * 16 + _nibble(s[i + 1]))
        i += 2
    }
    return bytes(out)
}

fn _vectors() -> list[list[str]] {
    let out: list[list[str]] = []
    for line in read_lines("packages/jaipx4/tests/fixtures/mavlink_vectors.txt") {
        if line != "" { out.push(line.split(" ")) }
    }
    return out
}

fn test_pymavlink_frames_decode_and_reencode_byte_identical() -> void {
    var count = 0
    for v in _vectors() {
        let raw = _unhex(v[2])
        let msgs = mav.Parser().feed(raw)
        assert_eq(msgs.len(), 1, v[0])
        let m = msgs[0]
        assert_eq(m.name, v[0])
        assert_true(m.v2, v[0])
        let again = mav.frame(
            m.msgid,
            mav.pack(mav.SPECS[m.msgid], m.values),
            m.seq,
            m.sysid,
            m.compid
        )
        assert_eq(_hex(again), v[2], v[0])
        count += 1
    }
    assert_eq(count, 16)
}

fn test_char_fields_round_trip_as_strings() -> void {
    for v in _vectors() {
        if v[0] == "PARAM_VALUE" {
            let m = mav.Parser().feed(_unhex(v[2]))[0]
            assert_eq(m.get("param_id"), "MPC_XY_CRUISE")
            assert_eq(m.int_of("param_index"), 671)
        }
        if v[0] == "STATUSTEXT" {
            let m = mav.Parser().feed(_unhex(v[2]))[0]
            assert_eq(m.get("text"), "Executing Mission")
        }
    }
}

fn test_parser_resyncs_on_garbage_and_split_frames() -> void {
    let all = _vectors()
    var stream = bytes([1, 2, 0xFD, 9])
    for v in all { stream = stream.concat(_unhex(v[2])) }
    let p = mav.Parser()
    var got = 0
    var i = 0
    while i < stream.len() {
        let end = min(i + 7, stream.len())
        got += p.feed(stream.slice(i, end)).len()
        i = end
    }
    assert_eq(got, all.len())
    assert_true(p.dropped + p.bad_crc > 0)
}

fn test_corrupt_checksum_is_dropped() -> void {
    let raw = _unhex(_vectors()[0][2]).to_list()
    raw[raw.len() - 1] = raw[raw.len() - 1] ^ 0xFF
    let p = mav.Parser()
    assert_eq(p.feed(bytes(raw)).len(), 0)
    assert_eq(p.bad_crc, 1)
}

fn test_encode_by_name_truncates_trailing_zeros() -> void {
    let f = mav.encode("COMMAND_ACK", {"command": 400, "result": 0}, 3)
    assert_eq(f[1], 2)
    let back = mav.Parser().feed(f)[0]
    assert_eq(back.int_of("command"), 400)
    assert_eq(back.int_of("result"), 0)
}
