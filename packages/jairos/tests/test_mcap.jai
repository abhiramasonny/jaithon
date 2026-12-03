#: The MCAP container: round trips under every compression, ordering, filtering, the summary-less and unchunked
#: layouts, CRCs, and recovery of files that were cut off or never closed.
from std.io import Path, read_bytes, write_bytes
from std.os import temp_dir
from std.test import assert_eq, assert_true, assert_throws
from jairos.bag.codec import available, compress, decompress, crc32, CodecError
from jairos.bag.mcap_writer import McapWriter
from jairos.bag.mcap_reader import McapReader, reindex
from jairos.bag.mcap import McapError

fn _path(name: str) -> str {
    let dir = Path(temp_dir()).join("jairos-test-mcap")
    dir.mkdir(parents: true, exist_ok: true)
    let file = dir.join(name)
    if file.exists() { file.remove() }
    return file.to_str()
}

fn _payload(i: int) -> bytes { return bytes(f"payload-{i}-" + "x".repeat(i % 7 * 11)) }

fn _write(
    path: str,
    count: int,
    compression: str = "",
    chunk_size: int = 300,
    summary: bool = true,
    chunked: bool = true,
    message_index: bool = true
) -> void {
    let w = McapWriter(
        path,
        chunk_size: chunk_size,
        compression: compression,
        summary: summary,
        chunked: chunked,
        message_index: message_index
    )
    let s = w.add_schema("std_msgs/msg/String", "ros2msg", bytes("string data\n"))
    let a = w.add_channel("/a", s, "cdr", {"offered_qos_profiles": "[]"})
    let b = w.add_channel("/b", 0)
    for i in 0..count { w.write(if i % 3 == 0 { b } else { a }, 1000 + i * 10, -1, _payload(i), i) }
    w.close()
}

fn _check_all(r: McapReader, count: int) -> void {
    var n = 0
    for m in r.messages() {
        assert_eq(m.log_time, 1000 + n * 10)
        assert_eq(m.publish_time, m.log_time)
        assert_eq(m.sequence, n)
        assert_eq(m.data, _payload(n))
        assert_eq(r.channels[m.channel_id].topic, if n % 3 == 0 { "/b" } else { "/a" })
        n += 1
    }
    assert_eq(n, count)
}

fn test_every_compression_round_trips() -> void {
    for name in available() {
        let path = _path(f"c-{name}.mcap")
        _write(path, 120, name)
        let r = McapReader(path, verify_crc: true)
        assert_true(r.indexed and r.complete, name)
        assert_eq(r.statistics.message_count, 120)
        assert_true(r.chunk_indexes.len() > 5, name)
        assert_eq(r.chunk_indexes[0].compression, name)
        assert_eq(r.profile, "ros2")
        assert_eq(r.schemas[1].name, "std_msgs/msg/String")
        assert_eq(r.channels[1].metadata["offered_qos_profiles"], "[]")
        _check_all(r, 120)
        r.close()
    }
    assert_true(available().contains("zstd") and available().contains("lz4"))
}

fn test_unknown_compression_is_rejected() -> void {
    assert_throws(CodecError, || McapWriter(_path("bad.mcap"), compression: "gzip"))
    assert_eq(compress("", bytes("abc")), bytes("abc"))
    let big = bytes("0123456789".repeat(1000))
    for name in ["zstd", "lz4"] {
        let packed = compress(name, big)
        assert_true(packed.len() < big.len() // 5, name)
        assert_eq(decompress(name, packed, big.len()), big)
        assert_eq(decompress(name, packed), big)
        assert_throws(ValueError, || decompress(name, packed.slice(0, packed.len() // 2)))
    }
}

fn test_crc_chains_over_pieces() -> void {
    let whole = bytes("hello world")
    assert_eq(crc32(whole), 222957957)
    assert_eq(crc32(bytes(" world"), crc32(bytes("hello"))), crc32(whole))
    assert_eq(__prim__.bytes_join([bytes("ab"), bytes(""), bytes("c")]), bytes("abc"))
}

fn test_messages_come_back_in_log_time_order() -> void {
    let path = _path("order.mcap")
    let w = McapWriter(path, chunk_size: 100)
    let c = w.add_channel("/t", 0)
    let times = [50, 10, 30, 20, 40, 5, 60, 15, 25, 35, 45, 55]
    for t in times { w.write(c, t, t, bytes(f"m{t}")) }
    w.close()
    let r = McapReader(path)
    var seen: list[int] = []
    for m in r.messages() { seen.push(m.log_time) }
    assert_eq(seen, sorted(times))
    assert_eq(r.time_range(), (5, 60))
    r.close()
}

fn test_topic_and_time_filters() -> void {
    let path = _path("filter.mcap")
    _write(path, 90, "zstd")
    let r = McapReader(path)
    var got: list[int] = []
    for m in r.messages(topics: ["/b"], start: 1100, end: 1500) { got.push(m.log_time) }
    var expected: list[int] = []
    for i in 0..90 {
        let t = 1000 + i * 10
        if i % 3 == 0 and t >= 1100 and t < 1500 { expected.push(t) }
    }
    assert_eq(got, expected)
    assert_eq(r.messages(topics: ["/nowhere"]).next(), null)
    assert_eq(r.messages(start: 5000).next(), null)
    assert_eq(r.channels_for("/a").len(), 1)
    r.close()
}

fn test_metadata_and_attachments() -> void {
    let path = _path("extras.mcap")
    let w = McapWriter(path)
    let c = w.add_channel("/t", 0)
    w.add_metadata("robot", {"name": "rover", "serial": "7"})
    w.write(c, 1, 1, bytes("x"))
    w.add_attachment("calib.yaml", "text/yaml", bytes("fx: 1.0"), 5, 6)
    w.add_attachment("blob", "application/octet-stream", bytes("0123456789"))
    w.close()
    let r = McapReader(path, verify_crc: true)
    assert_eq(r.metadata_records("robot")[0].metadata["serial"], "7")
    assert_eq(r.metadata_records().len(), 1)
    let calib = r.attachments("calib.yaml")[0]
    assert_eq(calib.data, bytes("fx: 1.0"))
    assert_eq(calib.media_type, "text/yaml")
    assert_eq(calib.log_time, 5)
    assert_eq(calib.create_time, 6)
    assert_eq(r.attachments().len(), 2)
    assert_eq(r.statistics.attachment_count, 2)
    assert_eq(r.statistics.metadata_count, 1)
    r.close()
    let scanned = McapReader(path, use_summary: false)
    assert_eq(scanned.attachments().len(), 2)
    assert_eq(scanned.metadata_records().len(), 1)
    scanned.close()
}

fn test_layout_variants() -> void {
    let bare = _path("nosummary.mcap")
    _write(bare, 60, "lz4", summary: false)
    let r1 = McapReader(bare)
    assert_true(not r1.indexed and r1.complete)
    _check_all(r1, 60)
    r1.close()
    let loose = _path("unchunked.mcap")
    _write(loose, 60, chunked: false)
    let r2 = McapReader(loose)
    assert_true(not r2.indexed)
    assert_eq(r2.statistics.message_count, 60)
    _check_all(r2, 60)
    r2.close()
    let unindexed = _path("noindex.mcap")
    _write(unindexed, 60, "zstd", message_index: false)
    let r3 = McapReader(unindexed)
    assert_eq(r3.chunk_indexes[0].message_index_offsets.len(), 0)
    var n = 0
    for m in r3.messages(topics: ["/a"]) { n += 1 }
    assert_eq(n, 40)
    r3.close()
}

fn test_a_corrupt_chunk_fails_its_crc() -> void {
    let path = _path("corrupt.mcap")
    _write(path, 30, "")
    let data = read_bytes(path)
    let r = McapReader(path)
    let at = r.chunk_indexes[1].chunk_start_offset + 80
    r.close()
    var parts: list[bytes] = [
        data.slice(0, at),
        __prim__.bytes_new([data[at] ^ 255]),
        data.slice(at + 1),
    ]
    write_bytes(path, __prim__.bytes_join(parts))
    let checked = McapReader(path, verify_crc: true)
    assert_throws(McapError, || checked.messages().collect())
    checked.close()
}

fn test_not_an_mcap_file() -> void {
    let path = _path("junk.mcap")
    write_bytes(path, bytes("this is not mcap at all"))
    assert_throws(McapError, || McapReader(path))
}

fn test_unclosed_writer_leaves_every_flushed_chunk() -> void {
    let path = _path("unclosed.mcap")
    let w = McapWriter(path, chunk_size: 200)
    let s = w.add_schema("std_msgs/msg/String", "ros2msg", bytes("string data\n"))
    let c = w.add_channel("/t", s)
    for i in 0..40 { w.write(c, 100 + i, 100 + i, _payload(i), i) }
    w.flush()
    let r = McapReader(path)
    assert_true(not r.indexed and not r.complete)
    assert_eq(r.statistics.message_count, 40)
    var n = 0
    for m in r.messages() {
        assert_eq(m.data, _payload(n))
        n += 1
    }
    assert_eq(n, 40)
    r.close()
    w.close()
}

fn test_truncation_recovers_complete_chunks() -> void {
    let path = _path("whole.mcap")
    _write(path, 100, "zstd", chunk_size: 400)
    let whole = read_bytes(path)
    let full = McapReader(path)
    let chunk_ends: list[int] = full.chunk_indexes.map(|c| c.chunk_start_offset + c.chunk_length)
    let counts: list[int] = []
    var running = 0
    for c in full.chunk_indexes {
        var in_chunk = 0
        for m in full.messages(start: c.message_start_time, end: c.message_end_time + 1) {
            in_chunk += 1
        }
        running += in_chunk
        counts.push(running)
    }
    full.close()
    for k in [1, 2, 4, full.chunk_indexes.len() - 1] {
        let cut = chunk_ends[k - 1]
        for extra in [0, 5, 30] {
            let broken = _path(f"cut-{k}-{extra}.mcap")
            write_bytes(broken, whole.slice(0, cut + extra))
            let r = McapReader(broken)
            assert_true(not r.indexed and not r.complete)
            assert_eq(r.statistics.message_count, counts[k - 1], f"{k}+{extra}")
            var n = 0
            for m in r.messages() {
                assert_eq(m.data, _payload(n))
                n += 1
            }
            assert_eq(n, counts[k - 1])
            r.close()
        }
    }
}

fn test_truncation_inside_a_chunk_drops_only_that_chunk() -> void {
    let path = _path("inner.mcap")
    _write(path, 60, "", chunk_size: 400)
    let whole = read_bytes(path)
    let full = McapReader(path)
    let second = full.chunk_indexes[1]
    let before = full.chunk_indexes[0]
    full.close()
    let broken = _path("inner-cut.mcap")
    write_bytes(broken, whole.slice(0, second.chunk_start_offset + second.chunk_length // 2))
    let r = McapReader(broken)
    var n = 0
    for m in r.messages() { n += 1 }
    assert_true(n > 0 and n < 60)
    assert_eq(
        r.valid_end,
        before.chunk_start_offset + before.chunk_length + before.message_index_length
    )
    r.close()
}

fn _count(r: McapReader, topic: str, end: int) -> int {
    var n = 0
    for m in r.messages(topics: [topic], end: end) { n += 1 }
    return n
}

fn test_truncation_inside_a_message_index_group_keeps_every_channel_readable() -> void {
    let path = _path("index-group.mcap")
    _write(path, 100, "", chunk_size: 400)
    let whole = read_bytes(path)
    let full = McapReader(path)
    let chunk = full.chunk_indexes[2]
    let end = chunk.message_end_time + 1
    let want_a = _count(full, "/a", end)
    let want_b = _count(full, "/b", end)
    let offsets = sorted(chunk.message_index_offsets.values())
    assert_eq(offsets.len(), 2)
    full.close()
    let broken = _path("index-group-cut.mcap")
    write_bytes(broken, whole.slice(0, offsets[1]))
    let r = McapReader(broken)
    assert_eq(r.chunk_indexes.len(), 3)
    assert_eq(r.chunk_indexes[2].message_index_offsets.len(), 0)
    assert_eq(_count(r, "/a", end), want_a)
    assert_eq(_count(r, "/b", end), want_b)
    r.close()
    let fixed = reindex(broken)
    assert_eq(fixed.chunk_indexes[2].message_index_offsets.len(), 0)
    assert_eq(_count(fixed, "/a", end), want_a)
    assert_eq(_count(fixed, "/b", end), want_b)
    fixed.close()
}

fn test_reindex_restores_a_summary_after_truncation() -> void {
    let path = _path("reindex.mcap")
    _write(path, 100, "lz4", chunk_size: 400)
    let whole = read_bytes(path)
    let full = McapReader(path)
    let cut = full.chunk_indexes[3].chunk_start_offset + full.chunk_indexes[3].chunk_length + 7
    full.close()
    write_bytes(path, whole.slice(0, cut))
    let fixed = reindex(path)
    assert_true(fixed.indexed and fixed.complete)
    assert_eq(fixed.chunk_indexes.len(), 4)
    var n = 0
    for m in fixed.messages(topics: ["/a"]) {
        assert_eq(fixed.channels[m.channel_id].topic, "/a")
        n += 1
    }
    assert_true(n > 0)
    _check_prefix(fixed)
    fixed.close()
    let again = reindex(path, _path("reindex-copy.mcap"))
    assert_eq(again.statistics.message_count, fixed.statistics.message_count)
    again.close()
}

fn _check_prefix(r: McapReader) -> void {
    var n = 0
    for m in r.messages() {
        assert_eq(m.data, _payload(n))
        n += 1
    }
    assert_eq(n, r.statistics.message_count)
}

fn test_reindexing_an_intact_file_changes_nothing_observable() -> void {
    let path = _path("intact.mcap")
    _write(path, 50, "zstd")
    let r = reindex(path)
    assert_true(r.indexed)
    assert_eq(r.statistics.message_count, 50)
    _check_all(r, 50)
    r.close()
}
