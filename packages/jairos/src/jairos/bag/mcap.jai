#: MCAP 0.x container format: record classes, binary encoding and the opcode constants.
#: `McapWriter` and `McapReader` (in `jairos.bag.mcap_writer` and `jairos.bag.mcap_reader`) are built on these.
from jairos.bag.codec import crc32

let _pack = __prim__.bytes_pack
let _unpack = __prim__.bytes_unpack
let _join = __prim__.bytes_join

#: The 8 magic bytes at both ends of every MCAP file.
pub let MAGIC: bytes = __prim__.bytes_new([137, 77, 67, 65, 80, 48, 13, 10])

#: The opcode of the HEADER record.
pub let OP_HEADER = 1
#: The opcode of the FOOTER record.
pub let OP_FOOTER = 2
#: The opcode of the SCHEMA record.
pub let OP_SCHEMA = 3
#: The opcode of the CHANNEL record.
pub let OP_CHANNEL = 4
#: The opcode of the MESSAGE record.
pub let OP_MESSAGE = 5
#: The opcode of the CHUNK record.
pub let OP_CHUNK = 6
#: The opcode of the MESSAGE_INDEX record.
pub let OP_MESSAGE_INDEX = 7
#: The opcode of the CHUNK_INDEX record.
pub let OP_CHUNK_INDEX = 8
#: The opcode of the ATTACHMENT record.
pub let OP_ATTACHMENT = 9
#: The opcode of the ATTACHMENT_INDEX record.
pub let OP_ATTACHMENT_INDEX = 10
#: The opcode of the STATISTICS record.
pub let OP_STATISTICS = 11
#: The opcode of the METADATA record.
pub let OP_METADATA = 12
#: The opcode of the METADATA_INDEX record.
pub let OP_METADATA_INDEX = 13
#: The opcode of the SUMMARY_OFFSET record.
pub let OP_SUMMARY_OFFSET = 14
#: The opcode of the DATA_END record.
pub let OP_DATA_END = 15

#: Bytes of a record's opcode and length prefix.
pub let FRAME = 9
#: Bytes of a Message record before its payload.
pub let MESSAGE_FIXED = 22
#: Bytes of the Footer record, with its frame.
pub let FOOTER_SIZE = 29

#: A malformed or unreadable MCAP file.
pub class McapError extends ValueError {
    fn init(self, message: str) { super(message) }
}

#: A schema: `name` such as `std_msgs/msg/String`, `encoding` such as `ros2msg`, and its text as `data`.
pub class McapSchema {
    pub var id: int
    pub var name: str
    pub var encoding: str
    pub var data: bytes

    fn init(self, id: int, name: str, encoding: str, data: bytes) {
        self.id = id
        self.name = name
        self.encoding = encoding
        self.data = data
    }
}

#: A channel: one topic with one message encoding and schema (`schema_id` 0 means none).
pub class McapChannel {
    pub var id: int
    pub var schema_id: int
    pub var topic: str
    pub var message_encoding: str
    pub var metadata: dict[str, str]

    fn init(
        self,
        id: int,
        schema_id: int,
        topic: str,
        message_encoding: str,
        metadata: dict[str, str]
    ) {
        self.id = id
        self.schema_id = schema_id
        self.topic = topic
        self.message_encoding = message_encoding
        self.metadata = metadata
    }
}

#: One recorded message. Times are nanoseconds.
pub class McapMessage {
    pub var channel_id: int
    pub var sequence: int
    pub var log_time: int
    pub var publish_time: int
    pub var data: bytes

    fn init(self, channel_id: int, sequence: int, log_time: int, publish_time: int, data: bytes) {
        self.channel_id = channel_id
        self.sequence = sequence
        self.log_time = log_time
        self.publish_time = publish_time
        self.data = data
    }
}

#: Where a chunk is and what it holds. A `loose` index describes a run of top-level messages in a file written without chunks.
pub class ChunkIndex {
    pub var message_start_time: int
    pub var message_end_time: int
    pub var chunk_start_offset: int
    pub var chunk_length: int
    pub var message_index_offsets: dict[int, int]
    pub var message_index_length: int
    pub var compression: str
    pub var compressed_size: int
    pub var uncompressed_size: int
    pub var loose: bool

    fn init(
        self,
        message_start_time: int,
        message_end_time: int,
        chunk_start_offset: int,
        chunk_length: int,
        message_index_offsets: dict[int, int],
        message_index_length: int,
        compression: str,
        compressed_size: int,
        uncompressed_size: int,
        loose: bool = false
    ) {
        self.message_start_time = message_start_time
        self.message_end_time = message_end_time
        self.chunk_start_offset = chunk_start_offset
        self.chunk_length = chunk_length
        self.message_index_offsets = message_index_offsets
        self.message_index_length = message_index_length
        self.compression = compression
        self.compressed_size = compressed_size
        self.uncompressed_size = uncompressed_size
        self.loose = loose
    }
}

#: The Statistics record.
pub class McapStatistics {
    pub var message_count: int
    pub var schema_count: int
    pub var channel_count: int
    pub var attachment_count: int
    pub var metadata_count: int
    pub var chunk_count: int
    pub var message_start_time: int
    pub var message_end_time: int
    pub var channel_message_counts: dict[int, int]

    fn init(
        self,
        message_count: int,
        schema_count: int,
        channel_count: int,
        attachment_count: int,
        metadata_count: int,
        chunk_count: int,
        message_start_time: int,
        message_end_time: int,
        channel_message_counts: dict[int, int]
    ) {
        self.message_count = message_count
        self.schema_count = schema_count
        self.channel_count = channel_count
        self.attachment_count = attachment_count
        self.metadata_count = metadata_count
        self.chunk_count = chunk_count
        self.message_start_time = message_start_time
        self.message_end_time = message_end_time
        self.channel_message_counts = channel_message_counts
    }
}

#: An attachment: a named blob of `media_type`.
pub class McapAttachment {
    pub var log_time: int
    pub var create_time: int
    pub var name: str
    pub var media_type: str
    pub var data: bytes

    fn init(self, log_time: int, create_time: int, name: str, media_type: str, data: bytes) {
        self.log_time = log_time
        self.create_time = create_time
        self.name = name
        self.media_type = media_type
        self.data = data
    }
}

#: The AttachmentIndex record.
pub class AttachmentIndex {
    pub var offset: int
    pub var length: int
    pub var log_time: int
    pub var create_time: int
    pub var data_size: int
    pub var name: str
    pub var media_type: str

    fn init(
        self,
        offset: int,
        length: int,
        log_time: int,
        create_time: int,
        data_size: int,
        name: str,
        media_type: str
    ) {
        self.offset = offset
        self.length = length
        self.log_time = log_time
        self.create_time = create_time
        self.data_size = data_size
        self.name = name
        self.media_type = media_type
    }
}

#: A named string map.
pub class McapMetadata {
    pub var name: str
    pub var metadata: dict[str, str]

    fn init(self, name: str, metadata: dict[str, str]) {
        self.name = name
        self.metadata = metadata
    }
}

#: The MetadataIndex record.
pub class MetadataIndex {
    pub var offset: int
    pub var length: int
    pub var name: str

    fn init(self, offset: int, length: int, name: str) {
        self.offset = offset
        self.length = length
        self.name = name
    }
}

#: The Footer record's fields.
pub class McapFooter {
    pub var summary_start: int
    pub var summary_offset_start: int
    pub var summary_crc: int

    fn init(self, summary_start: int, summary_offset_start: int, summary_crc: int) {
        self.summary_start = summary_start
        self.summary_offset_start = summary_offset_start
        self.summary_crc = summary_crc
    }
}

#: A record with its opcode and framed bytes.
pub fn frame(opcode: int, content: bytes) -> bytes {
    return _join([_pack(0, "BQ", [opcode, content.len()]), content])
}

fn _framed(opcode: int, head: bytes, tail: bytes) -> bytes {
    return _join([_pack(0, "BQ", [opcode, head.len() + tail.len()]), head, tail])
}

#: A string map in MCAP form: a byte length, then key and value strings.
pub fn encode_string_map(map: dict[str, str]) -> bytes {
    var flat: list[any] = []
    for key in map.keys() {
        flat.push(key)
        flat.push(map[key])
    }
    let body = _pack(0, f"{flat.len()}S", [flat])
    return _join([_pack(0, "I", [body.len()]), body])
}

#: A `Map<uint16, uint64>` in MCAP form.
pub fn encode_int_map(map: dict[int, int]) -> bytes {
    var flat: list[any] = []
    for key in sorted(map.keys()) {
        flat.push(key)
        flat.push(map[key])
    }
    var format = ""
    for _ in 0..map.len() { format += "HQ" }
    let body = _pack(0, format, flat)
    return _join([_pack(0, "I", [body.len()]), body])
}

#: Read a string map at `pos`; returns it and the next offset.
pub fn decode_string_map(data: bytes, pos: int) -> (dict[str, str], int) {
    let head = _unpack("I", data, pos, 0)
    let end = head[1] + head[0]
    var at = head[1]
    var map: dict[str, str] = {}
    while at < end {
        let pair = _unpack("SS", data, at, 0)
        map[pair[0]] = pair[1]
        at = pair[2]
    }
    return (map, end)
}

#: Read a `Map<uint16, uint64>` at `pos`; returns it and the next offset.
pub fn decode_int_map(data: bytes, pos: int) -> (dict[int, int], int) {
    let head = _unpack("I", data, pos, 0)
    let end = head[1] + head[0]
    var at = head[1]
    var map: dict[int, int] = {}
    while at < end {
        let pair = _unpack("HQ", data, at, 0)
        map[pair[0]] = pair[1]
        at = pair[2]
    }
    return (map, end)
}

#: The Header record.
pub fn encode_header(profile: str, library: str) -> bytes {
    return frame(OP_HEADER, _pack(0, "SS", [profile, library]))
}

#: The Schema record.
pub fn encode_schema(schema: McapSchema) -> bytes {
    let head = _pack(0, "HSSI", [schema.id, schema.name, schema.encoding, schema.data.len()])
    return _framed(OP_SCHEMA, head, schema.data)
}

#: The Channel record.
pub fn encode_channel(channel: McapChannel) -> bytes {
    let head = _pack(
        0,
        "HHSS",
        [channel.id, channel.schema_id, channel.topic, channel.message_encoding]
    )
    return _framed(OP_CHANNEL, head, encode_string_map(channel.metadata))
}

#: The Message record header: frame and fixed fields, without the payload of `size` bytes.
pub fn message_header(
    channel_id: int,
    sequence: int,
    log_time: int,
    publish_time: int,
    size: int
) -> bytes {
    return _pack(
        0,
        "BQHIQQ",
        [OP_MESSAGE, MESSAGE_FIXED + size, channel_id, sequence, log_time, publish_time]
    )
}

#: The ChunkIndex record.
pub fn encode_chunk_index(ci: ChunkIndex) -> bytes {
    let head = _pack(
        0,
        "QQQQ",
        [
            ci.message_start_time,
            ci.message_end_time,
            ci.chunk_start_offset,
            ci.chunk_length,
        ]
    )
    let tail = _pack(
        0,
        "QSQQ",
        [
            ci.message_index_length,
            ci.compression,
            ci.compressed_size,
            ci.uncompressed_size,
        ]
    )
    return frame(OP_CHUNK_INDEX, _join([head, encode_int_map(ci.message_index_offsets), tail]))
}

#: The AttachmentIndex record.
pub fn encode_attachment_index(ai: AttachmentIndex) -> bytes {
    let body = _pack(
        0,
        "QQQQQSS",
        [
            ai.offset,
            ai.length,
            ai.log_time,
            ai.create_time,
            ai.data_size,
            ai.name,
            ai.media_type,
        ]
    )
    return frame(OP_ATTACHMENT_INDEX, body)
}

#: The MetadataIndex record.
pub fn encode_metadata_index(mi: MetadataIndex) -> bytes {
    return frame(OP_METADATA_INDEX, _pack(0, "QQS", [mi.offset, mi.length, mi.name]))
}

#: The Statistics record.
pub fn encode_statistics(s: McapStatistics) -> bytes {
    let head = _pack(
        0,
        "QHIIIIQQ",
        [
            s.message_count,
            s.schema_count,
            s.channel_count,
            s.attachment_count,
            s.metadata_count,
            s.chunk_count,
            s.message_start_time,
            s.message_end_time,
        ]
    )
    return frame(OP_STATISTICS, _join([head, encode_int_map(s.channel_message_counts)]))
}

#: The Metadata record.
pub fn encode_metadata(m: McapMetadata) -> bytes {
    return frame(OP_METADATA, _join([_pack(0, "S", [m.name]), encode_string_map(m.metadata)]))
}

#: The Attachment record, with its CRC.
pub fn encode_attachment(a: McapAttachment) -> bytes {
    let head = _pack(0, "QQSSQ", [a.log_time, a.create_time, a.name, a.media_type, a.data.len()])
    let crc = crc32(a.data, crc32(head))
    let tail = _pack(0, "I", [crc])
    return _join(
        [_pack(0, "BQ", [OP_ATTACHMENT, head.len() + a.data.len() + 4]), head, a.data, tail]
    )
}

#: The Chunk record around `compressed` records, and the encoded MessageIndex records are written separately.
pub fn encode_chunk(
    start: int,
    end: int,
    uncompressed_size: int,
    crc: int,
    compression: str,
    compressed: bytes
) -> list[bytes] {
    let head = _pack(
        0,
        "QQQISQ",
        [start, end, uncompressed_size, crc, compression, compressed.len()]
    )
    return [_pack(0, "BQ", [OP_CHUNK, head.len() + compressed.len()]), head, compressed]
}

#: A MessageIndex record for `channel_id`; `pairs` is `[time, offset, time, offset, ...]`.
pub fn encode_message_index(channel_id: int, pairs: list[int]) -> bytes {
    let size = pairs.len() * 8
    let head = _pack(0, "BQHI", [OP_MESSAGE_INDEX, 6 + size, channel_id, size])
    return _join([head, _pack(0, f"{pairs.len()}Q", [pairs])])
}

#: The SummaryOffset record for the group of `opcode` records at `start` of `length` bytes.
pub fn encode_summary_offset(opcode: int, start: int, length: int) -> bytes {
    return _pack(0, "BQBQQ", [OP_SUMMARY_OFFSET, 17, opcode, start, length])
}

#: The DataEnd record.
pub fn encode_data_end(crc: int) -> bytes { return _pack(0, "BQI", [OP_DATA_END, 4, crc]) }

#: The Footer record up to, and not including, its CRC field.
pub fn footer_prefix(summary_start: int, summary_offset_start: int) -> bytes {
    return _pack(0, "BQQQ", [OP_FOOTER, 20, summary_start, summary_offset_start])
}

#: Parse a Schema record's content.
pub fn parse_schema(data: bytes, pos: int) -> McapSchema {
    let r = _unpack("HSSI", data, pos, 0)
    return McapSchema(r[0], r[1], r[2], data.slice(r[4], r[4] + r[3]))
}

#: Parse a Channel record's content.
pub fn parse_channel(data: bytes, pos: int) -> McapChannel {
    let r = _unpack("HHSS", data, pos, 0)
    let m = decode_string_map(data, r[4])
    return McapChannel(r[0], r[1], r[2], r[3], m[0])
}

#: Parse a Message record's content of `end - pos` bytes.
pub fn parse_message(data: bytes, pos: int, end: int) -> McapMessage {
    let r = _unpack("HIQQ", data, pos, 0)
    return McapMessage(r[0], r[1], r[2], r[3], data.slice(r[4], end))
}

#: Parse a ChunkIndex record's content.
pub fn parse_chunk_index(data: bytes, pos: int) -> ChunkIndex {
    let h = _unpack("QQQQ", data, pos, 0)
    let m = decode_int_map(data, h[4])
    let t = _unpack("QSQQ", data, m[1], 0)
    return ChunkIndex(h[0], h[1], h[2], h[3], m[0], t[0], t[1], t[2], t[3])
}

#: Parse an AttachmentIndex record's content.
pub fn parse_attachment_index(data: bytes, pos: int) -> AttachmentIndex {
    let r = _unpack("QQQQQSS", data, pos, 0)
    return AttachmentIndex(r[0], r[1], r[2], r[3], r[4], r[5], r[6])
}

#: Parse a MetadataIndex record's content.
pub fn parse_metadata_index(data: bytes, pos: int) -> MetadataIndex {
    let r = _unpack("QQS", data, pos, 0)
    return MetadataIndex(r[0], r[1], r[2])
}

#: Parse a Statistics record's content.
pub fn parse_statistics(data: bytes, pos: int) -> McapStatistics {
    let h = _unpack("QHIIIIQQ", data, pos, 0)
    let m = decode_int_map(data, h[8])
    return McapStatistics(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], m[0])
}

#: Parse a Metadata record's content.
pub fn parse_metadata(data: bytes, pos: int) -> McapMetadata {
    let r = _unpack("S", data, pos, 0)
    let m = decode_string_map(data, r[1])
    return McapMetadata(r[0], m[0])
}

#: Parse an Attachment record's content of `end - pos` bytes, checking its CRC when it has one.
pub fn parse_attachment(data: bytes, pos: int, end: int) -> McapAttachment {
    let r = _unpack("QQSSQ", data, pos, 0)
    let data_end = r[5] + r[4]
    if data_end + 4 > end { throw McapError("attachment runs past its record") }
    let stored = _unpack("I", data, data_end, 0)[0]
    if stored != 0 and crc32(data.slice(pos, data_end)) != stored {
        throw McapError(f"attachment {repr(r[2])} fails its CRC")
    }
    return McapAttachment(r[0], r[1], r[2], r[3], data.slice(r[5], data_end))
}

#: Parse a Footer record's content.
pub fn parse_footer(data: bytes, pos: int) -> McapFooter {
    let r = _unpack("QQI", data, pos, 0)
    return McapFooter(r[0], r[1], r[2])
}
