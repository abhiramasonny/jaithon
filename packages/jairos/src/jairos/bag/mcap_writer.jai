#: MCAP writer: chunked, indexed and self-contained, so a file cut off at any point still holds every flushed chunk.
#: Schemas and channels are written to the data section as they are added, ahead of the chunk that first uses them.
from std.io import open, File
from jairos.bag.codec import compress, normalize, crc32
from jairos.bag.mcap import McapSchema, McapChannel, McapMetadata, McapAttachment, McapStatistics
from jairos.bag.mcap import ChunkIndex, AttachmentIndex, MetadataIndex
from jairos.bag.mcap import MAGIC, McapError
from jairos.bag.mcap import OP_SCHEMA, OP_CHANNEL, OP_CHUNK_INDEX, OP_ATTACHMENT_INDEX, OP_METADATA_INDEX, OP_STATISTICS
from jairos.bag.mcap import encode_header, encode_schema, encode_channel, message_header, encode_chunk
from jairos.bag.mcap import encode_message_index, encode_chunk_index, encode_attachment_index, encode_metadata_index
from jairos.bag.mcap import encode_statistics, encode_metadata, encode_attachment, encode_summary_offset
from jairos.bag.mcap import encode_data_end, footer_prefix

let _join = __prim__.bytes_join
let _pack = __prim__.bytes_pack

#: Default uncompressed chunk size in bytes.
pub let DEFAULT_CHUNK_SIZE = 4194304

#: Writes one MCAP file.
#:
#: ```
#: let w = McapWriter("/tmp/demo.mcap", compression: "zstd")
#: let schema = w.add_schema("std_msgs/msg/String", "ros2msg", bytes("string data"))
#: let channel = w.add_channel("/chatter", schema, "cdr", {})
#: w.write(channel, 1000, 1000, payload)
#: w.close()
#: ```
pub class McapWriter {
    pub let path: str
    pub let chunk_size: int
    pub let compression: str
    pub let level: int
    pub let chunk_crc: bool
    pub let message_index: bool
    pub let summary: bool
    pub let chunked: bool
    pub let schemas: dict[int, McapSchema]
    pub let channels: dict[int, McapChannel]
    pub var chunk_indexes: list[ChunkIndex]
    pub var attachment_indexes: list[AttachmentIndex]
    pub var metadata_indexes: list[MetadataIndex]
    pub var message_count: int
    pub var start_time: int
    pub var end_time: int
    pub var channel_counts: dict[int, int]
    let file: File
    var offset: int
    var data_crc: int
    var parts: list[bytes]
    var pending: int
    var pending_start: int
    var pending_end: int
    var pending_pairs: dict[int, list[int]]
    var next_schema: int
    var next_channel: int
    var closed: bool
    var schema_keys: dict[str, int]

    #: Create `path` and write the header. `compression` is `""`, `"lz4"` or `"zstd"` (`"none"` also means none).
    #: `chunked: false` writes every message loose, which costs the index; `summary: false` skips the summary.
    pub fn init(
        self,
        path: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        compression: str = "",
        level: int = 3,
        chunk_crc: bool = true,
        message_index: bool = true,
        summary: bool = true,
        chunked: bool = true,
        profile: str = "ros2",
        library: str = "jaiROS",
        resume: bool = false
    ) {
        self.path = path
        self.chunk_size = chunk_size
        self.compression = normalize(compression)
        self.level = level
        self.chunk_crc = chunk_crc
        self.message_index = message_index
        self.summary = summary
        self.chunked = chunked
        self.schemas = {}
        self.channels = {}
        self.chunk_indexes = []
        self.attachment_indexes = []
        self.metadata_indexes = []
        self.message_count = 0
        self.start_time = 0
        self.end_time = 0
        self.channel_counts = {}
        self.file = open(path, "w")
        self.offset = 0
        self.data_crc = 0
        self.parts = []
        self.pending = 0
        self.pending_start = 0
        self.pending_end = 0
        self.pending_pairs = {}
        self.next_schema = 1
        self.next_channel = 1
        self.closed = false
        self.schema_keys = {}
        if not resume {
            self._put(MAGIC)
            self._put(encode_header(profile, library))
        }
    }

    fn _put(self, data: bytes) -> void {
        let _written = self.file.write_bytes(data)
        self.data_crc = crc32(data, self.data_crc)
        self.offset += data.len()
    }

    fn _require_open(self) -> void {
        if self.closed { throw McapError(f"{self.path} is closed") }
    }

    #: Add a schema (or find the identical one already added) and return its id.
    pub fn add_schema(self, name: str, encoding: str, data: bytes) -> int {
        self._require_open()
        let key = f"{name}\n{encoding}\n{data.len()}\n{crc32(data)}"
        if self.schema_keys.has(key) { return self.schema_keys[key] }
        let schema = McapSchema(self.next_schema, name, encoding, data)
        self.next_schema += 1
        self.schemas[schema.id] = schema
        self.schema_keys[key] = schema.id
        self._put(encode_schema(schema))
        return schema.id
    }

    #: Add a channel and return its id. `schema_id` 0 means no schema.
    pub fn add_channel(
        self,
        topic: str,
        schema_id: int,
        message_encoding: str = "cdr",
        metadata: dict[str, str]? = null
    ) -> int {
        self._require_open()
        if schema_id != 0 and not self.schemas.has(schema_id) {
            throw McapError(f"no schema {schema_id}")
        }
        let channel = McapChannel(
            self.next_channel,
            schema_id,
            topic,
            message_encoding,
            metadata ?? {}
        )
        self.next_channel += 1
        self.channels[channel.id] = channel
        self.channel_counts[channel.id] = 0
        self._put(encode_channel(channel))
        return channel.id
    }

    #: Append a message. `publish_time` defaults to `log_time` when negative.
    pub fn write(
        self,
        channel_id: int,
        log_time: int,
        publish_time: int,
        data: bytes,
        sequence: int = 0
    ) -> void {
        if self.closed { throw McapError(f"{self.path} is closed") }
        if not self.channels.has(channel_id) { throw McapError(f"no channel {channel_id}") }
        let published = if publish_time < 0 { log_time } else { publish_time }
        let header = message_header(channel_id, sequence, log_time, published, data.len())
        if self.message_count == 0 or log_time < self.start_time { self.start_time = log_time }
        if log_time > self.end_time { self.end_time = log_time }
        self.message_count += 1
        self.channel_counts[channel_id] += 1
        if not self.chunked {
            self._put(header)
            self._put(data)
            return
        }
        if self.pending == 0 {
            self.pending_start = log_time
            self.pending_end = log_time
        } else {
            if log_time < self.pending_start { self.pending_start = log_time }
            if log_time > self.pending_end { self.pending_end = log_time }
        }
        if self.message_index {
            if not self.pending_pairs.has(channel_id) { self.pending_pairs[channel_id] = [] }
            let pairs = self.pending_pairs[channel_id]
            pairs.push(log_time)
            pairs.push(self.pending)
        }
        self.parts.push(header)
        self.parts.push(data)
        self.pending += header.len() + data.len()
        if self.pending >= self.chunk_size { self.flush_chunk() }
    }

    #: Write the pending messages as a chunk and push them to the operating system.
    pub fn flush_chunk(self) -> void {
        if self.pending > 0 {
            let records = _join(self.parts)
            let crc = if self.chunk_crc { crc32(records) } else { 0 }
            let packed = compress(self.compression, records, self.level)
            let chunk_start = self.offset
            let pieces = encode_chunk(
                self.pending_start,
                self.pending_end,
                records.len(),
                crc,
                self.compression,
                packed
            )
            var chunk_length = 0
            for piece in pieces {
                self._put(piece)
                chunk_length += piece.len()
            }
            let index_start = self.offset
            var offsets: dict[int, int] = {}
            for channel_id in sorted(self.pending_pairs.keys()) {
                offsets[channel_id] = self.offset
                self._put(encode_message_index(channel_id, self.pending_pairs[channel_id]))
            }
            self.chunk_indexes.push(
                ChunkIndex(
                    self.pending_start,
                    self.pending_end,
                    chunk_start,
                    chunk_length,
                    offsets,
                    self.offset - index_start,
                    self.compression,
                    packed.len(),
                    records.len()
                )
            )
            self.parts = []
            self.pending = 0
            self.pending_pairs = {}
        }
        self.file.flush()
    }

    #: Flush pending messages so a crash now loses nothing written so far.
    pub fn flush(self) -> void { self.flush_chunk() }

    #: Add a Metadata record.
    pub fn add_metadata(self, name: str, metadata: dict[str, str]) -> void {
        self._require_open()
        let start = self.offset
        let record = encode_metadata(McapMetadata(name, metadata))
        self._put(record)
        self.metadata_indexes.push(MetadataIndex(start, record.len(), name))
    }

    #: Add an Attachment record.
    pub fn add_attachment(
        self,
        name: str,
        media_type: str,
        data: bytes,
        log_time: int = 0,
        create_time: int = 0
    ) -> void {
        self._require_open()
        let start = self.offset
        let record = encode_attachment(
            McapAttachment(log_time, create_time, name, media_type, data)
        )
        self._put(record)
        self.attachment_indexes.push(
            AttachmentIndex(
                start,
                record.len(),
                log_time,
                create_time,
                data.len(),
                name,
                media_type
            )
        )
    }

    #: The bytes written so far, including pending messages not yet in a chunk.
    pub fn size(self) -> int { return self.offset + self.pending }

    #: Number of messages written.
    pub fn count(self) -> int { return self.message_count }

    #: Flush, write DataEnd, the summary and the footer, and close the file.
    pub fn close(self) -> void {
        if self.closed { return }
        self.flush_chunk()
        self._put(encode_data_end(self.data_crc))
        if not self.summary {
            let tail = _join([footer_prefix(0, 0), _pack(0, "I", [0]), MAGIC])
            self.file.write_bytes(tail)
            self.file.close()
            self.closed = true
            return
        }
        let summary_start = self.offset
        var summary_parts: list[bytes] = []
        var groups: list[tuple[int, int, int]] = []
        var position = summary_start
        var group: list[bytes] = []
        for id in sorted(self.schemas.keys()) { group.push(encode_schema(self.schemas[id])) }
        position = _close_group(OP_SCHEMA, group, position, groups, summary_parts)
        group = []
        for id in sorted(self.channels.keys()) { group.push(encode_channel(self.channels[id])) }
        position = _close_group(OP_CHANNEL, group, position, groups, summary_parts)
        let stats = McapStatistics(
            self.message_count,
            self.schemas.len(),
            self.channels.len(),
            self.attachment_indexes.len(),
            self.metadata_indexes.len(),
            self.chunk_indexes.len(),
            self.start_time,
            self.end_time,
            self.channel_counts
        )
        position = _close_group(
            OP_STATISTICS,
            [encode_statistics(stats)],
            position,
            groups,
            summary_parts
        )
        position = _close_group(
            OP_METADATA_INDEX,
            self.metadata_indexes.map(|i| encode_metadata_index(i)),
            position,
            groups,
            summary_parts
        )
        position = _close_group(
            OP_ATTACHMENT_INDEX,
            self.attachment_indexes.map(|i| encode_attachment_index(i)),
            position,
            groups,
            summary_parts
        )
        position = _close_group(
            OP_CHUNK_INDEX,
            self.chunk_indexes.map(|i| encode_chunk_index(i)),
            position,
            groups,
            summary_parts
        )
        let offset_start = position
        var offset_parts: list[bytes] = []
        for g in groups { offset_parts.push(encode_summary_offset(g[0], g[1], g[2])) }
        let prefix = footer_prefix(summary_start, if offset_parts.len() > 0 {
            offset_start
        } else {
            0
        })
        var crc = 0
        for p in summary_parts { crc = crc32(p, crc) }
        for p in offset_parts { crc = crc32(p, crc) }
        crc = crc32(prefix, crc)
        var out = summary_parts
        for p in offset_parts { out.push(p) }
        out.push(prefix)
        out.push(_pack(0, "I", [crc]))
        out.push(MAGIC)
        self.file.write_bytes(_join(out))
        self.file.close()
        self.closed = true
    }

    #: Reopen a damaged or unfinished `source` for appending: copy its good prefix and index into `target`,
    #: ready for more messages and a `close`. Used by `reindex`.
    pub static fn adopt(
        target: str,
        source: str,
        valid_end: int,
        schemas: list[McapSchema],
        channels: list[McapChannel],
        chunk_indexes: list[ChunkIndex],
        attachment_indexes: list[AttachmentIndex],
        metadata_indexes: list[MetadataIndex],
        counts: dict[int, int],
        start: int,
        end: int,
        compression: str = ""
    ) -> McapWriter {
        let writer = McapWriter(target, compression: compression, resume: true)
        let input = open(source, "r")
        var left = valid_end
        while left > 0 {
            let block = input.read_bytes(if left > 1048576 { 1048576 } else { left })
            if block.len() == 0 { break }
            writer._put(block)
            left -= block.len()
        }
        input.close()
        for s in schemas {
            writer.schemas[s.id] = s
            if s.id >= writer.next_schema { writer.next_schema = s.id + 1 }
        }
        for c in channels {
            writer.channels[c.id] = c
            if c.id >= writer.next_channel { writer.next_channel = c.id + 1 }
            writer.channel_counts[c.id] = counts.get(c.id) ?? 0
        }
        writer.chunk_indexes = chunk_indexes
        writer.attachment_indexes = attachment_indexes
        writer.metadata_indexes = metadata_indexes
        var total = 0
        for id in counts.keys() { total += counts[id] }
        writer.message_count = total
        writer.start_time = start
        writer.end_time = end
        return writer
    }
}

fn _close_group(
    opcode: int,
    records: list[bytes],
    position: int,
    groups: list[tuple[int, int, int]],
    parts: list[bytes]
) -> int {
    if records.len() == 0 { return position }
    var length = 0
    for r in records {
        parts.push(r)
        length += r.len()
    }
    groups.push((opcode, position, length))
    return position + length
}
