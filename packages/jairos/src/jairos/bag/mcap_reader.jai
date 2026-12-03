#: MCAP reader: opens through the summary when there is one, else scans the data section, so a cut-off file still yields
#: every complete chunk. `reindex` rewrites such a file with a fresh summary.
from std.io import open, File, Path
from std.core import Iterator, Iterable
from std.algo.sort import sort_by_key
from jairos.bag.codec import decompress, crc32
from jairos.bag.mcap import McapSchema, McapChannel, McapMessage, McapStatistics, McapAttachment, McapMetadata
from jairos.bag.mcap import ChunkIndex, AttachmentIndex, MetadataIndex, McapError
from jairos.bag.mcap import MAGIC, FRAME, FOOTER_SIZE, MESSAGE_FIXED
from jairos.bag.mcap import OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK, OP_MESSAGE_INDEX, OP_CHUNK_INDEX
from jairos.bag.mcap import OP_ATTACHMENT, OP_ATTACHMENT_INDEX, OP_STATISTICS, OP_METADATA, OP_METADATA_INDEX
from jairos.bag.mcap import OP_DATA_END, OP_FOOTER
from jairos.bag.mcap import parse_schema, parse_channel, parse_chunk_index, parse_attachment_index
from jairos.bag.mcap import parse_metadata_index, parse_statistics, parse_metadata, parse_attachment, parse_footer
from jairos.bag.mcap_writer import McapWriter

let _unpack = __prim__.bytes_unpack
let _CACHE_CHUNKS = 4

#: Reads one MCAP file.
#:
#: ```
#: let r = McapReader("/tmp/demo.mcap")
#: for m in r.messages(topics: ["/chatter"]) { print(m.log_time, m.data.len()) }
#: r.close()
#: ```
pub class McapReader {
    pub let path: str
    pub let size: int
    pub var profile: str
    pub var library: str
    pub var schemas: dict[int, McapSchema]
    pub var channels: dict[int, McapChannel]
    pub var chunk_indexes: list[ChunkIndex]
    pub var attachment_indexes: list[AttachmentIndex]
    pub var metadata_indexes: list[MetadataIndex]
    pub var statistics: McapStatistics
    #: True when the summary section was used, false when the data section had to be scanned.
    pub var indexed: bool
    #: True when the data section ended with a DataEnd record.
    pub var complete: bool
    #: Offset of the first byte after the last complete record (the end of the data section when `complete`).
    pub var valid_end: int
    let file: File
    let verify_crc: bool
    var cache: dict[int, bytes]
    var cache_order: list[int]

    #: Open `path`. `use_summary: false` forces the scan; `verify_crc` checks chunk and summary CRCs.
    pub fn init(self, path: str, use_summary: bool = true, verify_crc: bool = false) {
        self.path = path
        self.file = open(path, "r")
        self.size = self.file.size()
        self.verify_crc = verify_crc
        self.profile = ""
        self.library = ""
        self.schemas = {}
        self.channels = {}
        self.chunk_indexes = []
        self.attachment_indexes = []
        self.metadata_indexes = []
        self.statistics = McapStatistics(0, 0, 0, 0, 0, 0, 0, 0, {})
        self.indexed = false
        self.complete = false
        self.valid_end = 0
        self.cache = {}
        self.cache_order = []
        if self._read_at(0, 8) != MAGIC {
            self.file.close()
            throw McapError(f"{path} is not an MCAP file")
        }
        let header_end = self._read_header()
        if use_summary and self._open_summary() {
            self.indexed = true
            self.complete = true
        } else {
            self._reset()
            self._scan(header_end)
        }
    }

    fn _read_at(self, pos: int, count: int) -> bytes {
        if count <= 0 { return __prim__.bytes_new([]) }
        let _at = self.file.seek(pos)
        var got = self.file.read_bytes(count)
        if got.len() == count or got.len() == 0 { return got }
        var parts: list[bytes] = [got]
        var have = got.len()
        while have < count {
            let more = self.file.read_bytes(count - have)
            if more.len() == 0 { break }
            parts.push(more)
            have += more.len()
        }
        return __prim__.bytes_join(parts)
    }

    fn _read_header(self) -> int {
        let head = self._read_at(8, FRAME)
        if head.len() < FRAME { throw McapError(f"{self.path} ends inside its header") }
        let h = _unpack("BQ", head, 0, 0)
        let body = self._read_at(17, h[1])
        if h[0] != 1 or body.len() < h[1] { throw McapError(f"{self.path} has no header record") }
        let r = _unpack("SS", body, 0, 0)
        self.profile = r[0]
        self.library = r[1]
        return 17 + h[1]
    }

    fn _reset(self) -> void {
        self.schemas = {}
        self.channels = {}
        self.chunk_indexes = []
        self.attachment_indexes = []
        self.metadata_indexes = []
    }

    fn _open_summary(self) -> bool {
        if self.size < 8 + FRAME + FOOTER_SIZE + 8 { return false }
        let tail = self._read_at(self.size - 8 - FOOTER_SIZE, FOOTER_SIZE + 8)
        if tail.len() != FOOTER_SIZE + 8 or tail.slice(FOOTER_SIZE, FOOTER_SIZE + 8) != MAGIC {
            return false
        }
        let h = _unpack("BQ", tail, 0, 0)
        if h[0] != OP_FOOTER or h[1] != 20 { return false }
        let footer = parse_footer(tail, FRAME)
        let summary_end = self.size - 8 - FOOTER_SIZE
        if footer.summary_start == 0 or footer.summary_start > summary_end { return false }
        let block = self._read_at(footer.summary_start, summary_end - footer.summary_start)
        if self.verify_crc and footer.summary_crc != 0 {
            let crc = crc32(tail.slice(0, FRAME + 16), crc32(block))
            if crc != footer.summary_crc { return false }
        }
        var have_stats = false
        try {
            var pos = 0
            while pos < block.len() {
                let r = _unpack("BQ", block, pos, 0)
                let op = r[0]
                let body = r[2]
                if op == OP_SCHEMA {
                    let s = parse_schema(block, body)
                    self.schemas[s.id] = s
                } elif op == OP_CHANNEL {
                    let c = parse_channel(block, body)
                    self.channels[c.id] = c
                } elif op == OP_CHUNK_INDEX {
                    self.chunk_indexes.push(parse_chunk_index(block, body))
                } elif op == OP_ATTACHMENT_INDEX {
                    self.attachment_indexes.push(parse_attachment_index(block, body))
                } elif op == OP_METADATA_INDEX {
                    self.metadata_indexes.push(parse_metadata_index(block, body))
                } elif op == OP_STATISTICS {
                    self.statistics = parse_statistics(block, body)
                    have_stats = true
                }
                pos = body + r[1]
            }
        } catch _e: ValueError {
            return false
        }
        if not have_stats { return false }
        if self.statistics.message_count > 0 and self.chunk_indexes.len() == 0 { return false }
        self.valid_end = footer.summary_start
        return true
    }

    fn _scan(self, header_end: int) -> void {
        var pos = header_end
        var counts: dict[int, int] = {}
        var total = 0
        var first = 0
        var last = 0
        var chunks = 0
        var seen = false
        var loose_start = -1
        var loose_first = 0
        var loose_last = 0
        self.valid_end = pos
        loop {
            if pos + FRAME > self.size { break }
            let head = self._read_at(pos, FRAME)
            let h = _unpack("BQ", head, 0, 0)
            let op = h[0]
            let length = h[1]
            let body_at = pos + FRAME
            if length < 0 or body_at + length > self.size { break }
            if op == OP_MESSAGE {
                if length < MESSAGE_FIXED { break }
                let fixed = _unpack("HIQQ", self._read_at(body_at, MESSAGE_FIXED), 0, 0)
                let time = fixed[2]
                if loose_start < 0 {
                    loose_start = pos
                    loose_first = time
                    loose_last = time
                }
                if time < loose_first { loose_first = time }
                if time > loose_last { loose_last = time }
                counts[fixed[0]] = (counts.get(fixed[0]) ?? 0) + 1
                if not seen or time < first { first = time }
                if not seen or time > last { last = time }
                seen = true
                total += 1
                pos = body_at + length
                self.valid_end = pos
                continue
            }
            if loose_start >= 0 {
                self.chunk_indexes.push(
                    ChunkIndex(
                        loose_first,
                        loose_last,
                        loose_start,
                        pos - loose_start,
                        {},
                        0,
                        "",
                        pos - loose_start,
                        pos - loose_start,
                        true
                    )
                )
                loose_start = -1
            }
            if op == OP_DATA_END {
                self.complete = true
                break
            }
            if op == OP_FOOTER { break }
            if op == OP_SCHEMA {
                let s = parse_schema(self._read_at(body_at, length), 0)
                self.schemas[s.id] = s
            } elif op == OP_CHANNEL {
                let c = parse_channel(self._read_at(body_at, length), 0)
                self.channels[c.id] = c
            } elif op == OP_METADATA {
                let m = parse_metadata(self._read_at(body_at, length), 0)
                self.metadata_indexes.push(MetadataIndex(pos, FRAME + length, m.name))
            } elif op == OP_ATTACHMENT {
                let record = self._read_at(pos, FRAME + length)
                let a = parse_attachment(record, FRAME, record.len())
                self.attachment_indexes.push(
                    AttachmentIndex(
                        pos,
                        FRAME + length,
                        a.log_time,
                        a.create_time,
                        a.data.len(),
                        a.name,
                        a.media_type
                    )
                )
            } elif op == OP_CHUNK {
                let scanned = self._scan_chunk(pos, length)
                if scanned is null { break }
                let ci = scanned[0]
                pos = scanned[1]
                self.chunk_indexes.push(ci)
                chunks += 1
                let chunk_counts = scanned[2]
                for id in chunk_counts.keys() {
                    counts[id] = (counts.get(id) ?? 0) + chunk_counts[id]
                    total += chunk_counts[id]
                }
                if chunk_counts.len() > 0 {
                    if not seen or ci.message_start_time < first { first = ci.message_start_time }
                    if not seen or ci.message_end_time > last { last = ci.message_end_time }
                    seen = true
                }
                self.valid_end = pos
                continue
            }
            pos = body_at + length
            self.valid_end = pos
        }
        if loose_start >= 0 {
            self.chunk_indexes.push(
                ChunkIndex(
                    loose_first,
                    loose_last,
                    loose_start,
                    self.valid_end - loose_start,
                    {},
                    0,
                    "",
                    self.valid_end - loose_start,
                    self.valid_end - loose_start,
                    true
                )
            )
        }
        self.statistics = McapStatistics(
            total,
            self.schemas.len(),
            self.channels.len(),
            self.attachment_indexes.len(),
            self.metadata_indexes.len(),
            chunks,
            first,
            last,
            counts
        )
    }

    fn _scan_chunk(self, pos: int, length: int) -> (ChunkIndex, int, dict[int, int])? {
        let record = self._read_at(pos, FRAME + length)
        if record.len() < FRAME + length { return null }
        var records: bytes = __prim__.bytes_new([])
        var fields: list[any] = []
        try {
            fields = _unpack("QQQISQ", record, FRAME, 0)
            records = decompress(
                fields[4],
                record.slice(fields[6], fields[6] + fields[5]),
                fields[2]
            )
            if fields[3] != 0 and crc32(records) != fields[3] { return null }
        } catch _e: ValueError {
            return null
        }
        var counts: dict[int, int] = {}
        var at = 0
        try {
            while at < records.len() {
                let h = _unpack("BQ", records, at, 0)
                if h[0] == OP_MESSAGE {
                    let ch = _unpack("H", records, h[2], 0)[0]
                    counts[ch] = (counts.get(ch) ?? 0) + 1
                } elif h[0] == OP_SCHEMA {
                    let s = parse_schema(records, h[2])
                    self.schemas[s.id] = s
                } elif h[0] == OP_CHANNEL {
                    let c = parse_channel(records, h[2])
                    self.channels[c.id] = c
                }
                at = h[2] + h[1]
            }
        } catch _e: ValueError {
            return null
        }
        var next = pos + FRAME + length
        var offsets: dict[int, int] = {}
        loop {
            if next + FRAME > self.size { break }
            let h = _unpack("BQ", self._read_at(next, FRAME), 0, 0)
            if h[0] != OP_MESSAGE_INDEX or next + FRAME + h[1] > self.size { break }
            let ch = _unpack("H", self._read_at(next + FRAME, 2), 0, 0)[0]
            offsets[ch] = next
            next += FRAME + h[1]
        }
        if offsets.len() != counts.len() {
            offsets = {}
            next = pos + FRAME + length
        }
        let ci = ChunkIndex(
            fields[0],
            fields[1],
            pos,
            FRAME + length,
            offsets,
            next - (pos + FRAME + length),
            fields[4],
            fields[5],
            fields[2]
        )
        return (ci, next, counts)
    }

    fn _chunk_records(self, ci: ChunkIndex) -> bytes {
        if self.cache.has(ci.chunk_start_offset) { return self.cache[ci.chunk_start_offset] }
        let record = self._read_at(ci.chunk_start_offset, ci.chunk_length)
        if record.len() < ci.chunk_length { throw McapError(f"{self.path} ends inside a chunk") }
        var records = record
        if not ci.loose {
            let f = _unpack("QQQISQ", record, FRAME, 0)
            records = decompress(f[4], record.slice(f[6], f[6] + f[5]), f[2])
            if self.verify_crc and f[3] != 0 and crc32(records) != f[3] {
                throw McapError(f"chunk at {ci.chunk_start_offset} fails its CRC")
            }
        }
        self.cache[ci.chunk_start_offset] = records
        self.cache_order.push(ci.chunk_start_offset)
        if self.cache_order.len() > _CACHE_CHUNKS {
            let old = self.cache_order.pop(0)
            self.cache.remove(old)
        }
        return records
    }

    #: The messages of one chunk in `[start, end)` and `wanted` channels (all when null), in log-time order.
    pub fn chunk_messages(
        self,
        ci: ChunkIndex,
        wanted: dict[int, bool]?,
        start: int,
        end: int
    ) -> list[McapMessage] {
        let records = self._chunk_records(ci)
        var out: list[McapMessage] = []
        var ordered = true
        var previous = 0
        if wanted is not null and ci.message_index_offsets.len() > 0 {
            var positions: list[int] = []
            for ch in ci.message_index_offsets.keys() {
                if not wanted.has(ch) { continue }
                let index = self._read_at(ci.message_index_offsets[ch], FRAME + 6)
                let size = _unpack("I", index, FRAME + 2, 0)[0]
                let pairs = _unpack(f"{size // 8}Q", self._read_at(ci.message_index_offsets[ch] + FRAME + 6, size), 0, 0)[0]
                var i = 0
                while i < size // 8 {
                    let t = pairs[i]
                    if t >= start and t < end { positions.push(pairs[i + 1]) }
                    i += 2
                }
            }
            positions.sort()
            for at in positions {
                let h = _unpack("BQ", records, at, 0)
                let r = _unpack("HIQQ", records, h[2], 0)
                if r[2] < previous { ordered = false }
                previous = r[2]
                out.push(McapMessage(r[0], r[1], r[2], r[3], records.slice(r[4], h[2] + h[1])))
            }
        } else {
            var at = 0
            let n = records.len()
            while at < n {
                let h = _unpack("BQ", records, at, 0)
                if h[0] == OP_MESSAGE {
                    let r = _unpack("HIQQ", records, h[2], 0)
                    if r[2] >= start and r[2] < end and (wanted is null or wanted.has(r[0])) {
                        if r[2] < previous { ordered = false }
                        previous = r[2]
                        out.push(
                            McapMessage(r[0], r[1], r[2], r[3], records.slice(r[4], h[2] + h[1]))
                        )
                    }
                } elif h[0] == OP_SCHEMA {
                    let s = parse_schema(records, h[2])
                    if not self.schemas.has(s.id) { self.schemas[s.id] = s }
                } elif h[0] == OP_CHANNEL {
                    let c = parse_channel(records, h[2])
                    if not self.channels.has(c.id) { self.channels[c.id] = c }
                }
                at = h[2] + h[1]
            }
        }
        if ordered { return out }
        return sort_by_key(out, |m| m.log_time)
    }

    #: The channels recording `topic`.
    pub fn channels_for(self, topic: str) -> list[McapChannel] {
        var found: list[McapChannel] = []
        for id in sorted(self.channels.keys()) {
            if self.channels[id].topic == topic { found.push(self.channels[id]) }
        }
        return found
    }

    #: Every message, ordered by log time, optionally limited to `topics` and to `start <= log_time < end` (nanoseconds).
    pub fn messages(
        self,
        topics: list[str]? = null,
        start: int = 0,
        end: int = 9223372036854775807
    ) -> McapMessages {
        var wanted: dict[int, bool]? = null
        if topics is not null {
            var set: dict[int, bool] = {}
            for id in self.channels.keys() {
                if topics.contains(self.channels[id].topic) { set[id] = true }
            }
            wanted = set
        }
        return McapMessages(self, wanted, start, end)
    }

    #: The earliest and latest log times, or `(0, 0)` when empty.
    pub fn time_range(self) -> (int, int) {
        return (self.statistics.message_start_time, self.statistics.message_end_time)
    }

    #: The attachments, optionally only those called `name`.
    pub fn attachments(self, name: str? = null) -> list[McapAttachment] {
        var out: list[McapAttachment] = []
        for ai in self.attachment_indexes {
            if name is not null and ai.name != name { continue }
            let record = self._read_at(ai.offset, ai.length)
            out.push(parse_attachment(record, FRAME, record.len()))
        }
        return out
    }

    #: The Metadata records, optionally only those called `name`.
    pub fn metadata_records(self, name: str? = null) -> list[McapMetadata] {
        var out: list[McapMetadata] = []
        for mi in self.metadata_indexes {
            if name is not null and mi.name != name { continue }
            out.push(parse_metadata(self._read_at(mi.offset + FRAME, mi.length - FRAME), 0))
        }
        return out
    }

    #: Close the file.
    pub fn close(self) -> void { self.file.close() }
}

#: The messages of a reader in log-time order: chunks are loaded as the merge reaches their start time.
pub class McapMessages: Iterator[McapMessage], Iterable[McapMessage] {
    let reader: McapReader
    let wanted: dict[int, bool]?
    let start: int
    let end: int
    var pending: list[ChunkIndex]
    var batches: list[list[McapMessage]]
    var cursors: list[int]

    fn init(self, reader: McapReader, wanted: dict[int, bool]?, start: int, end: int) {
        self.reader = reader
        self.wanted = wanted
        self.start = start
        self.end = end
        self.batches = []
        self.cursors = []
        var chosen: list[ChunkIndex] = []
        for ci in reader.chunk_indexes {
            if ci.message_end_time < start or ci.message_start_time >= end { continue }
            if wanted is not null and ci.message_index_offsets.len() > 0 {
                var hit = false
                for id in ci.message_index_offsets.keys() {
                    if wanted.has(id) { hit = true }
                }
                if not hit { continue }
            }
            chosen.push(ci)
        }
        self.pending = sort_by_key(chosen, |c| c.message_start_time)
    }

    #: This stream itself.
    pub fn iter(self) -> Iterator[McapMessage] { return self }

    #: The next message in log-time order, or null at the end.
    pub fn next(self) -> McapMessage? {
        loop {
            var best = -1
            var best_time = 0
            var i = 0
            while i < self.batches.len() {
                let batch = self.batches[i]
                let at = self.cursors[i]
                if at >= batch.len() {
                    self.batches.pop(i)
                    self.cursors.pop(i)
                    continue
                }
                let t = batch[at].log_time
                if best < 0 or t < best_time {
                    best = i
                    best_time = t
                }
                i += 1
            }
            if self.pending.len() > 0 and
                (best < 0 or self.pending[0].message_start_time <= best_time) {
                let ci = self.pending.pop(0)
                let messages = self.reader.chunk_messages(ci, self.wanted, self.start, self.end)
                if messages.len() > 0 {
                    self.batches.push(messages)
                    self.cursors.push(0)
                }
                continue
            }
            if best < 0 { return null }
            let message = self.batches[best][self.cursors[best]]
            self.cursors[best] += 1
            return message
        }
    }
}

#: Rebuild the summary of the MCAP file at `path`, dropping any incomplete record at its end, and return a reader
#: for the result. Writes to `target` when given, else replaces `path`.
pub fn reindex(path: str, target: str? = null) -> McapReader {
    let source = McapReader(path, use_summary: false)
    let out = target ?? path + ".reindex"
    var chunks: list[ChunkIndex] = []
    for ci in source.chunk_indexes {
        if not ci.loose { chunks.push(ci) }
    }
    let writer = McapWriter.adopt(
        out,
        path,
        source.valid_end,
        source.schemas.values(),
        source.channels.values(),
        chunks,
        source.attachment_indexes,
        source.metadata_indexes,
        source.statistics.channel_message_counts,
        source.statistics.message_start_time,
        source.statistics.message_end_time
    )
    source.close()
    writer.close()
    if target is null {
        Path(path).remove()
        Path(out).rename(Path(path))
    }
    return McapReader(target ?? path)
}
