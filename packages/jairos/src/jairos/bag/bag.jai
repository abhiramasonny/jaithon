#: rosbag2-compatible bag directories: `metadata.yaml` plus `<name>_<n>.mcap` files, written with splitting, read as one stream.
#: `ros2 bag info` and `play` read what `BagWriter` writes, and `BagReader` reads `ros2 bag record -s mcap` bags.
from std.io import write_file, read_bytes, write_bytes, Path
from std.core import Iterator, Iterable
from std.os import temp_dir
from jairos.registry import lookup
from jairos.bag.codec import decompress, crc32
from jairos.bag.mcap import McapSchema, McapMessage
from jairos.bag.mcap_writer import McapWriter, DEFAULT_CHUNK_SIZE
from jairos.bag.mcap_reader import McapReader, McapMessages, reindex
from jairos.bag.meta import BagMetadata, TopicMeta, FileMeta, QosProfile, qos_to_yaml, qos_from_yaml
from jairos.bag.schema import schema_text
import jairos.msg as _msg

#: Raised for a bag directory that cannot be written or read.
pub class BagError extends ValueError {
    fn init(self, message: str) { super(message) }
}

let _MAX_TIME = 9223372036854775807

#: One recorded message with its topic and type resolved.
pub class BagMessage {
    pub var topic: str
    pub var type_name: str
    pub var log_time: int
    pub var publish_time: int
    pub var sequence: int
    pub var data: bytes

    fn init(
        self,
        topic: str,
        type_name: str,
        log_time: int,
        publish_time: int,
        sequence: int,
        data: bytes
    ) {
        self.topic = topic
        self.type_name = type_name
        self.log_time = log_time
        self.publish_time = publish_time
        self.sequence = sequence
        self.data = data
    }

    #: The message as its generated class (the type's module must be one of `jairos.msg`).
    pub fn decode(self) -> any { return lookup(self.type_name).from_cdr(self.data) }
}

fn _hash_of(type_name: str) -> str {
    try {
        return lookup(type_name).TYPE_HASH
    } catch _e: KeyError {
        return ""
    }
}

#: A bag being written.
#:
#: ```
#: let bag = BagWriter("/tmp/demo_bag", compression: "zstd")
#: bag.create_topic("/chatter", "std_msgs/msg/String")
#: bag.write_message("/chatter", 1000000000, String("hello"))
#: bag.close()
#: ```
pub class BagWriter {
    pub let uri: str
    pub let metadata: BagMetadata
    pub let max_bag_size: int
    pub let max_bag_duration: int
    let base: str
    let chunk_size: int
    let compression: str
    let level: int
    let chunk_crc: bool
    let message_index: bool
    let summary: bool
    let chunked: bool
    let schema_encoding: str
    var writer: McapWriter
    var channels: dict[str, int]
    var schemas: dict[str, McapSchema]
    var counts: dict[str, int]
    var file_number: int
    var file_first: int
    var file_last: int
    var file_messages: int
    var first_time: int
    var last_time: int
    var total: int
    var closed: bool

    #: Create the bag directory `uri` (which must not exist) and its first file. `max_bag_size` (bytes) and
    #: `max_bag_duration` (nanoseconds) split the bag into more files when above zero. `compression` is MCAP chunk
    #: compression: `"none"`, `"lz4"` or `"zstd"`.
    pub fn init(
        self,
        uri: str,
        max_bag_size: int = 0,
        max_bag_duration: int = 0,
        compression: str = "",
        level: int = 3,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_crc: bool = true,
        message_index: bool = true,
        summary: bool = true,
        chunked: bool = true,
        schema_encoding: str = "ros2msg",
        custom_data: dict[str, str] = {},
        ros_distro: str = "jazzy"
    ) {
        let dir = Path(uri)
        if dir.exists() { throw BagError(f"output folder '{uri}' already exists") }
        dir.mkdir(parents: true)
        self.uri = uri
        self.base = dir.normalize().name()
        self.max_bag_size = max_bag_size
        self.max_bag_duration = max_bag_duration
        self.chunk_size = chunk_size
        self.compression = compression
        self.level = level
        self.chunk_crc = chunk_crc
        self.message_index = message_index
        self.summary = summary
        self.chunked = chunked
        self.schema_encoding = schema_encoding
        self.metadata = BagMetadata("mcap", ros_distro, custom_data)
        self.channels = {}
        self.schemas = {}
        self.counts = {}
        self.file_number = 0
        self.file_first = 0
        self.file_last = 0
        self.file_messages = 0
        self.first_time = 0
        self.last_time = 0
        self.total = 0
        self.closed = false
        self.writer = self._open_file()
    }

    fn _file_name(self) -> str { return f"{self.base}_{self.file_number}.mcap" }

    fn _open_file(self) -> McapWriter {
        let w = McapWriter(
            Path(self.uri).join(self._file_name()).to_str(),
            chunk_size: self.chunk_size,
            compression: self.compression,
            level: self.level,
            chunk_crc: self.chunk_crc,
            message_index: self.message_index,
            summary: self.summary,
            chunked: self.chunked
        )
        let first = BagMetadata("mcap", self.metadata.ros_distro, self.metadata.custom_data)
        first.files.push(FileMeta(self._file_name(), 0, 0, 0))
        w.add_metadata("rosbag2", {"serialized_metadata": first.to_embedded_yaml()})
        self.file_number += 1
        self.file_messages = 0
        self.channels = {}
        for name in self.metadata.topics.map(|t| t.name) {
            self._register(w, self.metadata.topic(name))
        }
        return w
    }

    fn _register(self, w: McapWriter, t: TopicMeta?) -> void {
        if t is null { return }
        var schema_id = 0
        if self.schemas.has(t.name) {
            let s = self.schemas[t.name]
            schema_id = w.add_schema(s.name, s.encoding, s.data)
        } elif not t.type_name.is_empty() {
            schema_id = w.add_schema(
                t.type_name,
                self.schema_encoding,
                bytes(schema_text(t.type_name, self.schema_encoding))
            )
        }
        var meta: dict[str, str] = {"offered_qos_profiles": qos_to_yaml(t.qos)}
        if not t.type_description_hash.is_empty() {
            meta["topic_type_hash"] = t.type_description_hash
        }
        self.channels[t.name] = w.add_channel(t.name, schema_id, t.serialization_format, meta)
    }

    #: Declare a topic. `qos` lists the offered profiles (a default reliable, volatile profile when empty). Pass `schema`
    #: to record a type this library has no definition of.
    pub fn create_topic(
        self,
        name: str,
        type_name: str,
        qos: list[QosProfile] = [],
        serialization_format: str = "cdr",
        schema: McapSchema? = null
    ) -> void {
        if self.closed { throw BagError(f"{self.uri} is closed") }
        if self.metadata.topic(name) is not null { return }
        let t = TopicMeta(name, type_name, serialization_format, if qos.len() == 0 {
            [QosProfile()]
        } else {
            qos
        }, _hash_of(type_name), 0)
        self.metadata.topics.push(t)
        self.counts[name] = 0
        if schema is not null { self.schemas[name] = schema }
        self._register(self.writer, t)
    }

    #: Append raw `data` for `topic` at `time` (nanoseconds since the epoch). Splits the bag first when a limit is reached.
    pub fn write(
        self,
        topic: str,
        time: int,
        data: bytes,
        publish_time: int = -1,
        sequence: int = 0
    ) -> void {
        if self.closed { throw BagError(f"{self.uri} is closed") }
        if not self.channels.has(topic) { throw BagError(f"topic {topic} was not created") }
        if self.file_messages > 0 {
            let by_size = self.max_bag_size > 0 and self.writer.size() >= self.max_bag_size
            let by_time = self.max_bag_duration > 0 and
                time - self.file_first >= self.max_bag_duration
            if by_size or by_time { self.split() }
        }
        self.writer.write(self.channels[topic], time, publish_time, data, sequence)
        if self.file_messages == 0 {
            self.file_first = time
            self.file_last = time
        }
        if time > self.file_last { self.file_last = time }
        if time < self.file_first { self.file_first = time }
        self.file_messages += 1
        if self.total == 0 or time < self.first_time { self.first_time = time }
        if self.total == 0 or time > self.last_time { self.last_time = time }
        self.total += 1
        self.counts[topic] += 1
    }

    #: Serialize `message` to CDR and append it.
    pub fn write_message(
        self,
        topic: str,
        time: int,
        message: any,
        publish_time: int = -1
    ) -> void {
        self.write(topic, time, message.to_cdr(), publish_time)
    }

    fn _snapshot(self) -> BagMetadata {
        let m = BagMetadata("mcap", self.metadata.ros_distro, self.metadata.custom_data)
        for t in self.metadata.topics {
            m.topics.push(
                TopicMeta(
                    t.name,
                    t.type_name,
                    t.serialization_format,
                    t.qos,
                    t.type_description_hash,
                    self.counts[t.name]
                )
            )
        }
        for f in self.metadata.files { m.files.push(f) }
        m.message_count = self.total
        if self.total > 0 {
            m.starting_time = self.first_time
            m.duration = self.last_time - self.first_time
        }
        return m
    }

    fn _close_file(self) -> void {
        let start = if self.file_messages > 0 { self.file_first } else { 0 }
        let span = if self.file_messages > 0 { self.file_last - self.file_first } else { 0 }
        self.metadata.files.push(
            FileMeta(f"{self.base}_{self.file_number - 1}.mcap", start, span, self.file_messages)
        )
        self.writer.add_metadata(
            "rosbag2",
            {"serialized_metadata": self._snapshot().to_embedded_yaml()}
        )
        self.writer.close()
    }

    #: Close the current file and continue in the next.
    pub fn split(self) -> void {
        self._close_file()
        self.writer = self._open_file()
    }

    #: Push everything written so far to disk.
    pub fn flush(self) -> void { self.writer.flush() }

    #: Messages written so far.
    pub fn count(self) -> int { return self.total }

    #: Close the last file and write `metadata.yaml`. Returns the bag's metadata.
    pub fn close(self) -> BagMetadata {
        if self.closed { return self._snapshot() }
        self._close_file()
        self.closed = true
        let m = self._snapshot()
        write_file(Path(self.uri).join("metadata.yaml").to_str(), m.to_yaml())
        return m
    }
}

fn _topic_of(reader: McapReader, channel_id: int) -> (str, str) {
    let c = reader.channels[channel_id]
    let type_name = if c.schema_id != 0 and reader.schemas.has(c.schema_id) {
        reader.schemas[c.schema_id].name
    } else {
        ""
    }
    return (c.topic, type_name)
}

fn _read_qos(c: any) -> list[QosProfile] {
    let text = c.metadata.get("offered_qos_profiles") ?? ""
    try {
        return qos_from_yaml(text)
    } catch _e: ValueError {
        return []
    }
}

#: Metadata describing `readers` (one per file, in order), with `paths` as the file names.
pub fn build_metadata(
    readers: list[McapReader],
    paths: list[str],
    custom_data: dict[str, str] = {},
    ros_distro: str = "jazzy"
) -> BagMetadata {
    let m = BagMetadata("mcap", ros_distro, custom_data)
    var first = 0
    var last = 0
    var seen = false
    var topics: dict[str, TopicMeta] = {}
    var order: list[str] = []
    for (i, r) in readers.enumerate() {
        let stats = r.statistics
        m.files.push(
            FileMeta(
                paths[i],
                stats.message_start_time,
                stats.message_end_time - stats.message_start_time,
                stats.message_count
            )
        )
        if stats.message_count > 0 {
            if not seen or stats.message_start_time < first { first = stats.message_start_time }
            if not seen or stats.message_end_time > last { last = stats.message_end_time }
            seen = true
        }
        m.message_count += stats.message_count
        for id in sorted(r.channels.keys()) {
            let c = r.channels[id]
            let info = _topic_of(r, id)
            let key = info[0] + "\n" + info[1]
            if not topics.has(key) {
                topics[key] = TopicMeta(
                    info[0],
                    info[1],
                    c.message_encoding,
                    _read_qos(c),
                    c.metadata.get("topic_type_hash") ?? "",
                    0
                )
                order.push(key)
            }
            topics[key].message_count += stats.channel_message_counts.get(id) ?? 0
        }
    }
    for key in order { m.topics.push(topics[key]) }
    if seen {
        m.starting_time = first
        m.duration = last - first
    }
    return m
}

fn _storage_files(uri: str, meta: BagMetadata?) -> list[str] {
    let dir = Path(uri)
    var names: list[str] = []
    if meta is not null {
        for f in meta.files { names.push(f.path) }
    }
    if names.len() == 0 {
        for p in dir.list() {
            if p.name().ends_with(".mcap") or p.name().ends_with(".mcap.zstd") {
                names.push(p.name())
            }
        }
        names = sorted(names)
    }
    return names
}

fn _unpack_file(path: str) -> str {
    let out = Path(temp_dir()).join(f"jairos-{crc32(bytes(path))}-{Path(path).stem()}")
    let raw = decompress("zstd", read_bytes(path))
    write_bytes(out.to_str(), raw)
    return out.to_str()
}

#: A bag being read: one stream of messages in log-time order across all its files.
#:
#: ```
#: let bag = BagReader("/tmp/demo_bag")
#: for m in bag.messages(topics: ["/chatter"]) { print(m.log_time, m.decode().data) }
#: bag.close()
#: ```
pub class BagReader {
    pub let uri: str
    pub let metadata: BagMetadata
    pub let readers: list[McapReader]
    pub let files: list[str]
    pub let message_compression: bool

    #: Open the bag directory (or single `.mcap` file) `uri`. A directory without a usable `metadata.yaml` is described
    #: by scanning its files.
    pub fn init(self, uri: str, use_summary: bool = true, verify_crc: bool = false) {
        self.uri = uri
        let path = Path(uri)
        var loaded: BagMetadata? = null
        var names: list[str] = []
        var base = uri
        if path.is_file() {
            names = [path.name()]
            base = path.parent().to_str()
        } else {
            if not path.is_dir() { throw BagError(f"{uri} is not a bag") }
            let meta_path = path.join("metadata.yaml")
            if meta_path.is_file() {
                try {
                    loaded = BagMetadata.from_yaml(meta_path.read_text())
                } catch _e: ValueError {
                    loaded = null
                }
            }
            names = _storage_files(uri, loaded)
        }
        if loaded is not null and loaded.storage_identifier != "mcap" {
            throw BagError(
                f"{uri} uses {loaded.storage_identifier} storage; only mcap bags are supported"
            )
        }
        if names.len() == 0 { throw BagError(f"{uri} holds no mcap files") }
        self.files = names
        self.readers = []
        for name in names {
            var file = Path(base).join(name).to_str()
            if file.ends_with(".zstd") { file = _unpack_file(file) }
            self.readers.push(McapReader(file, use_summary: use_summary, verify_crc: verify_crc))
        }
        self.message_compression = loaded is not null and loaded.compression_mode == "message"
        if loaded is not null and
            loaded.message_count == self._count() and
            loaded.files.len() == names.len() {
            self.metadata = loaded
        } else {
            var custom: dict[str, str] = {}
            if loaded is not null { custom = loaded.custom_data }
            self.metadata = build_metadata(self.readers, names, custom, if loaded is not null {
                loaded.ros_distro
            } else {
                ""
            })
        }
    }

    fn _count(self) -> int {
        var n = 0
        for r in self.readers { n += r.statistics.message_count }
        return n
    }

    #: The topics with their types, QoS and message counts.
    pub fn topics(self) -> list[TopicMeta] { return self.metadata.topics }

    #: The schema recorded for `topic`, or null.
    pub fn schema_for(self, topic: str) -> McapSchema? {
        for r in self.readers {
            for c in r.channels.values() {
                if c.topic == topic and r.schemas.has(c.schema_id) { return r.schemas[c.schema_id] }
            }
        }
        return null
    }

    #: The time of the first message in nanoseconds since the epoch.
    pub fn start_time(self) -> int { return self.metadata.starting_time }

    #: The time of the last message.
    pub fn end_time(self) -> int { return self.metadata.starting_time + self.metadata.duration }

    #: Messages in log-time order, limited to `topics` (all when null) and to `start <= time < end`.
    pub fn messages(
        self,
        topics: list[str]? = null,
        start: int = 0,
        end: int = _MAX_TIME
    ) -> BagMessages {
        return BagMessages(self, topics, start, end)
    }

    #: Total size in bytes of the storage files and `metadata.yaml`.
    pub fn size(self) -> int {
        var total = 0
        for r in self.readers { total += r.size }
        let meta = Path(self.uri).join("metadata.yaml")
        if Path(self.uri).is_dir() and meta.is_file() { total += meta.size() }
        return total
    }

    #: Close every file.
    pub fn close(self) -> void {
        for r in self.readers { r.close() }
    }
}

#: The merged message stream of a `BagReader`.
pub class BagMessages: Iterator[BagMessage], Iterable[BagMessage] {
    let bag: BagReader
    var streams: list[McapMessages]
    var heads: list[McapMessage?]

    fn init(self, bag: BagReader, topics: list[str]?, start: int, end: int) {
        self.bag = bag
        self.streams = []
        self.heads = []
        for r in bag.readers {
            let s = r.messages(topics, start, end)
            self.streams.push(s)
            self.heads.push(s.next())
        }
    }

    #: This stream itself.
    pub fn iter(self) -> Iterator[BagMessage] { return self }

    #: The next message in log-time order, or null at the end.
    pub fn next(self) -> BagMessage? {
        var best = -1
        for i in 0..self.heads.len() {
            let h = self.heads[i]
            if h is null { continue }
            if best < 0 or h.log_time < self.heads[best].log_time { best = i }
        }
        if best < 0 { return null }
        let m = self.heads[best]
        self.heads[best] = self.streams[best].next()
        let info = _topic_of(self.bag.readers[best], m.channel_id)
        var data = m.data
        if self.bag.message_compression { data = decompress("zstd", data) }
        return BagMessage(info[0], info[1], m.log_time, m.publish_time, m.sequence, data)
    }
}

fn _size_text(bytes_count: int) -> str {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"]
    var size = float(bytes_count)
    var unit = 0
    while size >= 1024.0 and unit < 4 {
        size /= 1024.0
        unit += 1
    }
    return f"{size:.1f} {units[unit]}"
}

fn _seconds_text(ns: int) -> str {
    return f"{ns // 1000000000}.{str(ns % 1000000000).pad_left(9, "0")}"
}

fn _time_text(ns: int) -> str {
    let local = __prim__.time_format(ns // 1000000000, "%b %e %Y %H:%M:%S", false)
    return f"{local}.{str(ns % 1000000000).pad_left(9, "0")} ({_seconds_text(ns)})"
}

#: The text `ros2 bag info` prints for `bag`. `verbose` adds each topic's size contribution (a full read).
#: `names_only` lists just the topic names.
pub fn info(
    bag: BagReader,
    verbose: bool = false,
    names_only: bool = false,
    sort: str = "name"
) -> str {
    let m = bag.metadata
    var topics: list[TopicMeta] = []
    for t in m.topics { topics.push(t) }
    if names_only {
        return "\n".join(sorted(topics.map(|t| t.name)))
    }
    let sizes: dict[str, int] = {}
    if verbose {
        for msg in bag.messages() {
            sizes[msg.topic] = (sizes.get(msg.topic) ?? 0) + msg.data.len()
        }
    }
    var keyed: dict[str, TopicMeta] = {}
    var keys: list[str] = []
    for t in topics {
        let key = if sort == "count" {
            str(t.message_count).pad_left(20, "0") + t.name
        } elif sort == "type" {
            t.type_name + "\n" + t.name
        } else {
            t.name + "\n" + t.type_name
        }
        keyed[key] = t
        keys.push(key)
    }
    var lines: list[str] = []
    lines.push("")
    let label = 19
    var files = ""
    for (i, f) in m.files.enumerate() {
        files += (if i == 0 { "" } else { "\n" + " ".repeat(label) }) + f.path
    }
    lines.push("Files:".pad_right(label) + files)
    lines.push("Bag size:".pad_right(label) + _size_text(bag.size()))
    lines.push("Storage id:".pad_right(label) + m.storage_identifier)
    lines.push("ROS Distro:".pad_right(label) + m.ros_distro)
    lines.push("Duration:".pad_right(label) + _seconds_text(m.duration) + "s")
    lines.push("Start:".pad_right(label) + _time_text(m.starting_time))
    lines.push("End:".pad_right(label) + _time_text(m.starting_time + m.duration))
    lines.push("Messages:".pad_right(label) + str(m.message_count))
    var first = true
    var info_lines: list[str] = []
    for key in if sort == "count" { sorted(keys).reversed() } else { sorted(keys) } {
        let t = keyed[key]
        var row = f"Topic: {t.name} | Type: {t.type_name} | Count: {t.message_count}"
        if verbose { row += f" | Size Contribution: {_size_text(sizes.get(t.name) ?? 0)}" }
        row += f" | Serialization Format: {t.serialization_format}"
        info_lines.push((if first { "Topic information: " } else { " ".repeat(label) }) + row)
        first = false
    }
    if info_lines.len() == 0 { info_lines.push("Topic information: ") }
    for l in info_lines { lines.push(l) }
    lines.push("Service:".pad_right(label) + "0")
    lines.push("Service information: ")
    return "\n".join(lines)
}

#: Rebuild the MCAP summaries and `metadata.yaml` of the bag directory `uri` from its files, as `ros2 bag reindex`
#: does, so a bag whose recording was interrupted opens normally.
pub fn reindex_bag(uri: str) -> BagMetadata {
    var names: list[str] = []
    for p in Path(uri).list() {
        if p.name().ends_with(".mcap") { names.push(p.name()) }
    }
    names = sorted(names)
    if names.len() == 0 { throw BagError(f"{uri} holds no mcap files") }
    var readers: list[McapReader] = []
    for name in names {
        let r = reindex(Path(uri).join(name).to_str())
        readers.push(r)
    }
    var custom: dict[str, str] = {}
    var distro = "jazzy"
    let meta_path = Path(uri).join("metadata.yaml")
    if meta_path.is_file() {
        try {
            let old = BagMetadata.from_yaml(meta_path.read_text())
            custom = old.custom_data
            distro = old.ros_distro
        } catch _e: ValueError {
            custom = {}
        }
    }
    let m = build_metadata(readers, names, custom, distro)
    for r in readers { r.close() }
    write_file(meta_path.to_str(), m.to_yaml())
    return m
}
