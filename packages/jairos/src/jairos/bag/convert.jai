#: `ros2 bag convert`: merge, split and filter bags by topic, with the output options in rosbag2's YAML (`output_bags:`).
#: A message goes to every output whose filter (`all_topics`, `topics`, `topic_types`, `regex`, excludes) accepts its topic.
from std.io import Path
from std.re import Regex
from jaiyaml import safe_load
from jairos.bag.bag import BagWriter, BagReader, BagError, BagMessage, BagMessages
from jairos.bag.meta import BagMetadata
from jairos.bag.codec import normalize

#: One output bag and the topics it takes.
pub class OutputSpec {
    pub var uri: str
    pub var storage_id: str
    pub var max_bag_size: int
    pub var max_bag_duration: int
    pub var all_topics: bool
    pub var topics: list[str]
    pub var topic_types: list[str]
    pub var regex: str
    pub var exclude_regex: str
    pub var exclude_topics: list[str]
    pub var exclude_topic_types: list[str]
    pub var compression: str
    pub var level: int
    pub var chunk_size: int

    fn init(
        self,
        uri: str,
        all_topics: bool = false,
        topics: list[str] = [],
        topic_types: list[str] = [],
        regex: str = "",
        exclude_regex: str = "",
        exclude_topics: list[str] = [],
        exclude_topic_types: list[str] = [],
        max_bag_size: int = 0,
        max_bag_duration: int = 0,
        compression: str = "",
        level: int = 3,
        chunk_size: int = 4194304,
        storage_id: str = "mcap"
    ) {
        self.uri = uri
        self.storage_id = storage_id
        self.all_topics = all_topics
        self.topics = topics
        self.topic_types = topic_types
        self.regex = regex
        self.exclude_regex = exclude_regex
        self.exclude_topics = exclude_topics
        self.exclude_topic_types = exclude_topic_types
        self.max_bag_size = max_bag_size
        self.max_bag_duration = max_bag_duration
        self.compression = compression
        self.level = level
        self.chunk_size = chunk_size
    }

    #: Whether this output records `topic` of `type_name`: excludes win, then `all_topics`, then the explicit lists.
    pub fn accepts(self, topic: str, type_name: str) -> bool {
        if self.exclude_topics.contains(topic) or self.exclude_topic_types.contains(type_name) {
            return false
        }
        if not self.exclude_regex.is_empty() and Regex.compile(self.exclude_regex).is_match(topic) {
            return false
        }
        if self.all_topics { return true }
        if self.topics.contains(topic) or self.topic_types.contains(type_name) { return true }
        return not self.regex.is_empty() and Regex.compile(self.regex).is_match(topic)
    }
}

fn _list(data: any, ...keys: str) -> list[str] {
    for key in keys {
        if data.has(key) and data[key] is not null { return data[key].map(|v| str(v)) }
    }
    return []
}

fn _first(data: any, fallback: any, ...keys: str) -> any {
    for key in keys {
        if data.has(key) and data[key] is not null { return data[key] }
    }
    return fallback
}

fn _storage_config(path: str) -> dict[str, any] {
    if path.is_empty() { return {} }
    return safe_load(Path(path).read_text()) ?? {}
}

#: The outputs a rosbag2 convert YAML describes (the text of the `-o` file). A `storage_config_uri` file may set
#: MCAP `chunkSize` and `compression` (`None`, `Lz4` or `Zstd`); `storage_preset_profile` `zstd_fast` and `zstd_small`
#: select zstd chunks.
pub fn parse_output_options(text: str) -> list[OutputSpec] {
    let root = safe_load(text)
    if root is null or not root.has("output_bags") {
        throw BagError("convert options need an output_bags list")
    }
    var specs: list[OutputSpec] = []
    for entry in root["output_bags"] {
        if not entry.has("uri") { throw BagError("every output bag needs a uri") }
        let spec = OutputSpec(str(entry["uri"]))
        spec.storage_id = str(_first(entry, "mcap", "storage_id"))
        spec.max_bag_size = int(_first(entry, 0, "max_bagfile_size", "max_bag_size"))
        spec.max_bag_duration = int(_first(entry, 0, "max_bagfile_duration", "max_bag_duration")) *
            1000000000
        spec.all_topics = _first(entry, false, "all_topics", "all") == true
        spec.topics = _list(entry, "topics")
        spec.topic_types = _list(entry, "topic_types")
        spec.regex = str(_first(entry, "", "regex"))
        spec.exclude_regex = str(_first(entry, "", "exclude_regex"))
        spec.exclude_topics = _list(entry, "exclude_topics")
        spec.exclude_topic_types = _list(entry, "exclude_topic_types")
        let preset = str(_first(entry, "", "storage_preset_profile"))
        if preset == "zstd_fast" or preset == "zstd_small" {
            spec.compression = "zstd"
            spec.level = if preset == "zstd_fast" { 1 } else { 19 }
        }
        let config = _storage_config(str(_first(entry, "", "storage_config_uri")))
        if config.has("chunkSize") { spec.chunk_size = int(config["chunkSize"]) }
        if config.has("compression") { spec.compression = normalize(str(config["compression"])) }
        specs.push(spec)
    }
    return specs
}

#: Merge `inputs` (bag directories, in time order) into every output in `outputs`. Returns each output's metadata.
pub fn convert(inputs: list[str], outputs: list[OutputSpec]) -> list[BagMetadata] {
    for spec in outputs {
        if spec.storage_id != "mcap" {
            throw BagError(f"output storage {spec.storage_id} is not supported; use mcap")
        }
    }
    var readers: list[BagReader] = []
    for uri in inputs { readers.push(BagReader(uri)) }
    var writers: list[BagWriter] = []
    for spec in outputs {
        writers.push(
            BagWriter(
                spec.uri,
                max_bag_size: spec.max_bag_size,
                max_bag_duration: spec.max_bag_duration,
                compression: spec.compression,
                level: spec.level,
                chunk_size: spec.chunk_size
            )
        )
    }
    var types: dict[str, str] = {}
    for r in readers {
        for t in r.topics() {
            if types.has(t.name) and types[t.name] != t.type_name {
                throw BagError(
                    f"topic {t.name} has type {types[t.name]} in one input and {t.type_name} in another"
                )
            }
            types[t.name] = t.type_name
            for (i, spec) in outputs.enumerate() {
                if spec.accepts(t.name, t.type_name) {
                    let schema = r.schema_for(t.name)
                    writers[i].create_topic(
                        t.name,
                        t.type_name,
                        t.qos,
                        t.serialization_format,
                        schema
                    )
                }
            }
        }
    }
    var merged: list[BagMessages] = []
    for r in readers { merged.push(r.messages()) }
    var heads: list[BagMessage?] = merged.map(|m| m.next())
    loop {
        var best = -1
        for i in 0..heads.len() {
            let h = heads[i]
            if h is null { continue }
            if best < 0 or h.log_time < heads[best].log_time { best = i }
        }
        if best < 0 { break }
        let m = heads[best]
        heads[best] = merged[best].next()
        for (i, spec) in outputs.enumerate() {
            if spec.accepts(m.topic, m.type_name) {
                writers[i].write(m.topic, m.log_time, m.data, m.publish_time, m.sequence)
            }
        }
    }
    var results: list[BagMetadata] = []
    for w in writers { results.push(w.close()) }
    for r in readers { r.close() }
    return results
}
