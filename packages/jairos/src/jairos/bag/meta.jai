#: rosbag2 `metadata.yaml` (version 9) and the QoS profile YAML recorded with each topic.
from jaiyaml import safe_load

#: `metadata.yaml` version this library writes, as ROS 2 Jazzy does.
pub let METADATA_VERSION = 9
#: The `sec` and `nsec` rosbag2 writes for an infinite duration.
pub let INFINITE_SEC = 9223372036
#: See `INFINITE_SEC`.
pub let INFINITE_NSEC = 854775807

#: One QoS profile as rosbag2 records it. Enumerations are the lowercase strings `ros2 bag` writes
#: (`reliable`, `best_effort`, `volatile`, `transient_local`, `keep_last`, `keep_all`, `unknown`, ...).
pub class QosProfile {
    pub var history: str
    pub var depth: int
    pub var reliability: str
    pub var durability: str
    pub var deadline_sec: int
    pub var deadline_nsec: int
    pub var lifespan_sec: int
    pub var lifespan_nsec: int
    pub var liveliness: str
    pub var lease_sec: int
    pub var lease_nsec: int
    pub var avoid_ros_namespace_conventions: bool

    fn init(
        self,
        history: str = "unknown",
        depth: int = 0,
        reliability: str = "reliable",
        durability: str = "volatile",
        deadline_sec: int = INFINITE_SEC,
        deadline_nsec: int = INFINITE_NSEC,
        lifespan_sec: int = INFINITE_SEC,
        lifespan_nsec: int = INFINITE_NSEC,
        liveliness: str = "automatic",
        lease_sec: int = INFINITE_SEC,
        lease_nsec: int = INFINITE_NSEC,
        avoid_ros_namespace_conventions: bool = false
    ) {
        self.history = history
        self.depth = depth
        self.reliability = reliability
        self.durability = durability
        self.deadline_sec = deadline_sec
        self.deadline_nsec = deadline_nsec
        self.lifespan_sec = lifespan_sec
        self.lifespan_nsec = lifespan_nsec
        self.liveliness = liveliness
        self.lease_sec = lease_sec
        self.lease_nsec = lease_nsec
        self.avoid_ros_namespace_conventions = avoid_ros_namespace_conventions
    }

    #: The profile read from the mapping `data` of a rosbag2 YAML document; absent keys keep their defaults.
    pub static fn from_dict(data: any) -> QosProfile {
        let q = QosProfile()
        q.history = _text(data, "history", q.history)
        q.depth = _int(data, "depth", q.depth)
        q.reliability = _text(data, "reliability", q.reliability)
        q.durability = _text(data, "durability", q.durability)
        q.liveliness = _text(data, "liveliness", q.liveliness)
        let deadline = _sub(data, "deadline")
        q.deadline_sec = _int(deadline, "sec", q.deadline_sec)
        q.deadline_nsec = _int(deadline, "nsec", q.deadline_nsec)
        let lifespan = _sub(data, "lifespan")
        q.lifespan_sec = _int(lifespan, "sec", q.lifespan_sec)
        q.lifespan_nsec = _int(lifespan, "nsec", q.lifespan_nsec)
        let lease = _sub(data, "liveliness_lease_duration")
        q.lease_sec = _int(lease, "sec", q.lease_sec)
        q.lease_nsec = _int(lease, "nsec", q.lease_nsec)
        if data.has("avoid_ros_namespace_conventions") {
            q.avoid_ros_namespace_conventions = data["avoid_ros_namespace_conventions"] == true
        }
        return q
    }

    #: The YAML lines of this profile as a list item indented by `indent` spaces.
    pub fn yaml_lines(self, indent: int) -> list[str] {
        let pad = " ".repeat(indent)
        let inner = pad + "  "
        let deep = inner + "  "
        return [
            f"{pad}- history: {self.history}",
            f"{inner}depth: {self.depth}",
            f"{inner}reliability: {self.reliability}",
            f"{inner}durability: {self.durability}",
            f"{inner}deadline:",
            f"{deep}sec: {self.deadline_sec}",
            f"{deep}nsec: {self.deadline_nsec}",
            f"{inner}lifespan:",
            f"{deep}sec: {self.lifespan_sec}",
            f"{deep}nsec: {self.lifespan_nsec}",
            f"{inner}liveliness: {self.liveliness}",
            f"{inner}liveliness_lease_duration:",
            f"{deep}sec: {self.lease_sec}",
            f"{deep}nsec: {self.lease_nsec}",
            f"{inner}avoid_ros_namespace_conventions: {if self.avoid_ros_namespace_conventions { "true" } else { "false" }}",
        ]
    }

    fn __eq__(self, other: any) -> bool {
        if not other is QosProfile { return false }
        return self.yaml_lines(0) == other.yaml_lines(0)
    }
}

fn _sub(data: any, key: str) -> any {
    if data is null or not data.has(key) or data[key] is null { return {} }
    return data[key]
}

fn _text(data: any, key: str, fallback: str) -> str {
    if data is null or not data.has(key) { return fallback }
    return str(data[key])
}

fn _int(data: any, key: str, fallback: int) -> int {
    if data is null or not data.has(key) { return fallback }
    return int(data[key])
}

#: The text of `offered_qos_profiles` for an MCAP channel: a YAML sequence with no trailing newline.
pub fn qos_to_yaml(profiles: list[QosProfile]) -> str {
    var lines: list[str] = []
    for p in profiles {
        for line in p.yaml_lines(0) { lines.push(line) }
    }
    return "\n".join(lines)
}

#: Read the text `qos_to_yaml` writes, or an empty list for empty text.
pub fn qos_from_yaml(text: str) -> list[QosProfile] {
    if text.strip().is_empty() { return [] }
    let data = safe_load(text)
    if data is null { return [] }
    return data.map(|d| QosProfile.from_dict(d))
}

#: One topic of a bag.
pub class TopicMeta {
    pub var name: str
    pub var type_name: str
    pub var serialization_format: str
    pub var qos: list[QosProfile]
    pub var type_description_hash: str
    pub var message_count: int

    fn init(
        self,
        name: str,
        type_name: str,
        serialization_format: str = "cdr",
        qos: list[QosProfile] = [],
        type_description_hash: str = "",
        message_count: int = 0
    ) {
        self.name = name
        self.type_name = type_name
        self.serialization_format = serialization_format
        self.qos = qos
        self.type_description_hash = type_description_hash
        self.message_count = message_count
    }
}

#: One storage file of a bag.
pub class FileMeta {
    pub var path: str
    pub var starting_time: int
    pub var duration: int
    pub var message_count: int

    fn init(self, path: str, starting_time: int, duration: int, message_count: int) {
        self.path = path
        self.starting_time = starting_time
        self.duration = duration
        self.message_count = message_count
    }
}

fn _scalar(text: str) -> str {
    if text.is_empty() { return "\"\"" }
    var plain = not "-.".contains(text[0])
    for ch in text.chars() {
        let ok = ch >= "a" and ch <= "z" or
            ch >= "A" and ch <= "Z" or
            ch >= "0" and ch <= "9" or
            "/_.-".contains(ch)
        if not ok { plain = false }
    }
    let reserved = text == "null" or
        text == "true" or
        text == "false" or
        text == "~" or
        text.to_int() is not null or
        text.to_float() is not null
    if plain and not reserved { return text }
    return "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n") + "\""
}

#: What `metadata.yaml` holds.
pub class BagMetadata {
    pub var version: int
    pub var storage_identifier: str
    pub var duration: int
    pub var starting_time: int
    pub var message_count: int
    pub var topics: list[TopicMeta]
    pub var compression_format: str
    pub var compression_mode: str
    pub var files: list[FileMeta]
    pub var custom_data: dict[str, str]
    pub var ros_distro: str

    fn init(
        self,
        storage_identifier: str = "mcap",
        ros_distro: str = "jazzy",
        custom_data: dict[str, str] = {}
    ) {
        self.version = METADATA_VERSION
        self.storage_identifier = storage_identifier
        self.duration = 0
        self.starting_time = 9223372036854775807
        self.message_count = 0
        self.topics = []
        self.compression_format = ""
        self.compression_mode = ""
        self.files = []
        self.custom_data = custom_data
        self.ros_distro = ros_distro
    }

    #: The topic called `name`, or null.
    pub fn topic(self, name: str) -> TopicMeta? {
        for t in self.topics {
            if t.name == name { return t }
        }
        return null
    }

    #: The end time in nanoseconds since the epoch.
    pub fn ending_time(self) -> int { return self.starting_time + self.duration }

    #: The document `ros2 bag` writes: block style, two space indent, `~` for empty custom data.
    pub fn to_yaml(self) -> str {
        var out: list[str] = []
        out.push("rosbag2_bagfile_information:")
        out.push(f"  version: {self.version}")
        out.push(f"  storage_identifier: {_scalar(self.storage_identifier)}")
        out.push("  duration:")
        out.push(f"    nanoseconds: {self.duration}")
        out.push("  starting_time:")
        out.push(f"    nanoseconds_since_epoch: {self.starting_time}")
        out.push(f"  message_count: {self.message_count}")
        if self.topics.len() == 0 {
            out.push("  topics_with_message_count:")
            out.push("    []")
        } else {
            out.push("  topics_with_message_count:")
            for t in self.topics {
                out.push("    - topic_metadata:")
                out.push(f"        name: {_scalar(t.name)}")
                out.push(f"        type: {_scalar(t.type_name)}")
                out.push(f"        serialization_format: {_scalar(t.serialization_format)}")
                if t.qos.len() == 0 {
                    out.push("        offered_qos_profiles: []")
                } else {
                    out.push("        offered_qos_profiles:")
                    for p in t.qos {
                        for line in p.yaml_lines(10) { out.push(line) }
                    }
                }
                out.push(f"        type_description_hash: {_scalar(t.type_description_hash)}")
                out.push(f"      message_count: {t.message_count}")
            }
        }
        out.push(f"  compression_format: {_scalar(self.compression_format)}")
        out.push(f"  compression_mode: {_scalar(self.compression_mode)}")
        out.push("  relative_file_paths:")
        for f in self.files { out.push(f"    - {_scalar(f.path)}") }
        out.push("  files:")
        for f in self.files {
            out.push(f"    - path: {_scalar(f.path)}")
            out.push("      starting_time:")
            out.push(f"        nanoseconds_since_epoch: {f.starting_time}")
            out.push("      duration:")
            out.push(f"        nanoseconds: {f.duration}")
            out.push(f"      message_count: {f.message_count}")
        }
        if self.custom_data.len() == 0 {
            out.push("  custom_data: ~")
        } else {
            out.push("  custom_data:")
            for key in sorted(self.custom_data.keys()) {
                out.push(f"    {_scalar(key)}: {_scalar(self.custom_data[key])}")
            }
        }
        out.push(f"  ros_distro: {_scalar(self.ros_distro)}")
        return "\n".join(out)
    }

    #: The same document without the `rosbag2_bagfile_information` wrapper, which is how rosbag2 embeds it in an MCAP
    #: `rosbag2` metadata record.
    pub fn to_embedded_yaml(self) -> str {
        let lines = self.to_yaml().split("\n")
        var out: list[str] = []
        for i in 1..lines.len() { out.push(lines[i].slice(2)) }
        return "\n".join(out)
    }

    #: Read `metadata.yaml` text of any rosbag2 version from 4 up.
    pub static fn from_yaml(text: str) -> BagMetadata {
        let root = safe_load(text)
        if root is null or not root.has("rosbag2_bagfile_information") {
            throw ValueError("not a rosbag2 metadata.yaml: no rosbag2_bagfile_information")
        }
        let info = root["rosbag2_bagfile_information"]
        let m = BagMetadata()
        m.version = _int(info, "version", 0)
        m.storage_identifier = _text(info, "storage_identifier", "mcap")
        m.duration = _int(_sub(info, "duration"), "nanoseconds", 0)
        m.starting_time = _int(_sub(info, "starting_time"), "nanoseconds_since_epoch", 0)
        m.message_count = _int(info, "message_count", 0)
        m.compression_format = _text(info, "compression_format", "")
        m.compression_mode = _text(info, "compression_mode", "")
        m.ros_distro = _text(info, "ros_distro", "")
        let topics = info.get("topics_with_message_count") ?? []
        for entry in topics {
            let tm = entry["topic_metadata"]
            var qos: list[QosProfile] = []
            let offered = tm.get("offered_qos_profiles") ?? ""
            if offered is str {
                qos = qos_from_yaml(offered)
            } else {
                qos = offered.map(|d| QosProfile.from_dict(d))
            }
            m.topics.push(
                TopicMeta(
                    str(tm["name"]),
                    str(tm["type"]),
                    _text(tm, "serialization_format", "cdr"),
                    qos,
                    _text(tm, "type_description_hash", ""),
                    _int(entry, "message_count", 0)
                )
            )
        }
        let files = info.get("files") ?? []
        for entry in files {
            m.files.push(
                FileMeta(
                    str(entry["path"]),
                    _int(_sub(entry, "starting_time"), "nanoseconds_since_epoch", 0),
                    _int(_sub(entry, "duration"), "nanoseconds", 0),
                    _int(entry, "message_count", 0)
                )
            )
        }
        if m.files.len() == 0 {
            for path in info.get("relative_file_paths") ?? [] {
                m.files.push(FileMeta(str(path), 0, 0, 0))
            }
        }
        let custom = info.get("custom_data")
        if custom is not null {
            for key in custom.keys() { m.custom_data[str(key)] = str(custom[key]) }
        }
        return m
    }
}
