#: `jros bag`: record, play, info, convert, reindex and list over `jairos.bag` (MCAP bags in the
#: rosbag2 layout), with `ros2 bag`'s main options.
from std.io import Path, read_file
from std.time import monotonic_ns
from .args import Parser, dispatch, eprint, discovery, expand

fn _bag() -> any { return __prim__.import_module("jairos.bag") }

fn _log(node: str, text: str) -> void {
    let ns = __prim__.time_wall()
    let m = __prim__.import_module("jairos.cli.live")
    m.emit(
        f"[INFO] [{ns // 1_000_000_000}.{str(ns % 1_000_000_000).pad_left(9, "0")}] [{node}]: {text}"
    )
}

fn cmd_info(args: list[str]) -> int {
    let p = Parser("jros bag info", "Print information about a bag to the screen")
    p.value(
        "-s --storage",
        "storage",
        help: "Storage implementation of bag. By default attempts to detect automatically - use this argument to override."
    )
    p.flag("-t --topic-name", "names", help: "Only display topic names.")
    p.flag(
        "-v --verbose",
        "verbose",
        help: "Display request/response information for services and the size contribution of each topic"
    )
    p.value(
        "--sort",
        "sort",
        "name",
        help: "Configuration for sorting the topics (name, type, count)"
    )
    p.positional("bag_path", help: "Bag to open")
    let a = p.parse(args)
    if a == null { return p.status }
    let bag = _bag()
    let reader = bag.BagReader(a["bag_path"])
    print(bag.info(reader, a["verbose"], a["names"], a["sort"]))
    reader.close()
    return 0
}

fn cmd_reindex(args: list[str]) -> int {
    let p = Parser("jros bag reindex", "Reconstruct metadata file for a bag")
    p.value("-s --storage", "storage", help: "Storage implementation of bag (mcap)")
    p.positional("bag_path", help: "Bag to reindex")
    let a = p.parse(args)
    if a == null { return p.status }
    let meta = _bag().reindex_bag(a["bag_path"])
    print(f"Reindexed {a["bag_path"]}: {meta.message_count} messages in {meta.files.len()} file(s)")
    return 0
}

fn cmd_convert(args: list[str]) -> int {
    let p = Parser(
        "jros bag convert",
        "Given an input bag, write out a new bag with different settings"
    )
    p.append(
        "-i --input",
        "inputs",
        help: "URI (and optional storage id) of an input bag; may be given more than once",
        metavar: "uri [storage_id]"
    )
    p.value(
        "-o --output-options",
        "output",
        help: "YAML file with options for output bags. Must have one top-level key \"output_bags\", which contains a sequence of StorageOptions/RecordOptions objects."
    )
    let a = p.parse(args)
    if a == null { return p.status }
    if a["inputs"].len() == 0 or a["output"] == null {
        p.error("the following arguments are required: -i/--input, -o/--output-options")
        return 2
    }
    let bag = _bag()
    let specs = bag.parse_output_options(read_file(a["output"]))
    let metas = bag.convert(a["inputs"], specs)
    for (i, m) in metas.enumerate() { print(f"Wrote {specs[i].uri}: {m.message_count} messages") }
    return 0
}

fn cmd_list(args: list[str]) -> int {
    let p = Parser("jros bag list", "Print information about available plugins to the screen")
    p.flag("-v --verbose", "verbose", help: "List out additional information about each plugin")
    p.positional(
        "plugin_type",
        help: "Plugin type to list (storage, converter, compressor, decompressor)"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let kind: str = a["plugin_type"]
    if kind == "storage" {
        print("mcap")
    } elif kind == "converter" {
        print("cdr")
    } elif kind == "compressor" or kind == "decompressor" {
        for c in _bag().available() { if not c.is_empty() { print(c) } }
    } else {
        p.error(
            f"argument plugin_type: invalid choice: '{kind}' (choose from 'storage', 'converter', 'compressor', 'decompressor')"
        )
        return 2
    }
    return 0
}

fn _profile_from_registry(q: dict[str, any]) -> any {
    let bag = _bag()
    let p = bag.QosProfile()
    p.history = if int(q["history"]) == 2 { "keep_all" } else { "keep_last" }
    p.depth = int(q["depth"])
    p.reliability = if int(q["reliability"]) == 2 { "best_effort" } else { "reliable" }
    p.durability = if int(q["durability"]) == 1 { "transient_local" } else { "volatile" }
    return p
}

fn _qos_from_profile(p: any, fallback: any) -> any {
    let qm = __prim__.import_module("jairos.qos")
    var q = fallback
    if p.history == "keep_all" { q = q.replace(history: qm.History.KEEP_ALL) }
    if p.history == "keep_last" and p.depth > 0 {
        q = q.replace(history: qm.History.KEEP_LAST, depth: p.depth)
    }
    if p.reliability == "best_effort" { q = q.replace(reliability: qm.Reliability.BEST_EFFORT) }
    if p.reliability == "reliable" { q = q.replace(reliability: qm.Reliability.RELIABLE) }
    if p.durability == "transient_local" {
        q = q.replace(durability: qm.Durability.TRANSIENT_LOCAL)
    }
    if p.durability == "volatile" { q = q.replace(durability: qm.Durability.VOLATILE) }
    return q
}

fn _overrides(path: str?) -> dict[str, any] {
    var out: dict[str, any] = {}
    if path == null { return out }
    let tree = __prim__.import_module("jairos.yaml").parse_yaml(read_file(path), path)
    if tree == null { return out }
    for (topic, data) in tree.items() { out[str(topic)] = _bag().QosProfile.from_dict(data) }
    return out
}

fn _default_output() -> str {
    let now = __prim__.time_wall() // 1_000_000_000
    return "rosbag2_" + __prim__.time_format(now, "%Y_%m_%d-%H_%M_%S", false)
}

fn _matches(rx: any, text: str) -> bool { return rx != null and rx.find(text) != null }

fn cmd_record(args: list[str]) -> int {
    let p = Parser("jros bag record", "Record ROS data to a bag")
    p.positional("topics", many: true, help: "List of topics to record")
    p.flag("-a --all", "all", help: "Record all topics and services (Exclude hidden topic)")
    p.flag("--all-topics", "all_topics", help: "Record all topics (Exclude hidden topic)")
    p.flag(
        "--all-services",
        "all_services",
        help: "Record all services via service event topics (needs service introspection)"
    )
    p.value(
        "-e --regex",
        "regex",
        help: "Record only topics and services containing provided regular expression"
    )
    p.value(
        "-x --exclude-regex",
        "exclude_regex",
        help: "Exclude topics and services containing provided regular expression"
    )
    p.many(
        "--exclude-topics",
        "exclude_topics",
        help: "List of topics not being recorded",
        metavar: "EXCLUDE_TOPICS"
    )
    p.many(
        "--topic-types",
        "topic_types",
        help: "List of topic types to record",
        metavar: "TOPIC_TYPES"
    )
    p.many(
        "--exclude-topic-types",
        "exclude_types",
        help: "List of topic types not being recorded",
        metavar: "EXCLUDE_TOPIC_TYPES"
    )
    p.flag("--include-hidden-topics", "hidden", help: "Include hidden topics")
    p.flag(
        "--include-unpublished-topics",
        "unpublished",
        help: "Include topics that have subscriptions but no publisher"
    )
    p.value(
        "-o --output",
        "output",
        help: "Destination of the bagfile to create, defaults to a timestamped folder in the current directory"
    )
    p.value(
        "-s --storage",
        "storage",
        "mcap",
        help: "Storage identifier to be used, defaults to 'mcap'"
    )
    p.value(
        "-f --serialization-format",
        "format",
        "cdr",
        help: "The rmw serialization format in which the messages are saved"
    )
    p.flag(
        "--no-discovery",
        "no_discovery",
        help: "Disables topic auto discovery during recording: only topics present at startup will be recorded"
    )
    p.value(
        "-p --polling-interval",
        "polling",
        "100",
        help: "Time in ms to wait between querying available topics for recording"
    )
    p.value(
        "-b --max-bag-size",
        "max_size",
        "0",
        help: "Maximum size in bytes before the bagfile will be split. Default: 0, recording written in single bagfile and splitting is disabled"
    )
    p.value(
        "-d --max-bag-duration",
        "max_duration",
        "0",
        help: "Maximum duration in seconds before the bagfile will be split. Default: 0, recording written in single bagfile and splitting is disabled"
    )
    p.value(
        "--max-cache-size",
        "cache",
        help: "Maximum size (in bytes) of messages to hold in each buffer (accepted; jaiROS writes chunks directly)"
    )
    p.value(
        "--compression-mode",
        "compression_mode",
        "none",
        help: "Choose mode of compression for the storage (none, file, message); jaiROS compresses MCAP chunks"
    )
    p.value(
        "--compression-format",
        "compression_format",
        "",
        help: "Choose the compression format/algorithm (zstd, lz4)"
    )
    p.value(
        "--storage-preset-profile",
        "preset",
        help: "Select a configuration preset for storage (none, fastwrite, zstd_fast, zstd_small)"
    )
    p.value(
        "--qos-profile-overrides-path",
        "qos_path",
        help: "Path to a yaml file defining overrides of the QoS profile for specific topics"
    )
    p.value("--node-name", "node_name", "rosbag2_recorder", help: "Specify the recorder node name")
    p.append(
        "--custom-data",
        "custom",
        help: "Store the custom data in metadata.yaml under rosbag2_bagfile_information/custom_data, as key=value"
    )
    p.flag(
        "--start-paused",
        "start_paused",
        help: "Start the recorder in a paused state (accepted; jaiROS records at once)"
    )
    p.flag(
        "--use-sim-time",
        "use_sim_time",
        help: "Use simulation time for message timestamps by subscribing to the /clock topic"
    )
    p.value(
        "--duration",
        "duration",
        help: "jaiROS: stop recording and close the bag after this many seconds"
    )
    p.value(
        "--max-messages",
        "max_messages",
        help: "jaiROS: stop recording and close the bag after this many messages"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    if a["storage"] != "mcap" {
        eprint(
            f"jros bag record: storage '{a["storage"]}' is not available; jaiROS writes mcap bags"
        )
        return 1
    }
    let explicit: list[str] = a["topics"].map(|t| expand(t))
    let everything = a["all"] or a["all_topics"]
    if explicit.len() == 0 and not everything and a["regex"] == null and a["topic_types"].len() == 0 {
        p.error(
            "Need to specify at least one option out of topics, --all, --all-topics, --regex or --topic-types"
        )
        return 2
    }
    let re = __prim__.import_module("std.re")
    let rx = if a["regex"] != null { re.Regex(a["regex"]) } else { null }
    let xrx = if a["exclude_regex"] != null { re.Regex(a["exclude_regex"]) } else { null }
    var compression = ""
    var level = 3
    if a["compression_format"] != "" or a["compression_mode"] != "none" {
        compression = if a["compression_format"] == "" { "zstd" } else { a["compression_format"] }
    }
    if a["preset"] == "zstd_fast" {
        compression = "zstd"
        level = 1
    } elif a["preset"] == "zstd_small" {
        compression = "zstd"
        level = 19
    }
    var custom: dict[str, str] = {}
    for kv in a["custom"] {
        let eq = kv.find("=")
        if eq > 0 { custom[kv.slice(0, eq)] = kv.slice(eq + 1, kv.len()) }
    }
    let bag = _bag()
    let uri: str = a["output"] ?? _default_output()
    let writer = bag.BagWriter(
        uri,
        max_bag_size: a["max_size"].to_int() ?? 0,
        max_bag_duration: (a["max_duration"].to_int() ?? 0) * 1_000_000_000,
        compression: compression,
        level: level,
        custom_data: custom
    )
    let overrides = _overrides(a["qos_path"])
    let live_mod = __prim__.import_module("jairos.cli.live")
    let qm = __prim__.import_module("jairos.qos")
    let mf = __prim__.import_module("jairos.cli.msgfmt")
    let node_name: str = a["node_name"]
    let live = live_mod.Live(node_name)
    let names = __prim__.import_module("jairos.names")
    var subscribed: dict[str, bool] = {}
    var count = 0
    let limit = if a["max_messages"] != null { a["max_messages"].to_int() ?? 0 } else { 0 }
    let stop_at = if a["duration"] != null {
        monotonic_ns() + int((a["duration"].to_float() ?? 0.0) * 1e9)
    } else {
        -1
    }
    let wanted = fn(topic: str, type_name: str) -> bool {
        if not a["hidden"] and names.is_hidden(topic) and not explicit.contains(topic) {
            return false
        }
        if a["exclude_topics"].map(|t| expand(t)).contains(topic) {
            return false
        }
        if a["exclude_types"].contains(type_name) {
            return false
        }
        if _matches(xrx, topic) {
            return false
        }
        if explicit.contains(topic) or everything {
            return true
        }
        if a["topic_types"].contains(type_name) {
            return true
        }
        return _matches(rx, topic)
    }
    let discover = fn() -> void {
        let g = live.view()
        for (topic, types) in g.topics(true) {
            if subscribed.has(topic) or types.len() == 0 {
                continue
            }
            let type_name = types[0]
            if not wanted(topic, type_name) {
                continue
            }
            let pubs = g.on_topic(topic, "pub")
            if pubs.len() == 0 and not a["unpublished"] and not explicit.contains(topic) {
                continue
            }
            var cls: any = null
            try {
                cls = mf.resolve(type_name, ["msg"])
            } catch _e: Error {
                eprint(f"[WARN] [{node_name}]: Topic '{topic}' has type {type_name}, which jaiROS does not know; it is not recorded")
                subscribed[topic] = true
                continue
            }
            let offered = pubs.map(|e| _profile_from_registry(e["qos"]))
            writer.create_topic(topic, type_name, offered, a["format"])
            let reliable = pubs.len() > 0 and pubs.all(|e| int(e["qos"]["reliability"]) != 2)
            let latched = pubs.len() > 0 and pubs.all(|e| int(e["qos"]["durability"]) == 1)
            var q = qm.QoS(100, reliability: if reliable {
                qm.Reliability.RELIABLE
            } else {
                qm.Reliability.BEST_EFFORT
            }, durability: if latched {
                qm.Durability.TRANSIENT_LOCAL
            } else {
                qm.Durability.VOLATILE
            })
            let o = overrides.get(topic)
            if o != null {
                q = _qos_from_profile(o, q)
            }
            if q.history == qm.History.KEEP_ALL {
                q = q.replace(history: qm.History.KEEP_LAST, depth: 1000)
            }
            live.node.subscribe(cls, topic, fn(m: any, info: any) -> void {
                if limit > 0 and count >= limit {
                    return
                }
                writer.write(topic, __prim__.time_wall(), m.data, info.source_timestamp)
                count += 1
            }, qos: q, raw: true, with_info: true)
            subscribed[topic] = true
            _log(node_name, f"Subscribed to topic '{topic}'")
        }
    }
    try {
        discover()
        _log(node_name, "Recording...")
        let poll_ns = (a["polling"].to_int() ?? 100) * 1_000_000
        var next_poll = monotonic_ns() + poll_ns
        var next_flush = monotonic_ns() + 1_000_000_000
        loop {
            live.spin_for(0.01)
            let now = monotonic_ns()
            if limit > 0 and count >= limit { break }
            if stop_at >= 0 and now >= stop_at { break }
            if not a["no_discovery"] and now >= next_poll {
                discover()
                next_poll = now + poll_ns
            }
            if now >= next_flush {
                writer.flush()
                next_flush = now + 1_000_000_000
            }
        }
    } finally {
        live.close()
        writer.close()
    }
    _log(node_name, "Recording stopped")
    return 0
}

fn cmd_play(args: list[str]) -> int {
    let p = Parser("jros bag play", "Play back ROS data from a bag")
    p.positional("bag_path", help: "Bag to open")
    p.value("-s --storage", "storage", help: "Storage implementation of bag (mcap)")
    p.value(
        "--read-ahead-queue-size",
        "queue",
        help: "size of message queue rosbag tries to hold in memory (accepted; jaiROS reads chunks on demand)"
    )
    p.value(
        "-r --rate",
        "rate",
        "1.0",
        help: "rate at which to play back messages. Valid range > 0.0."
    )
    p.many(
        "--topics",
        "topics",
        help: "topics to replay, separated by space. If none specified, all topics will be replayed.",
        metavar: "TOPICS"
    )
    p.value("-e --regex", "regex", help: "filter topics by regular expression to replay")
    p.value(
        "-x --exclude-regex",
        "exclude_regex",
        help: "regular expressions to exclude topics from replay"
    )
    p.many(
        "--exclude-topics",
        "exclude_topics",
        help: "topics not to be replayed",
        metavar: "EXCLUDE_TOPICS"
    )
    p.value(
        "--qos-profile-overrides-path",
        "qos_path",
        help: "Path to a yaml file defining overrides of the QoS profile for specific topics"
    )
    p.flag(
        "-l --loop",
        "loop",
        help: "enables loop playback when playing a bagfile: it starts back at the beginning on reaching the end and plays indefinitely."
    )
    p.many(
        "-m --remap",
        "remap",
        help: "list of topics to be remapped: in the form \"old_topic1:=new_topic1 old_topic2:=new_topic2 etc.\"",
        metavar: "REMAP"
    )
    p.value(
        "--clock",
        "clock",
        help: "Publish to /clock at a specific frequency in Hz, to act as a ROS Time Source"
    )
    p.value(
        "-d --delay",
        "delay",
        "0",
        help: "Sleep duration before play (each loop), in seconds. Negative durations invalid."
    )
    p.value("--playback-duration", "playback_duration", help: "Playback duration, in seconds")
    p.value(
        "--playback-until-sec",
        "until_sec",
        help: "Playback until timestamp, expressed in seconds since epoch"
    )
    p.value(
        "--playback-until-nsec",
        "until_nsec",
        help: "Playback until timestamp, expressed in nanoseconds since epoch"
    )
    p.flag(
        "--disable-keyboard-controls",
        "no_keys",
        help: "disables keyboard controls for playback (jaiROS has none)"
    )
    p.flag(
        "-p --start-paused",
        "start_paused",
        help: "Start the playback player in a paused state (jaiROS: not supported without keyboard controls)"
    )
    p.value(
        "--start-offset",
        "start_offset",
        "0",
        help: "Start the playback player this many seconds into the bag file"
    )
    p.flag(
        "--wait-for-all-acked",
        "acked",
        help: "Wait until all published messages are acknowledged by all subscribers (accepted)"
    )
    p.flag(
        "--disable-loan-message",
        "no_loan",
        help: "Disable to publish as loaned message (accepted)"
    )
    p.value("--node-name", "node_name", "rosbag2_player", help: "Specify the player node name")
    let a = p.parse(args)
    if a == null { return p.status }
    let bag = _bag()
    let reader = bag.BagReader(a["bag_path"])
    let re = __prim__.import_module("std.re")
    let rx = if a["regex"] != null { re.Regex(a["regex"]) } else { null }
    let xrx = if a["exclude_regex"] != null { re.Regex(a["exclude_regex"]) } else { null }
    let only: list[str] = a["topics"].map(|t| expand(t))
    let excluded: list[str] = a["exclude_topics"].map(|t| expand(t))
    var chosen: list[str] = []
    for t in reader.topics() {
        if only.len() > 0 and not only.contains(t.name) { continue }
        if rx != null and not _matches(rx, t.name) { continue }
        if excluded.contains(t.name) or _matches(xrx, t.name) { continue }
        chosen.push(t.name)
    }
    var remaps: dict[str, str] = {}
    for r in a["remap"] {
        let at = r.find(":=")
        if at > 0 { remaps[expand(r.slice(0, at))] = expand(r.slice(at + 2, r.len())) }
    }
    let overrides = _overrides(a["qos_path"])
    let rate = a["rate"].to_float() ?? 1.0
    let clock_hz = if a["clock"] != null { a["clock"].to_float() ?? 0.0 } else { 0.0 }
    let duration = if a["playback_duration"] != null {
        int((a["playback_duration"].to_float() ?? 0.0) * 1e9)
    } else {
        -1
    }
    var until = -1
    if a["until_sec"] != null { until = int((a["until_sec"].to_float() ?? 0.0) * 1e9) }
    if a["until_nsec"] != null { until = a["until_nsec"].to_int() ?? -1 }
    let offset = int((a["start_offset"].to_float() ?? 0.0) * 1e9)
    let delay = a["delay"].to_float() ?? 0.0
    let live_mod = __prim__.import_module("jairos.cli.live")
    let qm = __prim__.import_module("jairos.qos")
    let mf = __prim__.import_module("jairos.cli.msgfmt")
    let live = live_mod.Live(a["node_name"])
    try {
        var pubs: dict[str, any] = {}
        var classes: dict[str, any] = {}
        for t in reader.topics() {
            if not chosen.contains(t.name) { continue }
            let cls = mf.resolve(t.type_name, ["msg"])
            var q = qm.QoS(10)
            if t.qos.len() > 0 { q = _qos_from_profile(t.qos[0], q) }
            if q.history == qm.History.KEEP_ALL {
                q = q.replace(history: qm.History.KEEP_LAST, depth: 1000)
            }
            let o = overrides.get(t.name)
            if o != null { q = _qos_from_profile(o, q) }
            pubs[t.name] = live.node.publisher(cls, remaps.get(t.name) ?? t.name, qos: q)
            classes[t.name] = cls
        }
        let clock_pub = if clock_hz > 0.0 {
            live.node.publisher(__prim__.import_module("jairos.msg.rosgraph_msgs").Clock, "/clock", qos: qm.QoS.clock())
        } else {
            null
        }
        loop {
            if delay > 0.0 { live.spin_for(delay) }
            let player = bag.Player(reader, chosen, rate, offset, false, clock_hz, duration, until)
            player.run(fn(event: any) -> void {
                if event.kind == "clock" {
                    if clock_pub != null {
                        clock_pub.publish(event.clock_message())
                    }
                    return
                }
                let m = event.message
                let pub_ = pubs.get(m.topic)
                if pub_ != null {
                    pub_.publish(classes[m.topic].from_cdr(m.data))
                }
            }, || monotonic_ns(), fn(ns: int) -> void {
                live.spin_for(min(ns, 10_000_000) / 1e9)
            })
            if not a["loop"] { break }
        }
        live.spin_for(0.1)
    } finally {
        live.close()
        reader.close()
    }
    return 0
}

#: `jros bag <verb> ...`; returns the exit code.
pub fn main_bag(args: list[str]) -> int {
    let table: dict[str, any] = {
        "convert": cmd_convert,
        "info": cmd_info,
        "list": cmd_list,
        "play": cmd_play,
        "record": cmd_record,
        "reindex": cmd_reindex,
    }
    let help: dict[str, str] = {
        "convert": "Given an input bag, write out a new bag with different settings",
        "info": "Print information about a bag to the screen",
        "list": "Print information about available plugins to the screen",
        "play": "Play back ROS data from a bag",
        "record": "Record ROS data to a bag",
        "reindex": "Reconstruct metadata file for a bag",
    }
    return dispatch("jros bag", args, table, help)
}
