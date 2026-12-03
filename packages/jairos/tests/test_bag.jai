#: Bag directories: the rosbag2 layout and `metadata.yaml`, splitting, `ros2 bag info` text, reindexing, QoS and schemas,
#: and bags recorded by real ROS 2 Jazzy (tests/fixtures) read back.
from std.io import Path, read_file, read_bytes, write_bytes
from std.os import temp_dir
from std.test import assert_eq, assert_true, assert_throws
from jairos.bag import BagWriter, BagReader, BagError, BagMetadata, QosProfile, info, reindex_bag, McapReader
from jairos.bag import ros2msg, ros2idl, qos_to_yaml, qos_from_yaml
from jairos.msg.std_msgs import String
from jairos.msg.geometry_msgs import Twist, Vector3

let _FIXTURES = "packages/jairos/tests/fixtures"
let _T0 = 1796316000000000000

fn _dir(name: str) -> str {
    let dir = Path(temp_dir()).join("jairos-test-bag").join(name)
    if dir.exists() { dir.remove(recursive: true) }
    dir.parent().mkdir(parents: true, exist_ok: true)
    return dir.to_str()
}

fn _record(
    uri: str,
    count: int,
    step: int = 100000000,
    compression: str = "",
    max_bag_size: int = 0,
    max_bag_duration: int = 0
) -> BagMetadata {
    let bag = BagWriter(
        uri,
        compression: compression,
        max_bag_size: max_bag_size,
        max_bag_duration: max_bag_duration,
        chunk_size: 400
    )
    bag.create_topic("/chatter", "std_msgs/msg/String")
    bag.create_topic(
        "/cmd_vel",
        "geometry_msgs/msg/Twist",
        [QosProfile(history: "keep_last", depth: 10)]
    )
    for i in 0..count {
        bag.write_message("/chatter", _T0 + i * step, String(f"hello {i}"))
        bag.write_message(
            "/cmd_vel",
            _T0 + i * step + 5,
            Twist(Vector3(float(i), 0.0, 0.0), Vector3(0.0, 0.0, 0.25))
        )
    }
    return bag.close()
}

fn test_layout_and_metadata() -> void {
    let uri = _dir("layout")
    let m = _record(uri, 20)
    assert_true(Path(uri).join("metadata.yaml").is_file())
    assert_true(Path(uri).join("layout_0.mcap").is_file())
    assert_eq(m.message_count, 40)
    assert_eq(m.starting_time, _T0)
    assert_eq(m.duration, 19 * 100000000 + 5)
    assert_eq(m.version, 9)
    assert_eq(m.storage_identifier, "mcap")
    let text = read_file(Path(uri).join("metadata.yaml").to_str())
    assert_true(
        text.starts_with("rosbag2_bagfile_information:\n  version: 9\n  storage_identifier: mcap\n")
    )
    assert_true(text.contains("  custom_data: ~\n  ros_distro: jazzy"))
    let back = BagMetadata.from_yaml(text)
    assert_eq(back.to_yaml(), text)
    assert_eq(back.topic("/cmd_vel").qos[0].history, "keep_last")
    assert_eq(back.topic("/cmd_vel").qos[0].depth, 10)
    assert_eq(back.topic("/cmd_vel").type_description_hash.slice(0, 7), "RIHS01_")
    assert_eq(back.topic("/chatter").message_count, 20)
    assert_eq(back.files[0].message_count, 40)
}

fn test_existing_directory_is_refused() -> void {
    let uri = _dir("exists")
    Path(uri).mkdir(parents: true)
    assert_throws(BagError, || BagWriter(uri))
}

fn test_read_back_decodes_messages() -> void {
    let uri = _dir("readback")
    _record(uri, 10, compression: "zstd")
    let bag = BagReader(uri)
    var i = 0
    for m in bag.messages(topics: ["/chatter"]) {
        assert_eq(m.topic, "/chatter")
        assert_eq(m.type_name, "std_msgs/msg/String")
        assert_eq(m.decode(), String(f"hello {i}"))
        assert_eq(m.log_time, _T0 + i * 100000000)
        i += 1
    }
    assert_eq(i, 10)
    var twists: list[any] = []
    for m in bag.messages(topics: ["/cmd_vel"], start: _T0 + 300000000, end: _T0 + 600000000) {
        twists.push(m.decode())
    }
    assert_eq(twists.len(), 3)
    assert_eq(twists[0].linear.x, 3.0)
    assert_eq(bag.messages().collect().len(), 20)
    bag.close()
}

fn test_split_by_size_keeps_every_message_in_order() -> void {
    let uri = _dir("bysize")
    let m = _record(uri, 60, max_bag_size: 3000)
    assert_true(m.files.len() >= 3)
    var total = 0
    for f in m.files {
        assert_true(Path(uri).join(f.path).is_file())
        total += f.message_count
    }
    assert_eq(total, 120)
    let bag = BagReader(uri)
    assert_eq(bag.readers.len(), m.files.len())
    var last = 0
    var n = 0
    for msg in bag.messages() {
        assert_true(msg.log_time >= last)
        last = msg.log_time
        n += 1
    }
    assert_eq(n, 120)
    bag.close()
}

fn test_split_by_duration() -> void {
    let uri = _dir("bytime")
    let m = _record(uri, 40, max_bag_duration: 1000000000)
    assert_eq(m.files.len(), 4)
    assert_eq(m.files[0].path, "bytime_0.mcap")
    for f in m.files { assert_true(f.duration < 1000000000, f.path) }
    let bag = BagReader(uri)
    assert_eq(bag.messages().collect().len(), 80)
    bag.close()
}

fn test_writer_split_is_explicit_too() -> void {
    let uri = _dir("manual")
    let bag = BagWriter(uri)
    bag.create_topic("/a", "std_msgs/msg/String")
    bag.write_message("/a", 10, String("x"))
    bag.split()
    bag.write_message("/a", 20, String("y"))
    let m = bag.close()
    assert_eq(m.files.len(), 2)
    assert_eq(m.files[1].path, "manual_1.mcap")
    assert_throws(BagError, || bag.write("/a", 30, bytes("z")))
}

fn test_writing_to_an_unknown_topic_fails() -> void {
    let uri = _dir("unknown")
    let bag = BagWriter(uri)
    assert_throws(BagError, || bag.write("/nope", 1, bytes("x")))
    bag.close()
}

fn test_custom_data_round_trips() -> void {
    let uri = _dir("custom")
    let bag = BagWriter(uri, custom_data: {"operator": "ada", "note": "run: 3"})
    bag.create_topic("/a", "std_msgs/msg/String")
    bag.close()
    let m = BagMetadata.from_yaml(read_file(Path(uri).join("metadata.yaml").to_str()))
    assert_eq(m.custom_data["operator"], "ada")
    assert_eq(m.custom_data["note"], "run: 3")
    assert_eq(m.message_count, 0)
}

fn test_qos_yaml_round_trips() -> void {
    let profiles = [
        QosProfile(
            history: "keep_last",
            depth: 5,
            reliability: "best_effort",
            durability: "transient_local"
        ),
    ]
    let text = qos_to_yaml(profiles)
    assert_true(
        text.starts_with(
            "- history: keep_last\n  depth: 5\n  reliability: best_effort\n  durability: transient_local\n  deadline:"
        )
    )
    assert_true(not text.ends_with("\n"))
    assert_eq(qos_from_yaml(text), profiles)
    assert_eq(qos_from_yaml(""), [])
}

fn test_info_text_matches_ros2_bag_info() -> void {
    let uri = _dir("info")
    _record(uri, 20)
    let bag = BagReader(uri)
    let text = info(bag)
    let lines = text.split("\n")
    assert_eq(lines[0], "")
    assert_true(lines[1].starts_with("Files:             info_0.mcap"))
    assert_true(lines[2].starts_with("Bag size:          "))
    assert_eq(lines[3], "Storage id:        mcap")
    assert_eq(lines[4], "ROS Distro:        jazzy")
    assert_eq(lines[5], "Duration:          1.900000005s")
    assert_true(lines[6].ends_with("(1796316000.000000000)"))
    assert_true(lines[7].ends_with("(1796316001.900000005)"))
    assert_eq(lines[8], "Messages:          40")
    assert_eq(
        lines[9],
        "Topic information: Topic: /chatter | Type: std_msgs/msg/String | Count: 20 | Serialization Format: cdr"
    )
    assert_eq(
        lines[10],
        "                   Topic: /cmd_vel | Type: geometry_msgs/msg/Twist | Count: 20 | Serialization Format: cdr"
    )
    assert_eq(lines[11], "Service:           0")
    assert_eq(lines[12], "Service information: ")
    assert_true(info(bag, verbose: true).contains("Size Contribution: "))
    assert_eq(info(bag, names_only: true), "/chatter\n/cmd_vel")
    bag.close()
}

fn _normalise_times(text: str) -> list[str] {
    var out: list[str] = []
    for line in text.strip().split("\n") {
        if line.starts_with("Start:") or line.starts_with("End:") {
            let at = line.find("(") ?? 0
            out.push(line.slice(0, 6) + line.slice(at))
        } else {
            out.push(line)
        }
    }
    return out
}

fn test_ros2_recorded_bags_read_and_print_like_ros2() -> void {
    for name in ["ros2_plain", "ros2_zstd", "ros2_lz4", "ros2_split"] {
        let bag = BagReader(f"{_FIXTURES}/{name}")
        let expected = read_file(f"{_FIXTURES}/{name}.info.txt")
        assert_eq(_normalise_times(info(bag)), _normalise_times(expected), name)
        var chatter = 0
        var twist = 0
        var last = 0
        for m in bag.messages() {
            assert_true(m.log_time >= last, name)
            last = m.log_time
            if m.topic == "/chatter" {
                assert_eq(m.decode(), String("hello"))
                chatter += 1
            } else {
                let t = m.decode()
                assert_eq(t.linear.x, 1.5)
                assert_eq(t.angular.z, 0.25)
                twist += 1
            }
        }
        assert_eq(chatter, bag.metadata.topic("/chatter").message_count, name)
        assert_eq(twist, bag.metadata.topic("/cmd_vel").message_count, name)
        assert_eq(bag.metadata.topic("/chatter").qos[0].reliability, "reliable")
        bag.close()
    }
}

fn test_metadata_yaml_of_ros2_round_trips_byte_for_byte() -> void {
    for name in ["ros2_plain", "ros2_zstd", "ros2_lz4", "ros2_split"] {
        let text = read_file(f"{_FIXTURES}/{name}/metadata.yaml")
        assert_eq(BagMetadata.from_yaml(text).to_yaml(), text, name)
    }
}

fn test_schemas_match_what_rosbag2_wrote() -> void {
    let bag = BagReader(f"{_FIXTURES}/ros2_plain")
    for topic in ["/chatter", "/cmd_vel"] {
        let schema = bag.schema_for(topic)
        assert_eq(schema.encoding, "ros2msg")
        assert_eq(ros2msg(schema.name), __prim__.str_decode(schema.data), topic)
    }
    let deep = BagReader(f"{_FIXTURES}/ros2_schemas")
    assert_eq(deep.topics().len(), 5)
    for t in deep.topics() {
        let schema = deep.schema_for(t.name)
        assert_eq(ros2msg(schema.name), __prim__.str_decode(schema.data), t.name)
    }
    assert_eq(deep.messages().next(), null)
    assert_eq(
        _normalise_times(info(deep)),
        _normalise_times(read_file(f"{_FIXTURES}/ros2_schemas.info.txt"))
    )
    deep.close()
    let idl = ros2idl("geometry_msgs/msg/Twist")
    assert_true(idl.contains("IDL: geometry_msgs/msg/Vector3"))
    assert_true(idl.contains("geometry_msgs::msg::Vector3 linear;"))
    bag.close()
}

fn test_a_jairos_bag_with_idl_schemas() -> void {
    let uri = _dir("idl")
    let bag = BagWriter(uri, schema_encoding: "ros2idl")
    bag.create_topic("/t", "geometry_msgs/msg/Twist")
    bag.write_message("/t", 5, Twist())
    bag.close()
    let r = BagReader(uri)
    assert_eq(r.schema_for("/t").encoding, "ros2idl")
    assert_eq(r.messages().next().decode(), Twist())
    r.close()
}

fn test_a_bag_without_metadata_yaml_is_described_from_its_files() -> void {
    let uri = _dir("nometa")
    _record(uri, 10)
    Path(uri).join("metadata.yaml").remove()
    let bag = BagReader(uri)
    assert_eq(bag.metadata.message_count, 20)
    assert_eq(bag.metadata.topic("/cmd_vel").qos[0].depth, 10)
    assert_eq(bag.metadata.topic("/chatter").type_name, "std_msgs/msg/String")
    bag.close()
}

fn test_reindex_bag_rebuilds_an_interrupted_recording() -> void {
    let uri = _dir("crashed")
    _record(uri, 30, max_bag_size: 2500)
    let names = BagMetadata.from_yaml(read_file(Path(uri).join("metadata.yaml").to_str())).files.map(
        |f| f.path
    )
    let last = Path(uri).join(names[names.len() - 1])
    let data = read_bytes(last.to_str())
    write_bytes(last.to_str(), data.slice(0, data.len() * 2 // 3))
    Path(uri).join("metadata.yaml").remove()
    let m = reindex_bag(uri)
    assert_true(m.message_count > 0 and m.message_count < 60)
    assert_eq(m.files.len(), names.len())
    let bag = BagReader(uri)
    assert_eq(bag.messages().collect().len(), m.message_count)
    assert_eq(bag.metadata.message_count, m.message_count)
    bag.close()
    for f in names {
        let r = McapReader(Path(uri).join(f).to_str())
        assert_true(r.indexed and r.complete, f)
        r.close()
    }
}

fn test_opening_something_that_is_not_a_bag_fails() -> void {
    let missing = _dir("missing")
    assert_throws(BagError, || BagReader(missing))
    Path(missing).mkdir(parents: true)
    assert_throws(BagError, || BagReader(missing))
}
