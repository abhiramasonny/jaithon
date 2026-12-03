#: `ros2 bag convert` semantics: merging inputs, splitting by topic into several outputs, topic filters and
#: the output YAML.
from std.io import Path
from std.os import temp_dir
from std.test import assert_eq, assert_true, assert_throws
from jairos.bag import BagWriter, BagReader, BagError, OutputSpec, parse_output_options, convert
from jairos.msg.std_msgs import String
from jairos.msg.geometry_msgs import Twist

fn _dir(name: str) -> str {
    let dir = Path(temp_dir()).join("jairos-test-convert").join(name)
    if dir.exists() { dir.remove(recursive: true) }
    dir.parent().mkdir(parents: true, exist_ok: true)
    return dir.to_str()
}

fn _bag(name: str, topics: list[str], offset: int, count: int) -> str {
    let uri = _dir(name)
    let bag = BagWriter(uri, chunk_size: 300)
    for t in topics { bag.create_topic(t, "std_msgs/msg/String") }
    for i in 0..count {
        for t in topics { bag.write_message(t, offset + i * 10, String(f"{name}{t}{i}")) }
    }
    bag.close()
    return uri
}

fn _topics(uri: str) -> dict[str, int] {
    let bag = BagReader(uri)
    var counts: dict[str, int] = {}
    for m in bag.messages() { counts[m.topic] = (counts.get(m.topic) ?? 0) + 1 }
    bag.close()
    return counts
}

fn test_two_bags_merge_in_time_order() -> void {
    let a = _bag("a", ["/x", "/y"], 100, 10)
    let b = _bag("b", ["/y", "/z"], 105, 10)
    let out = _dir("merged")
    let results = convert([a, b], [OutputSpec(out, all_topics: true)])
    assert_eq(results[0].message_count, 40)
    let bag = BagReader(out)
    var last = 0
    var n = 0
    for m in bag.messages() {
        assert_true(m.log_time >= last)
        last = m.log_time
        n += 1
    }
    assert_eq(n, 40)
    assert_eq(_topics(out), {"/x": 10, "/y": 20, "/z": 10})
    assert_eq(bag.metadata.topics.len(), 3)
    bag.close()
}

fn test_one_bag_splits_into_several() -> void {
    let src = _bag("src", ["/x", "/y", "/z"], 0, 8)
    let o1 = _dir("only_x")
    let o2 = _dir("yz")
    let o3 = _dir("everything_but_y")
    convert(
        [src],
        [
            OutputSpec(o1, topics: ["/x"]),
            OutputSpec(o2, regex: "^/[yz]$"),
            OutputSpec(o3, all_topics: true, exclude_topics: ["/y"]),
        ]
    )
    assert_eq(_topics(o1), {"/x": 8})
    assert_eq(_topics(o2), {"/y": 8, "/z": 8})
    assert_eq(_topics(o3), {"/x": 8, "/z": 8})
}

fn test_filters_by_type_and_exclusion() -> void {
    let src = _dir("typed")
    let w = BagWriter(src)
    w.create_topic("/s", "std_msgs/msg/String")
    w.create_topic("/t", "geometry_msgs/msg/Twist")
    w.write_message("/s", 1, String("a"))
    w.write_message("/t", 2, Twist())
    w.close()
    let by_type = _dir("by_type")
    let no_type = _dir("no_type")
    let no_regex = _dir("no_regex")
    let nothing = _dir("nothing")
    convert(
        [src],
        [
            OutputSpec(by_type, topic_types: ["geometry_msgs/msg/Twist"]),
            OutputSpec(no_type, all_topics: true, exclude_topic_types: ["geometry_msgs/msg/Twist"]),
            OutputSpec(no_regex, all_topics: true, exclude_regex: "^/t"),
            OutputSpec(nothing),
        ]
    )
    assert_eq(_topics(by_type), {"/t": 1})
    assert_eq(_topics(no_type), {"/s": 1})
    assert_eq(_topics(no_regex), {"/s": 1})
    assert_eq(_topics(nothing), {})
}

fn test_output_can_split_and_compress() -> void {
    let src = _bag("big", ["/x"], 0, 200)
    let out = _dir("rewritten")
    let results = convert(
        [src],
        [
            OutputSpec(
                out,
                all_topics: true,
                max_bag_size: 1500,
                compression: "zstd",
                chunk_size: 200
            ),
        ]
    )
    assert_true(results[0].files.len() > 3)
    assert_eq(_topics(out), {"/x": 200})
    let bag = BagReader(out)
    assert_eq(bag.readers[0].chunk_indexes[0].compression, "zstd")
    bag.close()
}

fn test_a_ros2_bag_converts_and_keeps_its_schemas() -> void {
    let out = _dir("from_ros2")
    convert(["packages/jairos/tests/fixtures/ros2_split"], [OutputSpec(out, topics: ["/cmd_vel"])])
    let bag = BagReader(out)
    assert_eq(bag.metadata.message_count, 46)
    assert_eq(bag.messages().next().decode().linear.x, 1.5)
    assert_eq(bag.schema_for("/cmd_vel").name, "geometry_msgs/msg/Twist")
    bag.close()
}

fn test_conflicting_types_are_an_error() -> void {
    let a = _bag("ta", ["/x"], 0, 1)
    let b = _dir("tb")
    let w = BagWriter(b)
    w.create_topic("/x", "geometry_msgs/msg/Twist")
    w.close()
    assert_throws(BagError, || convert([a, b], [OutputSpec(_dir("conflict"), all_topics: true)]))
}

fn test_yaml_options_follow_rosbag2() -> void {
    let specs = parse_output_options(
        "output_bags:\n- uri: one\n  storage_id: mcap\n  max_bagfile_size: 4096\n  max_bagfile_duration: 5\n  topics: [/a, /b]\n  exclude_regex: \"^/x\"\n  storage_preset_profile: zstd_fast\n- uri: two\n  all_topics: true\n  exclude_topics: [/c]\n"
    )
    assert_eq(specs.len(), 2)
    assert_eq(specs[0].uri, "one")
    assert_eq(specs[0].max_bag_size, 4096)
    assert_eq(specs[0].max_bag_duration, 5000000000)
    assert_eq(specs[0].topics, ["/a", "/b"])
    assert_eq(specs[0].compression, "zstd")
    assert_true(
        specs[0].accepts("/a", "t") and
            not specs[0].accepts("/x", "t") and
            not specs[0].accepts("/c", "t")
    )
    assert_true(
        specs[1].all_topics and
            specs[1].accepts("/anything", "t") and
            not specs[1].accepts("/c", "t")
    )
    assert_throws(BagError, || parse_output_options("nothing: here\n"))
    assert_throws(BagError, || parse_output_options("output_bags:\n- storage_id: mcap\n"))
}

fn test_unsupported_storage_is_reported() -> void {
    let src = _bag("sq", ["/x"], 0, 1)
    assert_throws(
        BagError,
        || convert([src], [OutputSpec(_dir("sqlite_out"), storage_id: "sqlite3")])
    )
}
