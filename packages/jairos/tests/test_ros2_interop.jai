#: Live interop with real ROS 2 Jazzy, run only when JAIROS_ROS2_INTEROP=1 (about 25 seconds, localhost only).
#: Records with `ros2 bag record`, and checks `ros2 bag info`, `play` and `topic echo` on a jaiROS bag.
from std.io import Path, read_file
from std.os import env, env_or, home_dir, temp_dir, shell
from std.test import assert_eq, assert_true
from jairos.bag import BagWriter, BagReader, info
from jairos.msg.std_msgs import String

fn _enabled() -> bool { return env("JAIROS_ROS2_INTEROP") == "1" }

fn _ros(command: str, directory: str) -> str {
    let project = env_or("JAIROS_ROS2_ENV", home_dir() + "/Developer/envs/ros2")
    let script = "export ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=71\nR=\"pixi run --manifest-path " +
        project +
        "\"\ncd " +
        directory +
        "\n" +
        command
    return shell(script).stdout
}

fn _scratch(name: str) -> str {
    let dir = Path(temp_dir()).join("jairos-test-ros2").join(name)
    if dir.exists() { dir.remove(recursive: true) }
    dir.mkdir(parents: true)
    return dir.to_str()
}

fn test_real_ros2_records_a_bag_jairos_reads() -> void {
    if not _enabled() { return }
    let dir = _scratch("record")
    _ros(
        "$R ros2 topic pub /jairos_it std_msgs/msg/String \"{data: from ros2}\" -r 20 >/dev/null 2>&1 &\nsleep 4\n$R ros2 bag record -s mcap --storage-preset-profile zstd_fast -o live /jairos_it >/dev/null 2>&1 &\nsleep 5\npkill -INT -f 'bag record.*jairos_it'\nsleep 3\npkill -f 'topic pub /jairos_it'\n",
        dir
    )
    let bag = BagReader(dir + "/live")
    assert_true(bag.metadata.message_count > 10)
    for m in bag.messages() { assert_eq(m.decode(), String("from ros2")) }
    assert_eq(bag.metadata.topic("/jairos_it").qos[0].reliability, "reliable")
    bag.close()
}

fn test_real_ros2_reads_and_plays_a_jairos_bag() -> void {
    if not _enabled() { return }
    let dir = _scratch("play")
    let w = BagWriter(dir + "/jairos_bag", compression: "zstd", max_bag_duration: 1000000000)
    w.create_topic("/jairos_it", "std_msgs/msg/String")
    for i in 0..40 {
        w.write_message("/jairos_it", 1796316000000000000 + i * 100000000, String(f"jai {i}"))
    }
    w.close()
    let jai_info = info(BagReader(dir + "/jairos_bag"))
    let real_info = _ros("$R ros2 bag info jairos_bag 2>/dev/null\n", dir)
    assert_eq(jai_info.strip(), real_info.strip())
    _ros(
        "$R ros2 bag play jairos_bag -l -r 4 >/dev/null 2>&1 &\nsleep 5\n$R ros2 topic echo --once /jairos_it std_msgs/msg/String > echo.txt 2>/dev/null\npkill -INT -f 'bag play jairos_bag'\nsleep 1\n",
        dir
    )
    assert_true(read_file(dir + "/echo.txt").contains("data: jai "))
}
