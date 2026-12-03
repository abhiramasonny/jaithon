"""Writes tests/golden/cli/*.txt and index.json from a ROS 2 Jazzy install: real `ros2` CLI output
for interface queries and for a running demo system (talker, listener, add_two_ints_server,
a Fibonacci action server, and the lifecycle talker), used as goldens for the `jros` CLI.

    cd ~/Developer/envs/ros2 && pixi run python /path/to/make_cli_golden.py
"""

import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import time

here = pathlib.Path(__file__).resolve().parent

SPIN = "3"
DOMAIN = "187"

VENDORED = set(
    "action_msgs actionlib_msgs builtin_interfaces composition_interfaces diagnostic_msgs "
    "example_interfaces geometry_msgs lifecycle_msgs nav_msgs rcl_interfaces rosgraph_msgs "
    "sensor_msgs service_msgs shape_msgs statistics_msgs std_msgs std_srvs stereo_msgs tf2_msgs "
    "trajectory_msgs type_description_interfaces unique_identifier_msgs visualization_msgs".split()
)

SHOW_TYPES = [
    "std_msgs/msg/String",
    "std_msgs/msg/Header",
    "geometry_msgs/msg/Twist",
    "geometry_msgs/msg/PoseStamped",
    "sensor_msgs/msg/Image",
    "sensor_msgs/msg/JointState",
    "visualization_msgs/msg/Marker",
    "example_interfaces/srv/AddTwoInts",
    "std_srvs/srv/SetBool",
    "example_interfaces/action/Fibonacci",
    "rcl_interfaces/msg/ParameterDescriptor",
    "rcl_interfaces/msg/ParameterValue",
    "rcl_interfaces/msg/Log",
    "lifecycle_msgs/msg/Transition",
    "diagnostic_msgs/msg/DiagnosticStatus",
    "type_description_interfaces/msg/FieldType",
    "action_msgs/msg/GoalStatusArray",
    "nav_msgs/msg/Odometry",
]
COMMENT_TYPES = [
    "geometry_msgs/msg/Twist",
    "rcl_interfaces/msg/Log",
    "example_interfaces/action/Fibonacci",
]
PROTO_TYPES = [
    "std_msgs/msg/String",
    "geometry_msgs/msg/Twist",
    "sensor_msgs/msg/JointState",
    "rcl_interfaces/msg/Log",
    "example_interfaces/srv/AddTwoInts",
]

DEMO_NODES = [
    (["demo_nodes_cpp", "talker"], "/talker"),
    (["demo_nodes_cpp", "listener"], "/listener"),
    (["demo_nodes_cpp", "add_two_ints_server"], "/add_two_ints_server"),
    (
        ["examples_rclcpp_minimal_action_server", "action_server_member_functions"],
        "/minimal_action_server",
    ),
]

env = dict(
    os.environ,
    ROS_LOCALHOST_ONLY="1",
    ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
    ROS_DOMAIN_ID=DOMAIN,
    FASTDDS_BUILTIN_TRANSPORTS="UDPv4",
    PYTHONUNBUFFERED="1",
    RCUTILS_COLORIZED_OUTPUT="0",
)
ros2 = shutil.which("ros2", path=env["PATH"])
index = {}
flag_cache = {}
started = []


def discovery_flags(words):
    key = tuple(words)
    if key not in flag_cache:
        text = run_raw(list(words) + ["-h"], 20)[0]
        flags = []
        if "--no-daemon" in text:
            flags.append("--no-daemon")
        if "--spin-time" in text:
            flags += ["--spin-time", SPIN]
        flag_cache[key] = flags
    return flag_cache[key]


def stop_group(proc, grace=3):
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_raw(args, timeout, stop_after=None):
    proc = subprocess.Popen(
        [ros2] + args,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    limit = stop_after if stop_after is not None else timeout
    timed_out = False
    try:
        out, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        timed_out = stop_after is None
        stop_group(proc)
        out, err = proc.communicate()
    return out, err, proc.returncode, timed_out


def file_name(words):
    parts = [w.replace("/", ".") for w in words if not re.search(r"[{}:\s\"']", w)]
    return "_".join(parts) or "ros2"


def capture(
    words,
    name=None,
    timeout=20,
    stop_after=None,
    discovery=None,
    filt=None,
    may_fail=False,
):
    extra = discovery_flags(words[:2]) if discovery else []
    argv = words + extra
    for _ in range(4):
        out, err, code, timed_out = run_raw(argv, timeout, stop_after)
        if may_fail or not discovery or (code == 0 and out.strip()):
            break
        time.sleep(1)
    if filt:
        out = filt(out)
    name = name or file_name(words)
    assert name not in index, name
    (here / f"{name}.txt").write_text(out)
    if err and words[0] != "doctor":
        (here / f"{name}.stderr.txt").write_text(
            err.replace(str(pathlib.Path.home()), "~")
        )
    entry = {"argv": ["ros2"] + argv, "exit_code": code}
    if timed_out:
        entry["timed_out"] = True
    if stop_after is not None:
        entry["stopped_after_s"] = stop_after
    index[name] = entry
    return out


def keep_vendored_interfaces(text):
    return "".join(
        line
        for line in text.splitlines(keepends=True)
        if not line.startswith(" ") or line.strip().split("/")[0] in VENDORED
    )


def keep_vendored_packages(text):
    return "".join(
        line for line in text.splitlines(keepends=True) if line.strip() in VENDORED
    )


def redact_host(text):
    out = []
    skipping = False
    for line in text.splitlines(keepends=True):
        if line.startswith("   ") and line.strip().isupper():
            skipping = line.strip() in (
                "NETWORK CONFIGURATION",
                "PACKAGE VERSIONS",
                "PLATFORM INFORMATION",
            )
            out.append(line)
        elif not skipping:
            out.append(line)
    return "".join(out)


def start(args):
    proc = subprocess.Popen(
        [ros2] + args,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    started.append(proc)
    return proc


def wait_for_nodes(names, limit=30):
    deadline = time.time() + limit
    while time.time() < deadline:
        out = run_raw(["node", "list", "--no-daemon", "--spin-time", SPIN], 20)[0]
        if all(n in out.split() for n in names):
            return True
        time.sleep(1)
    return False


def wait_daemon_graph(limit=30):
    deadline = time.time() + limit
    while time.time() < deadline:
        if (
            "/fibonacci" in run_raw(["action", "list"], 20)[0]
            and "/add_two_ints" in run_raw(["service", "list"], 20)[0]
        ):
            return True
        time.sleep(1)
    return False


def interfaces():
    for t in SHOW_TYPES:
        capture(["interface", "show", t])
    for t in COMMENT_TYPES:
        capture(["interface", "show", t, "--all-comments"])
        capture(["interface", "show", t, "--no-comments"])
    capture(["interface", "show", "std_msgs/String"])
    for t in PROTO_TYPES:
        capture(["interface", "proto", t])
    capture(["interface", "proto", "geometry_msgs/msg/Twist", "--no-quotes"])
    for flags in ([], ["-m"], ["-s"], ["-a"]):
        capture(["interface", "list"] + flags, filt=keep_vendored_interfaces)
        capture(["interface", "packages"] + flags, filt=keep_vendored_packages)
    capture(["interface", "package", "std_msgs"])
    capture(["interface", "package", "example_interfaces"])
    capture([], name="ros2")
    capture(["topic"])


def demo_system():
    for pkg_exe, _ in DEMO_NODES:
        start(["run"] + pkg_exe)
    if not wait_for_nodes([n for _, n in DEMO_NODES]):
        raise SystemExit("demo nodes not discovered")
    time.sleep(2)
    d = {"discovery": True}
    capture(["daemon", "status"])
    capture(["node", "list"], **d)
    capture(["node", "list", "-a"], **d)
    capture(["node", "list", "-c"], **d)
    for n in ("/talker", "/listener", "/add_two_ints_server", "/minimal_action_server"):
        capture(["node", "info", n], **d)
    capture(["node", "info", "/nonexistent"], may_fail=True, **d)
    capture(["topic", "list"], **d)
    capture(["topic", "list", "-t"], **d)
    capture(["topic", "list", "-c"], **d)
    capture(["topic", "list", "-v"], **d)
    capture(["topic", "info", "/chatter"], **d)
    capture(["topic", "info", "/chatter", "-v"], **d)
    capture(["topic", "type", "/chatter"], **d)
    capture(["topic", "find", "std_msgs/msg/String"], **d)
    capture(["topic", "echo", "/chatter", "--once"], **d)
    capture(["topic", "echo", "/chatter", "--once", "--csv"], **d)
    capture(["topic", "echo", "/chatter", "--once", "--field", "data"], **d)
    capture(["topic", "hz", "/chatter"], stop_after=8, **d)
    echo = start(
        ["topic", "echo", "/jros_golden", "std_msgs/msg/String", "--no-daemon"]
    )
    time.sleep(4)
    capture(
        ["topic", "pub", "--once", "/jros_golden", "std_msgs/msg/String", "{data: hi}"],
        **d,
    )
    stop_group(echo, grace=5)
    capture(["service", "list"], **d)
    capture(["service", "list", "-t"], **d)
    capture(["service", "list", "-c"], **d)
    capture(
        [
            "service",
            "call",
            "/add_two_ints",
            "example_interfaces/srv/AddTwoInts",
            "{a: 2, b: 3}",
        ]
    )
    capture(["param", "list", "/talker"], **d)
    capture(["param", "list"], **d)
    capture(["param", "get", "/talker", "use_sim_time"], **d)
    capture(["param", "get", "/talker", "use_sim_time", "--hide-type"], **d)
    capture(["param", "describe", "/talker", "use_sim_time"], **d)
    capture(["param", "dump", "/talker"], **d)
    capture(["param", "set", "/talker", "use_sim_time", "false"], **d)
    capture(["lifecycle", "nodes"], may_fail=True, **d)
    capture(
        [
            "action",
            "send_goal",
            "/fibonacci",
            "example_interfaces/action/Fibonacci",
            "{order: 5}",
        ],
        timeout=30,
    )
    capture(
        [
            "action",
            "send_goal",
            "/fibonacci",
            "example_interfaces/action/Fibonacci",
            "{order: 5}",
            "-f",
        ],
        timeout=30,
    )
    if not wait_daemon_graph():
        raise SystemExit("daemon graph never filled")
    capture(["service", "type", "/add_two_ints"])
    capture(["service", "find", "example_interfaces/srv/AddTwoInts"])
    capture(["action", "list"])
    capture(["action", "list", "-t"])
    capture(["action", "info", "/fibonacci"])
    capture(["action", "info", "/fibonacci", "-t"])
    capture(["action", "type", "/fibonacci"])
    capture(["doctor"], timeout=60)
    capture(["doctor", "--report"], timeout=90, filt=redact_host)


def lifecycle_demo():
    if "lifecycle_talker" not in run_raw(["pkg", "executables", "lifecycle"], 20)[0]:
        return
    start(["run", "lifecycle", "lifecycle_talker"])
    if not wait_for_nodes(["/lc_talker"]):
        return
    d = {"discovery": True}
    capture(["lifecycle", "nodes"], name="lifecycle_nodes_with_lc_talker", **d)
    capture(["lifecycle", "get", "/lc_talker"], **d)
    capture(["lifecycle", "list", "/lc_talker"], **d)
    capture(["lifecycle", "list", "/lc_talker", "-a"], **d)
    capture(["lifecycle", "set", "/lc_talker", "configure"], **d)
    capture(
        ["lifecycle", "get", "/lc_talker"],
        name="lifecycle_get_.lc_talker_after_configure",
        **d,
    )


def main():
    here.mkdir(parents=True, exist_ok=True)
    for old in here.glob("*.txt"):
        old.unlink()
    try:
        interfaces()
        demo_system()
        lifecycle_demo()
    finally:
        for proc in started:
            stop_group(proc, grace=5)
        run_raw(["daemon", "stop"], 20)
        (here / "index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
