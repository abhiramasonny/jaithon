# Load a JaiPX4 ULog with pyulog and fail on any parser warning; print topics, rates and the fields
# packages/jaizebo/tools/compare.py reads. Run: uv run --with pyulog python check.py log.ulg
import contextlib
import io
import sys

from pyulog import ULog

COMPARE_FIELDS = {
    "vehicle_local_position": ["x", "y", "z"],
    "vehicle_local_position_groundtruth": ["x", "y", "z"],
    "vehicle_attitude": ["q[0]", "q[1]", "q[2]", "q[3]"],
    "actuator_motors": ["control[0]", "control[1]", "control[2]", "control[3]"],
    "sensor_combined": ["accelerometer_m_s2[0]"],
    "hover_thrust_estimate": ["hover_thrust"],
    "vehicle_command": ["command"],
    "vehicle_status": ["nav_state", "arming_state"],
    "vehicle_land_detected": ["landed"],
}


def main():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ulog = ULog(sys.argv[1])
    noise = [line for line in out.getvalue().splitlines() if line.strip()]
    problems = list(noise)
    if ulog.file_corruption:
        problems.append("file_corruption is set")
    info = ulog.msg_info_dict
    print(
        f"info: sys_name={info.get('sys_name')} ver_hw={info.get('ver_hw')} ver_sw={info.get('ver_sw')}"
    )
    print(
        f"params: {len(ulog.initial_parameters)} initial, {len(ulog.changed_parameters)} changed"
    )
    print(
        f"logged strings: {len(ulog.logged_messages)}, default params: {ulog.has_default_parameters}"
    )
    t0 = ulog.start_timestamp
    t1 = ulog.last_timestamp
    print(f"duration: {(t1 - t0) / 1e6:.2f} s")
    data = {}
    for d in sorted(ulog.data_list, key=lambda d: (d.name, d.multi_id)):
        ts = d.data["timestamp"]
        span = (int(ts[-1]) - int(ts[0])) / 1e6 if len(ts) > 1 else 0.0
        rate = (len(ts) - 1) / span if span > 0 else 0.0
        print(
            f"  {d.name}[{d.multi_id}]: {len(ts)} samples, {rate:.1f} Hz, {len(d.field_data)} fields"
        )
        if d.multi_id == 0:
            data[d.name] = d.data
    for topic, fields in COMPARE_FIELDS.items():
        if topic not in data:
            problems.append(f"missing topic {topic}")
            continue
        for f in fields:
            if f not in data[topic]:
                problems.append(f"missing field {topic}.{f}")
        vals = ", ".join(
            f"{f}={data[topic][f][-1]}" for f in fields if f in data[topic]
        )
        print(f"  last {topic}: {vals}")
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("ok: pyulog read the log with no warnings, compare.py fields resolve")


if __name__ == "__main__":
    main()
