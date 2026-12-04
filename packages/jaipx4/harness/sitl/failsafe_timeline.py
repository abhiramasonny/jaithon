# Failsafe event timeline of PX4 and JaiPX4 ULogs, relative to the first "Injected:" log message.
# uv run --with pyulog --with numpy python packages/jaipx4/harness/sitl/failsafe_timeline.py A.ulg [B.ulg ...]
import sys

from pyulog import ULog

FIELDS = [
    ("vehicle_status", "nav_state"),
    ("vehicle_status", "failsafe"),
    ("vehicle_status", "arming_state"),
    ("vehicle_local_position", "xy_valid"),
    ("vehicle_local_position", "v_xy_valid"),
    ("vehicle_local_position", "z_valid"),
    ("vehicle_local_position", "v_z_valid"),
    ("vehicle_local_position", "dead_reckoning"),
    ("vehicle_global_position", "lat_lon_valid"),
    ("vehicle_global_position", "alt_valid"),
    ("failsafe_flags", "local_position_invalid"),
    ("failsafe_flags", "global_position_invalid"),
    ("failsafe_flags", "local_velocity_invalid"),
    ("failsafe_flags", "local_altitude_invalid"),
    ("estimator_status_flags", "cs_gnss_pos"),
    ("estimator_status_flags", "cs_gps_hgt"),
    ("estimator_status_flags", "cs_baro_hgt"),
    ("estimator_status_flags", "cs_inertial_dead_reckoning"),
    ("vehicle_land_detected", "landed"),
]


def changes(ulog, topic, field):
    for d in ulog.data_list:
        if d.name == topic and d.multi_id == 0 and field in d.data:
            t = d.data["timestamp"]
            v = d.data[field]
            out = [(t[0], v[0])]
            for k in range(1, len(v)):
                if v[k] != v[k - 1]:
                    out.append((t[k], v[k]))
            return out
    return None


def timeline(path):
    ulog = ULog(path)
    t0 = None
    msgs = []
    for m in ulog.logged_messages:
        text = m.message.split("] ", 1)[-1] if m.message.startswith("[") else m.message
        if t0 is None and text.startswith("Injected:"):
            t0 = m.timestamp
        if text.startswith(
            (
                "Injected:",
                "Cleared:",
                "Failsafe",
                "Landing",
                "Disarmed",
                "invalid setpoints",
            )
        ):
            msgs.append((m.timestamp, text.strip()))
    if t0 is None:
        raise SystemExit(f"{path}: no 'Injected:' message")
    events = [(t, f"msg {text}") for t, text in msgs]
    for topic, field in FIELDS:
        c = changes(ulog, topic, field)
        if c is None:
            continue
        for t, v in c[1:]:
            if t >= t0 - 1_000_000:
                events.append((t, f"{topic}.{field} = {int(v)}"))
    events.sort()
    print(f"== {path}")
    for t, text in events:
        print(f"{(t - t0) / 1e6:9.3f}  {text}")


for p in sys.argv[1:]:
    timeline(p)
