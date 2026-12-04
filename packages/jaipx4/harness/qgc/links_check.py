# Checks both of JaiPX4's MAVLink links on PX4's default SITL ports: the GCS link (vehicle 18570 -> 14550) and the
# onboard/API link (vehicle 14580 -> 14540). For each: heartbeat, a parameter read, a command with its ack, and the
# message rates of the mode's streams over 5 s. Run against `jaipx4 serve`:
# MAVLINK20=1 uv run --with pymavlink python links_check.py
import json
import os
import time

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil  # noqa: E402
from pymavlink.dialects.v20 import common as mavlink  # noqa: E402


def check(port):
    m = mavutil.mavlink_connection(
        f"udpin:127.0.0.1:{port}",
        source_system=255,
        source_component=190,
        dialect="common",
    )
    out = {"port": port}
    hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=30)
    out["heartbeat"] = hb is not None and hb.autopilot == 12
    m.mav.heartbeat_send(
        mavlink.MAV_TYPE_GCS,
        mavlink.MAV_AUTOPILOT_INVALID,
        0,
        0,
        mavlink.MAV_STATE_ACTIVE,
    )
    m.mav.param_request_read_send(1, 1, b"MPC_XY_CRUISE", -1)
    pv = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=5)
    out["param_read"] = None if pv is None else [pv.param_id, round(pv.param_value, 3)]
    m.mav.command_long_send(
        1, 1, mavlink.MAV_CMD_REQUEST_MESSAGE, 0, 148, 0, 0, 0, 0, 0, 0
    )
    ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=5)
    out["request_message_ack"] = None if ack is None else ack.result
    m.mav.command_long_send(1, 1, 31337, 0, 0, 0, 0, 0, 0, 0, 0)
    end = time.monotonic() + 5
    unsupported = None
    while time.monotonic() < end:
        a = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=1)
        if a is not None and a.command == 31337:
            unsupported = a.result
            break
    out["unknown_command_ack"] = unsupported
    counts = {}
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5:
        msg = m.recv_match(blocking=True, timeout=0.5)
        if msg is not None:
            counts[msg.get_type()] = counts.get(msg.get_type(), 0) + 1
        if int(time.monotonic() - t0) != int(time.monotonic() - t0 - 0.05):
            m.mav.heartbeat_send(
                mavlink.MAV_TYPE_GCS,
                mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                mavlink.MAV_STATE_ACTIVE,
            )
    out["rates_hz"] = {k: round(v / 5.0, 1) for k, v in sorted(counts.items())}
    m.close()
    return out


print(json.dumps([check(14550), check(14540)], indent=1))
