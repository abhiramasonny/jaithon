# Plays QGroundControl's protocol role against an autopilot over MAVLink 2 on UDP, without the GUI: QGC's connect
# sequence (AUTOPILOT_VERSION, PROTOCOL_VERSION, component metadata, parameter download with per-index retries and
# _HASH_CHECK, mission/fence/rally download, home position), then a planned mission upload (a takeoff item, three
# waypoints, RTL) with one MISSION_ITEM deliberately dropped so the vehicle's retry is exercised, a read-back, a
# wrong-type PARAM_SET, arming and MISSION_START, and it watches MISSION_CURRENT / MISSION_ITEM_REACHED until the
# vehicle lands and disarms. Prints a JSON transcript summary for diffing PX4 against JaiPX4.
# Run: MAVLINK20=1 uv run --with pymavlink python qgc_role.py --listen 14550 --sysid 1 [--timeout 300]
import argparse
import json
import math
import os
import struct
import sys
import time

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil  # noqa: E402
from pymavlink.dialects.v20 import common as mavlink  # noqa: E402


def unpack_int(value):
    return struct.unpack("<i", struct.pack("<f", value))[0]


class Qgc:
    def __init__(self, port, sysid, verbose):
        self.m = mavutil.mavlink_connection(
            f"udpin:127.0.0.1:{port}",
            source_system=255,
            source_component=190,
            dialect="common",
        )
        self.sysid = sysid
        self.verbose = verbose
        self.last_hb = 0.0
        self.log = {
            "statustext": [],
            "acks": {},
            "reached": [],
            "current": [],
            "modes": [],
        }
        self.vehicle_time_ms = 0
        self.armed = False
        self.custom_mode = 0
        self.landed_state = None
        self.home = None

    def note(self, text):
        if self.verbose:
            print(f"[{self.vehicle_time_ms / 1000.0:8.3f}] {text}", file=sys.stderr)

    def heartbeat(self):
        now = time.monotonic()
        if now - self.last_hb >= 1.0:
            self.last_hb = now
            self.m.mav.heartbeat_send(
                mavlink.MAV_TYPE_GCS,
                mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                mavlink.MAV_STATE_ACTIVE,
            )

    def track(self, msg):
        t = msg.get_type()
        if msg.get_srcSystem() != self.sysid:
            return
        if t == "HEARTBEAT" and msg.get_srcComponent() == 1:
            armed = bool(msg.base_mode & 128)
            if armed != self.armed or msg.custom_mode != self.custom_mode:
                self.log["modes"].append([self.vehicle_time_ms, armed, msg.custom_mode])
                self.note(
                    f"armed={armed} mode={(msg.custom_mode >> 16) & 255}.{(msg.custom_mode >> 24) & 255}"
                )
            self.armed = armed
            self.custom_mode = msg.custom_mode
        elif t in ("ATTITUDE", "LOCAL_POSITION_NED", "GLOBAL_POSITION_INT"):
            self.vehicle_time_ms = msg.time_boot_ms
        elif t == "STATUSTEXT":
            self.log["statustext"].append(msg.text)
            self.note(f"statustext: {msg.text}")
        elif t == "MISSION_ITEM_REACHED":
            if not self.log["reached"] or self.log["reached"][-1] != msg.seq:
                self.log["reached"].append(msg.seq)
                self.note(f"reached {msg.seq}")
        elif t == "MISSION_CURRENT":
            if not self.log["current"] or self.log["current"][-1] != msg.seq:
                self.log["current"].append(msg.seq)
        elif t == "EXTENDED_SYS_STATE":
            self.landed_state = msg.landed_state
        elif t == "HOME_POSITION":
            self.home = (msg.latitude, msg.longitude, msg.altitude)

    def recv(self, types=None, timeout=1.0, cond=None):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.heartbeat()
            msg = self.m.recv_match(blocking=True, timeout=0.05)
            if msg is None:
                continue
            self.track(msg)
            if msg.get_srcSystem() != self.sysid:
                continue
            if types is None or msg.get_type() in types:
                if cond is None or cond(msg):
                    return msg
        return None

    def command(self, cmd, params, timeout=3.0, retries=3):
        for attempt in range(retries):
            self.m.mav.command_long_send(self.sysid, 1, cmd, attempt, *params)
            ack = self.recv(["COMMAND_ACK"], timeout, lambda m: m.command == cmd)
            if ack is not None:
                self.log["acks"].setdefault(str(cmd), []).append(ack.result)
                return ack.result
        self.log["acks"].setdefault(str(cmd), []).append(None)
        return None

    def connect(self, timeout):
        hb = self.recv(["HEARTBEAT"], timeout, lambda m: m.get_srcComponent() == 1)
        if hb is None:
            raise SystemExit("no heartbeat from the vehicle")
        return {
            "type": hb.type,
            "autopilot": hb.autopilot,
            "mavlink_version": hb.mavlink_version,
        }

    def request_message(self, msg_id, msg_type, timeout=2.0):
        self.m.mav.command_long_send(
            self.sysid, 1, mavlink.MAV_CMD_REQUEST_MESSAGE, 0, msg_id, 0, 0, 0, 0, 0, 0
        )
        got = None
        ack = None
        end = time.monotonic() + timeout
        while time.monotonic() < end and (got is None or ack is None):
            m = self.recv([msg_type, "COMMAND_ACK"], 0.2)
            if m is None:
                continue
            if (
                m.get_type() == "COMMAND_ACK"
                and m.command == mavlink.MAV_CMD_REQUEST_MESSAGE
            ):
                ack = m.result
            elif m.get_type() == msg_type:
                got = m
        return ack, got

    def params(self, timeout):
        values = {}
        count = None
        hash_value = None
        self.m.mav.param_request_list_send(self.sysid, 1)
        end = time.monotonic() + timeout
        last_new = time.monotonic()
        while time.monotonic() < end:
            m = self.recv(["PARAM_VALUE"], 0.3)
            if m is None:
                if count is not None and time.monotonic() - last_new > 1.0:
                    missing = [i for i in range(count) if i not in values]
                    if not missing:
                        break
                    for i in missing[:20]:
                        self.m.mav.param_request_read_send(self.sysid, 1, b"", i)
                    last_new = time.monotonic()
                continue
            name = m.param_id
            if name == "_HASH_CHECK":
                hash_value = unpack_int(m.param_value) & 0xFFFFFFFF
                continue
            count = m.param_count
            if m.param_index not in values:
                last_new = time.monotonic()
            value = (
                unpack_int(m.param_value)
                if m.param_type != mavlink.MAV_PARAM_TYPE_REAL32
                else m.param_value
            )
            values[m.param_index] = (name, m.param_type, value)
            if count is not None and len(values) == count and hash_value is not None:
                break
        if count is not None and len(values) == count and hash_value is None:
            m = self.recv(["PARAM_VALUE"], 2.0, lambda m: m.param_id == "_HASH_CHECK")
            if m is not None:
                hash_value = unpack_int(m.param_value) & 0xFFFFFFFF
        return count, values, hash_value

    def download(self, mission_type, timeout=10.0):
        self.m.mav.mission_request_list_send(self.sysid, 1, mission_type)
        c = self.recv(["MISSION_COUNT"], 3.0, lambda m: m.mission_type == mission_type)
        if c is None:
            return None
        items = []
        for seq in range(c.count):
            item = None
            for _ in range(5):
                self.m.mav.mission_request_int_send(self.sysid, 1, seq, mission_type)
                item = self.recv(["MISSION_ITEM_INT"], 1.0, lambda m, s=seq: m.seq == s)
                if item is not None:
                    break
            if item is None:
                return None
            items.append(
                [
                    item.command,
                    item.frame,
                    item.param1,
                    item.param2,
                    item.param4,
                    item.x,
                    item.y,
                    round(item.z, 3),
                ]
            )
        self.m.mav.mission_ack_send(
            self.sysid, 1, mavlink.MAV_MISSION_ACCEPTED, mission_type
        )
        return items

    def upload(self, items, drop_seq=None, timeout=20.0):
        self.m.mav.mission_count_send(self.sysid, 1, len(items), 0)
        dropped = False
        requests = []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = self.recv(
                ["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"], 1.0
            )
            if m is None:
                continue
            if m.get_type() == "MISSION_ACK":
                return m.type, requests
            seq = m.seq
            requests.append(seq)
            if seq == drop_seq and not dropped:
                dropped = True
                continue
            cmd, lat, lon, alt, p1, p2 = items[seq]
            self.m.mav.mission_item_int_send(
                self.sysid,
                1,
                seq,
                mavlink.MAV_FRAME_MISSION
                if cmd == mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH
                else mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                cmd,
                0,
                1,
                p1,
                p2,
                0.0,
                float("nan"),
                lat,
                lon,
                alt,
                0,
            )
        return None, requests


def plan(home_lat, home_lon):
    def offset(n, e):
        lat = home_lat / 1e7 + math.degrees(n / 6371000.0)
        lon = home_lon / 1e7 + math.degrees(
            e / (6371000.0 * math.cos(math.radians(home_lat / 1e7)))
        )
        return int(round(lat * 1e7)), int(round(lon * 1e7))

    items = [[mavlink.MAV_CMD_NAV_TAKEOFF, home_lat, home_lon, 5.0, 0.0, 0.0]]
    for n, e in [(10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]:
        lat, lon = offset(n, e)
        items.append([mavlink.MAV_CMD_NAV_WAYPOINT, lat, lon, 5.0, 0.0, 1.0])
    items.append([mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0, 0, 0.0, 0.0, 0.0])
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=14550)
    ap.add_argument("--sysid", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--fly", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    q = Qgc(a.listen, a.sysid, not a.quiet)
    out = {}
    t0 = time.monotonic()
    out["heartbeat"] = q.connect(60.0)
    ack, ver = q.request_message(
        mavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION, "AUTOPILOT_VERSION"
    )
    out["autopilot_version"] = {
        "ack": ack,
        "received": ver is not None,
        "capabilities": None if ver is None else ver.capabilities,
        "flight_sw_version": None if ver is None else hex(ver.flight_sw_version),
    }
    ack, proto = q.request_message(300, "PROTOCOL_VERSION")
    out["protocol_version"] = {
        "ack": ack,
        "version": None if proto is None else proto.version,
    }
    ack, _ = q.request_message(397, "COMPONENT_METADATA")
    out["component_metadata_ack"] = ack
    count, values, hash_value = q.params(120.0)
    names = sorted(v[0] for v in values.values())
    out["params"] = {
        "count": count,
        "received": len(values),
        "hash_check": hash_value,
        "indices_sorted_by_name": [values[i][0] for i in sorted(values)] == names,
        "sample": {
            n: v
            for (n, t, v) in values.values()
            if n
            in (
                "MPC_XY_CRUISE",
                "NAV_DLL_ACT",
                "MIS_TAKEOFF_ALT",
                "SYS_AUTOSTART",
                "MAV_TYPE",
                "COM_DISARM_LAND",
            )
        },
        "seconds": round(time.monotonic() - t0, 2),
    }
    if a.dump:
        with open(a.dump, "w") as f:
            json.dump([values[i] for i in sorted(values)], f)
    out["download"] = {str(t): q.download(t) for t in (0, 1, 2)}
    ack, home = q.request_message(mavlink.MAVLINK_MSG_ID_HOME_POSITION, "HOME_POSITION")
    out["home_request_ack"] = ack
    q.m.mav.param_set_send(
        a.sysid, 1, b"NAV_DLL_ACT", 0.0, mavlink.MAV_PARAM_TYPE_INT32
    )
    m = q.recv(["PARAM_VALUE"], 3.0, lambda m: m.param_id == "NAV_DLL_ACT")
    out["param_set_int"] = None if m is None else unpack_int(m.param_value)
    q.m.mav.param_set_send(
        a.sysid, 1, b"MPC_XY_CRUISE", 5.0, mavlink.MAV_PARAM_TYPE_REAL32
    )
    m = q.recv(["PARAM_VALUE"], 3.0, lambda m: m.param_id == "MPC_XY_CRUISE")
    out["param_set_float"] = None if m is None else m.param_value
    q.m.mav.param_set_send(
        a.sysid, 1, b"NO_SUCH_PARAM", 1.0, mavlink.MAV_PARAM_TYPE_REAL32
    )
    m = q.recv(["PARAM_VALUE"], 1.0, lambda m: m.param_id == "NO_SUCH_PARAM")
    out["param_set_unknown_echoed"] = m is not None
    gp = q.recv(["GLOBAL_POSITION_INT"], 5.0)
    hb_lat, hb_lon = gp.lat, gp.lon
    items = plan(hb_lat, hb_lon)
    result, requests = q.upload(items, drop_seq=2)
    out["upload"] = {"result": result, "requests": requests}
    back = q.download(0)
    out["readback_matches"] = (
        back is not None
        and len(back) == len(items)
        and all(
            b[0] == it[0] and b[5] == it[1] and b[6] == it[2]
            for b, it in zip(back, items)
        )
    )
    q.m.mav.mission_count_send(a.sysid, 1, 3, 0)
    first = q.recv(["MISSION_REQUEST_INT", "MISSION_REQUEST"], 2.0)
    q.m.mav.mission_ack_send(a.sysid, 1, mavlink.MAV_MISSION_OPERATION_CANCELLED, 0)
    out["cancelled_upload_first_request"] = None if first is None else first.seq
    back2 = q.download(0)
    out["mission_kept_after_cancel"] = back2 is not None and len(back2) == len(items)
    if a.fly:
        end_arm = time.monotonic() + 90.0
        out["arm"] = None
        while time.monotonic() < end_arm and out["arm"] != 0:
            out["arm"] = q.command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, [1, 0, 0, 0, 0, 0, 0])
            if out["arm"] != 0:
                q.recv(None, 2.0)
        out["mission_start"] = q.command(
            mavlink.MAV_CMD_MISSION_START, [0, len(items) - 1, 0, 0, 0, 0, 0]
        )
        end = time.monotonic() + a.timeout
        took_off = False
        while time.monotonic() < end:
            q.recv(None, 0.5)
            if q.armed and q.landed_state == mavlink.MAV_LANDED_STATE_IN_AIR:
                took_off = True
            if took_off and not q.armed:
                break
        out["flight"] = {
            "took_off": took_off,
            "disarmed_after_flight": took_off and not q.armed,
            "reached": q.log["reached"],
            "current": q.log["current"],
            "vehicle_seconds": q.vehicle_time_ms / 1000.0,
        }
    out["statustext"] = q.log["statustext"]
    out["acks"] = q.log["acks"]
    out["modes"] = q.log["modes"]
    out["wall_s"] = round(time.monotonic() - t0, 2)
    print(json.dumps(out, indent=1))


main()
