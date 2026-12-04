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


def source_system(msg):
    if msg.get_type().startswith("UNKNOWN_"):
        return msg.data[5] if msg.data[:1] == b"\xfd" else msg.data[3]
    return msg.get_srcSystem()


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
            if source_system(msg) != self.sysid:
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


FTP_OPS = {
    0: "None",
    1: "TerminateSession",
    2: "ResetSessions",
    3: "ListDirectory",
    4: "OpenFileRO",
    5: "ReadFile",
    6: "CreateFile",
    7: "WriteFile",
    8: "RemoveFile",
    9: "CreateDirectory",
    10: "RemoveDirectory",
    11: "OpenFileWO",
    12: "TruncateFile",
    13: "Rename",
    14: "CalcFileCRC32",
    15: "BurstReadFile",
    16: "ListDirectoryWithTime",
    128: "Ack",
    129: "Nak",
}
FTP_DATA = 239
LOG_LIMIT = 256 * 1024


def crc32part(data, crc=0):
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc


class Reply:
    def __init__(self, msg):
        p = bytes(msg.payload)
        (
            self.seq,
            self.session,
            self.opcode,
            self.size,
            self.req_opcode,
            self.burst_complete,
            _pad,
            self.offset,
        ) = struct.unpack("<HBBBBBBI", p[:12])
        self.data = p[12 : 12 + min(self.size, FTP_DATA)]
        self.target_system = msg.target_system

    def nak(self):
        if self.opcode != 129:
            return None
        return list(self.data[: self.size])


class Ftp:
    """QGroundControl's FTPManager: one request outstanding, seq = last incoming + 1, 1 s timeout, 3 retries."""

    def __init__(self, q, trace):
        self.q = q
        self.expected = 0
        self.trace = trace

    def note(self, *entry):
        self.trace.append(list(entry))

    def request(self, opcode, data=b"", offset=0, size=None, session=0, seq=None):
        if seq is None:
            seq = self.expected + 1
            self.expected += 2
        n = len(data) if size is None else size
        head = struct.pack(
            "<HBBBBBBI", seq & 0xFFFF, session, opcode, n, 0, 0, 0, offset
        )
        payload = list(head + data) + [0] * (251 - 12 - len(data))
        self.q.m.mav.file_transfer_protocol_send(0, self.q.sysid, 1, payload)
        return seq

    def recv(self, timeout=1.0):
        m = self.q.recv(
            ["FILE_TRANSFER_PROTOCOL"], timeout, lambda m: m.target_system == 255
        )
        return None if m is None else Reply(m)

    def wait(self, req_opcode, timeout=1.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            r = self.recv(end - time.monotonic())
            if r is None:
                return None
            if r.req_opcode == req_opcode and r.seq == self.expected:
                return r
        return None

    def simple(self, opcode, text="", offset=0, size=None, session=0):
        data = text.encode() if isinstance(text, str) else text
        for attempt in range(4):
            if attempt:
                self.expected -= 2
            self.request(opcode, data, offset, size, session)
            r = self.wait(opcode)
            if r is not None:
                nak = r.nak()
                self.note(
                    FTP_OPS.get(opcode, str(opcode)),
                    text if isinstance(text, str) else len(text),
                    FTP_OPS.get(r.opcode, str(r.opcode)),
                    r.size,
                    nak,
                )
                return r
        self.note(
            FTP_OPS.get(opcode, str(opcode)),
            text if isinstance(text, str) else len(text),
            "timeout",
        )
        return None

    def list_dir(self, path):
        op = 16
        entries = []
        offset = 0
        retries = 0
        while True:
            self.request(op, path.encode(), offset, None)
            r = self.wait(op)
            if r is None:
                retries += 1
                if retries > 3:
                    self.note("list", path, "timeout")
                    return None
                self.expected -= 2
                continue
            if r.opcode == 128:
                parts = r.data[: r.size].split(b"\0")
                for e in parts[:-1] if parts and parts[-1] == b"" else parts:
                    entries.append(e.decode(errors="replace"))
                    offset += 1
                continue
            code = r.data[0] if r.size else None
            if code == 6:
                self.note(FTP_OPS.get(op, str(op)), path, "EOF", len(entries))
                return entries
            if op == 16 and code in (7, 1):
                self.note(FTP_OPS.get(op, str(op)), path, "unsupported", code)
                op = 3
                entries = []
                offset = 0
                continue
            self.note(FTP_OPS.get(op, str(op)), path, "Nak", r.nak())
            return None

    def download(self, path, drop=None, limit=None):
        """OpenFileRO, BurstReadFile until EOF, ReadFile for the holes, ResetSessions (QGC's download)."""
        r = self.simple(4, path)
        if r is None or r.opcode != 128:
            return None, {"open": None if r is None else r.nak()}
        size = struct.unpack("<I", r.data[:4])[0]
        info = {
            "size": size,
            "bursts": 0,
            "packets": 0,
            "burst_complete_offsets": [],
            "dropped": None,
            "holes": [],
        }
        buf = bytearray(size)
        have = 0
        expected_offset = 0
        missing = []
        dropped = False
        seen = 0
        retries = 0
        target = size if limit is None else min(size, limit)
        while True:
            if expected_offset >= target and limit is not None:
                break
            self.request(15, b"", expected_offset, FTP_DATA)
            info["bursts"] += 1
            done = False
            while True:
                rr = self.recv(1.0)
                if rr is None:
                    retries += 1
                    if retries > 3:
                        info["error"] = "timeout"
                        return None, info
                    self.expected -= 2
                    break
                if rr.req_opcode != 15:
                    continue
                if rr.opcode == 128:
                    if rr.seq < self.expected:
                        continue
                    info["packets"] += 1
                    seen += 1
                    if drop is not None and not dropped and seen == drop:
                        dropped = True
                        info["dropped"] = rr.offset
                        self.expected = rr.seq + 1
                        continue
                    if rr.offset != expected_offset:
                        if rr.offset > expected_offset:
                            missing.append(
                                [expected_offset, rr.offset - expected_offset]
                            )
                        else:
                            continue
                    buf[rr.offset : rr.offset + rr.size] = rr.data[: rr.size]
                    have += rr.size
                    expected_offset = rr.offset + rr.size
                    if rr.burst_complete:
                        info["burst_complete_offsets"].append(expected_offset)
                        self.expected = rr.seq
                        break
                    self.expected = rr.seq + 1
                    if limit is not None and expected_offset >= target:
                        done = True
                        break
                else:
                    code = rr.data[0] if rr.size else None
                    if code == 6:
                        if rr.seq != self.expected:
                            self.expected = rr.seq
                            break
                        info["eof_burst_complete"] = rr.burst_complete
                        done = True
                        break
                    info["error"] = rr.nak()
                    return None, info
            if done:
                break
        if limit is not None:
            self.recv(0.5)
            self.expected += 0
        for off, n in missing:
            info["holes"].append([off, n])
            while n > 0:
                k = min(FTP_DATA, n)
                r = self.simple(5, b"", off, k)
                if r is None or r.opcode != 128 or r.offset != off:
                    info["error"] = "fill"
                    return None, info
                buf[off : off + r.size] = r.data[: r.size]
                have += r.size
                off += r.size
                n -= r.size
        self.simple(2)
        info["complete"] = have >= target
        return bytes(buf[:target]), info


def decode_pck(data):
    magic, num, total = struct.unpack("<HHH", data[:6])
    with_defaults = magic == 0x671C
    out = []
    prev = b""
    i = 6
    while i < len(data) and len(out) < num:
        if data[i] == 0:
            i += 1
            continue
        ptype = data[i] & 0x0F
        flags = data[i] >> 4
        common = data[i + 1] & 0x0F
        nlen = (data[i + 1] >> 4) + 1
        name = prev[:common] + data[i + 2 : i + 2 + nlen]
        i += 2 + nlen
        vlen = {1: 1, 2: 2, 3: 4, 4: 4}[ptype]
        fmt = {1: "<b", 2: "<h", 3: "<i", 4: "<f"}[ptype]
        value = struct.unpack(fmt, data[i : i + vlen])[0]
        i += vlen
        default = None
        if flags & 1:
            default = struct.unpack(fmt, data[i : i + vlen])[0]
            i += vlen
        out.append((name.decode(), ptype, value, default))
        prev = name
    return {
        "magic": magic,
        "num": num,
        "total": total,
        "with_defaults": with_defaults,
        "params": out,
    }


def cstr(raw):
    return raw.split(b"\0")[0].decode(errors="replace")


def request_metadata(q, msg_id, msg_type):
    """pymavlink 2.4.50 has neither message, so they arrive as UNKNOWN_<id> and are decoded from the payload."""
    ack, m = q.request_message(msg_id, f"UNKNOWN_{msg_id}")
    if m is None:
        return {"ack": ack}
    raw = bytes(m.data)
    p = raw[10 : 10 + raw[1]] + bytes(212)
    if msg_type == "COMPONENT_METADATA":
        _t, crc = struct.unpack("<II", p[:8])
        return {"ack": ack, "uri": cstr(p[8:108]), "file_crc": crc}
    _t, crc, pcrc = struct.unpack("<III", p[:12])
    return {
        "ack": ack,
        "uri": cstr(p[12:112]),
        "file_crc": crc,
        "peripherals_uri": cstr(p[112:212]),
        "peripherals_crc": pcrc,
    }


def ftp_metadata(q, out, ftp):
    import lzma

    meta = request_metadata(q, 397, "COMPONENT_METADATA")
    out["component_metadata"] = meta
    out["component_information"] = request_metadata(q, 395, "COMPONENT_INFORMATION")
    uri = meta.get("uri")
    if not uri or not uri.startswith("mftp://"):
        return
    raw, info = ftp.download(uri[len("mftp://") :])
    general = {"download": info}
    if raw is None:
        out["general"] = general
        return
    text = lzma.decompress(raw) if uri.endswith(".xz") else raw
    general["crc_matches"] = crc32part(text) == meta["file_crc"]
    doc = json.loads(text)
    general["version"] = doc.get("version")
    types = []
    for t in doc.get("metadataTypes", []):
        entry = {"type": t["type"], "uri": t["uri"], "fileCrc": t.get("fileCrc")}
        if t["uri"].startswith("mftp://"):
            data, info = ftp.download(t["uri"][len("mftp://") :])
            entry["size"] = info.get("size")
            if data is not None:
                entry["crc_matches"] = crc32part(data) == t.get("fileCrc")
                body = lzma.decompress(data) if t["uri"].endswith(".xz") else data
                if t["type"] == 1:
                    entry["parameters"] = len(json.loads(body).get("parameters", []))
        types.append(entry)
    general["types"] = types
    out["general"] = general


def ftp_params(q, out, ftp, classic):
    data, info = ftp.download("@PARAM/param.pck?withdefaults=1")
    res = {"download": {k: v for k, v in info.items() if k != "burst_complete_offsets"}}
    if data is not None:
        pck = decode_pck(data)
        params = pck["params"]
        res.update(
            {
                "magic": hex(pck["magic"]),
                "num": pck["num"],
                "total": pck["total"],
                "decoded": len(params),
                "sorted": [p[0] for p in params] == sorted(p[0] for p in params),
                "sample": {
                    p[0]: [p[2], p[3]]
                    for p in params
                    if p[0]
                    in (
                        "MPC_XY_CRUISE",
                        "NAV_DLL_ACT",
                        "MIS_TAKEOFF_ALT",
                        "SYS_AUTOSTART",
                        "MAV_TYPE",
                        "BAT1_N_CELLS",
                    )
                },
                "value_differs_from_default": {
                    p[0]: [p[2], p[3]]
                    for p in sorted(params)
                    if p[3] is not None and p[2] != p[3]
                },
            }
        )
        if classic:
            by_name = {n: v for (n, t, v) in classic.values()}
            mism = [
                p[0]
                for p in params
                if p[0] in by_name
                and not (
                    p[2] == by_name[p[0]]
                    or (
                        isinstance(p[2], float)
                        and abs(p[2] - by_name[p[0]]) <= 1e-6 * max(1.0, abs(p[2]))
                    )
                )
            ]
            res["matches_param_values"] = {
                "compared": sum(1 for p in params if p[0] in by_name),
                "mismatched": mism,
            }
        part, info = ftp.download("@PARAM/param.pck?start=10&count=5")
        res["range_10_5"] = (
            None if part is None else [p[0] for p in decode_pck(part)["params"]]
        )
    out["param_pck"] = res


def ftp_probes(q, out, ftp):
    p = {}
    r = ftp.simple(4, "no/such/file")
    p["open_missing"] = r.nak() if r else None
    r = ftp.simple(5, b"", 0, 10)
    p["read_no_session"] = r.nak() if r else None
    r = ftp.simple(42)
    p["unknown_opcode"] = r.nak() if r else None
    r = ftp.simple(4, "../etc")
    p["traversal"] = r.nak() if r else None
    r = ftp.simple(6, "etc/x")
    p["create_outside_storage"] = r.nak() if r else None
    r = ftp.simple(14, "etc/extras/component_general.json.xz")
    p["crc32_general"] = (
        None if r is None else (r.nak() or struct.unpack("<I", r.data[:4])[0])
    )
    r = ftp.simple(4, "etc/extras/component_general.json.xz")
    p["open_ack_size"] = None if r is None else r.size
    seq = ftp.expected - 1
    ftp.request(4, b"etc/extras/component_general.json.xz", seq=seq)
    rr = ftp.recv(1.0)
    p["resent_open_reply"] = (
        None if rr is None else [FTP_OPS.get(rr.opcode), rr.seq == seq + 1]
    )
    r = ftp.simple(1)
    p["terminate"] = None if r is None else FTP_OPS.get(r.opcode, str(r.opcode))
    r = ftp.simple(1)
    p["terminate_again"] = r.nak() if r else None
    w = {}
    r = ftp.simple(9, "fs/qgc_dir")
    w["mkdir"] = r.nak() if r else None
    r = ftp.simple(9, "fs/qgc_dir")
    w["mkdir_again"] = r.nak() if r else None
    r = ftp.simple(5, b"", 0, 10)
    w["read_no_session_after_eexist"] = r.nak() if r else None
    r = ftp.simple(6, "fs/qgc_dir/a.txt")
    w["create"] = r.nak() if r else None
    r = ftp.simple(7, b"hello world", 0)
    w["write"] = None if r is None else (r.nak() or struct.unpack("<I", r.data[:4])[0])
    ftp.simple(1)
    r = ftp.simple(14, "fs/qgc_dir/a.txt")
    w["crc32"] = None if r is None else (r.nak() or struct.unpack("<I", r.data[:4])[0])
    w["crc32_expected"] = crc32part(b"hello world")
    r = ftp.simple(12, "fs/qgc_dir/a.txt", 5)
    w["truncate"] = r.nak() if r else None
    r = ftp.simple(13, b"fs/qgc_dir/a.txt\0fs/qgc_dir/b.txt")
    w["rename"] = r.nak() if r else None
    w["listing"] = ftp.list_dir("fs/qgc_dir")
    r = ftp.simple(11, "fs/qgc_dir/b.txt")
    w["open_wo_size"] = (
        None if r is None else (r.nak() or struct.unpack("<I", r.data[:4])[0])
    )
    ftp.simple(1)
    r = ftp.simple(10, "fs/qgc_dir")
    w["rmdir_not_empty"] = r.nak() if r else None
    r = ftp.simple(8, "fs/qgc_dir/b.txt")
    w["remove"] = r.nak() if r else None
    r = ftp.simple(8, "fs/qgc_dir/b.txt")
    w["remove_again"] = r.nak() if r else None
    r = ftp.simple(10, "fs/qgc_dir")
    w["rmdir"] = r.nak() if r else None
    r = ftp.simple(3, "no_such_dir")
    w["list_missing_after_errors"] = r.nak() if r else None
    p["writes"] = w
    out["ftp_probes"] = p


def ftp_logs(q, out, ftp):
    res = {}
    root = ftp.list_dir("@MAV_LOG")
    res["root"] = (
        None if root is None else sorted(e[0] + str(len(e.split("\t"))) for e in root)
    )
    dirs = sorted(e[1:].split("\t")[0] for e in (root or []) if e.startswith("D"))
    logs = []
    for d in dirs:
        for e in ftp.list_dir(f"@MAV_LOG/{d}") or []:
            if e.startswith("F") and e[1:].split("\t")[0].endswith(".ulg"):
                fields = e[1:].split("\t")
                logs.append((d, fields[0], int(fields[1]), len(fields)))
    res["logs"] = len(logs)
    res["entry_fields"] = sorted({n for (_d, _f, _s, n) in logs})
    if logs:
        d, f, size, _n = sorted(logs)[-1]
        data, info = ftp.download(f"@MAV_LOG/{d}/{f}", drop=3, limit=LOG_LIMIT)
        res["listed_size"] = size
        res["download"] = {
            k: v for k, v in info.items() if k not in ("burst_complete_offsets",)
        }
        res["burst_complete_count"] = len(info.get("burst_complete_offsets", []))
        if data is not None:
            res["ulog_magic"] = data[:7] == b"ULog\x01\x12\x35"
            res["bytes"] = len(data)
            res["crc32"] = crc32part(data[:65536])
            ftp_head = data[:4096]
            res["log_protocol"] = log_protocol(q, size, ftp_head)
    out["logs"] = res


def log_protocol(q, ftp_size, ftp_head):
    res = {}
    q.m.mav.log_request_list_send(q.sysid, 1, 0, 0xFFFF)
    entries = {}
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        m = q.recv(["LOG_ENTRY"], 0.5)
        if m is None:
            if entries:
                break
            continue
        entries[m.id] = [m.size, m.num_logs, m.last_log_num, m.time_utc > 0]
        if len(entries) == m.num_logs:
            break
    res["entries"] = {str(k): v for k, v in sorted(entries.items())}
    if not entries:
        return res
    matches = []
    for log_id in sorted(entries):
        got = bytearray()
        q.m.mav.log_request_data_send(q.sysid, 1, log_id, 0, 4096)
        end = time.monotonic() + 5.0
        frames = 0
        while time.monotonic() < end and len(got) < 4096:
            m = q.recv(["LOG_DATA"], 1.0)
            if m is None:
                break
            if m.id != log_id or m.ofs != len(got):
                continue
            frames += 1
            got += bytes(m.data[: m.count])
        res["frames"] = frames
        res["bytes"] = len(got)
        if bytes(got[: len(ftp_head)]) == ftp_head:
            matches.append(log_id)
    res["ftp_log_found_by_id"] = len(matches) == 1
    q.m.mav.log_request_end_send(q.sysid, 1)
    q.m.mav.log_request_data_send(q.sysid, 1, 999, 0, 90)
    res["bad_id_silent"] = q.recv(["LOG_DATA"], 1.0) is None
    return res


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
    ap.add_argument("--ftp", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    q = Qgc(a.listen, a.sysid, not a.quiet)
    out = OUT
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
    ftp = Ftp(q, [])
    if a.ftp:
        out["ftp_trace"] = ftp.trace
    if a.ftp:
        ftp_metadata(q, out, ftp)
    else:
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
    if a.ftp:
        ftp_params(q, out, ftp, values)
        ftp_probes(q, out, ftp)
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
            out["arm"] = q.command(
                mavlink.MAV_CMD_COMPONENT_ARM_DISARM, [1, 0, 0, 0, 0, 0, 0]
            )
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
    if a.ftp:
        q.recv(None, 3.0)
        ftp_logs(q, out, ftp)
    out["statustext"] = q.log["statustext"]
    out["acks"] = q.log["acks"]
    out["modes"] = q.log["modes"]
    out["wall_s"] = round(time.monotonic() - t0, 2)
    print(json.dumps(out, indent=1))


OUT = {}
try:
    main()
except BaseException:
    if "wall_s" not in OUT:
        OUT["error"] = True
        print(json.dumps(OUT, indent=1))
    raise
