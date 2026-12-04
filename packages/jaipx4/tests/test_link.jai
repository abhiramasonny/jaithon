#: The MAVLink link's protocols over loopback UDP (ephemeral ports), as PX4's mavlink module runs them: the
#: parameter list with `_HASH_CHECK`, PARAM_SET of int and float parameters, the mission upload with a lost item
#: re-requested after the 250 ms retry, download, cancel and clear, commands routed to the vehicle with their acks.
from std.test import assert_eq, assert_true, assert_false
from std.net import UdpSocket
from std.time import monotonic_ns
import jaipx4.mavlink as mav
from jaipx4.mavlink import Message
from jaipx4.mavlink_link import MavlinkLink, Vehicle, MODE_NORMAL
from jaipx4.paramstore import ParamStore
from jaipx4.topics import VehicleCommand, MissionItem

class FakeVehicle extends Vehicle {
    pub var p: ParamStore
    pub var t: int
    pub var commands: list[VehicleCommand]
    pub var missions: list[list[MissionItem]]
    pub var gcs_seen: int

    pub fn init(self) {
        self.p = ParamStore()
        self.t = 1000000
        self.commands = []
        self.missions = [[], [], []]
        self.gcs_seen = 0
    }

    pub fn now(self) -> int { return self.t }

    pub fn params(self) -> ParamStore { return self.p }

    pub fn command(self, cmd: VehicleCommand) -> void { self.commands.push(cmd) }

    pub fn gcs_heartbeat(self, now: int) -> void { self.gcs_seen += 1 }

    pub fn mission_items(self, mission_type: int) -> list[MissionItem] {
        return self.missions[mission_type]
    }

    pub fn store_mission(self, mission_type: int, items: list[MissionItem], current: int) -> int {
        self.missions[mission_type] = items
        return 0
    }

    pub fn telemetry(self, name: str) -> dict[str, any]? {
        if name == "HEARTBEAT" {
            return {
                "custom_mode": 0,
                "type": 2,
                "autopilot": 12,
                "base_mode": 1,
                "system_status": 3,
                "mavlink_version": 3,
            }
        }
        return null
    }
}

class Gs {
    pub var sock: UdpSocket
    pub var parser: mav.Parser
    pub var port: int
    pub var seq: int
    pub var sent: int
    pub var got: int

    pub fn init(self) {
        self.sock = UdpSocket()
        self.sock.bind("127.0.0.1", 0)
        self.port = self.sock.local_addr()[1]
        self.parser = mav.Parser()
        self.seq = 0
        self.sent = 0
        self.got = 0
    }

    pub fn send(self, link_port: int, name: str, fields: dict[str, any]) -> void {
        let f = mav.encode(name, fields, self.seq, 255, 190)
        self.seq = self.seq + 1 & 0xFF
        self.sent += 1
        let _n = self.sock.send_to(f, "127.0.0.1", link_port)
    }

    #: Messages from the link until `expected` have arrived in all, or ten seconds of wall time pass.
    pub fn read(self, expected: int) -> list[Message] {
        let out: list[Message] = []
        let deadline = monotonic_ns() + 10_000_000_000
        loop {
            let got = self.sock.try_recv_from(65535, 0.0)
            if got is null {
                if self.got >= expected or monotonic_ns() > deadline { break }
                continue
            }
            let (data, _h, _p) = got
            for m in self.parser.feed(data) {
                self.got += 1
                out.push(m)
            }
        }
        return out
    }
}

#: Steps of 4 ms sim time. Each step first takes every datagram already sent the other way, so loopback delivery
#: latency under load never shifts protocol timing against sim time.
fn _pump(link: MavlinkLink, v: FakeVehicle, gs: Gs, steps: int) -> list[Message] {
    let out: list[Message] = []
    for _k in 0..steps {
        let deadline = monotonic_ns() + 10_000_000_000
        link.receive()
        while link.received < gs.sent and monotonic_ns() < deadline { link.receive() }
        link.update(v.t)
        v.t += 4000
        for m in gs.read(link.sent) { out.push(m) }
    }
    return out
}

fn _pump_until(
    link: MavlinkLink,
    v: FakeVehicle,
    gs: Gs,
    done: fn(list[Message]) -> bool
) -> list[Message] {
    let out: list[Message] = []
    let deadline = monotonic_ns() + 10_000_000_000
    loop {
        for m in _pump(link, v, gs, 1) { out.push(m) }
        if done(out) or monotonic_ns() > deadline { return out }
    }
    return out
}

fn _has_ack(msgs: list[Message], command: int) -> bool {
    for m in msgs {
        if m.name == "COMMAND_ACK" and m.int_of("command") == command { return true }
    }
    return false
}

fn _setup() -> tuple[MavlinkLink, FakeVehicle, Gs] {
    let v = FakeVehicle()
    let gs = Gs()
    let link = MavlinkLink(v, 0, gs.port, MODE_NORMAL)
    return (link, v, gs)
}

fn _item(seq: int) -> dict[str, any] {
    return {
        "seq": seq,
        "frame": 6,
        "command": 16,
        "autocontinue": 1,
        "param2": 1.0,
        "x": 473979710 + seq * 100,
        "y": 85461637,
        "z": 5.0,
        "target_system": 1,
        "target_component": 1,
        "mission_type": 0,
    }
}

fn test_param_list_with_hash_and_sets() -> void {
    let (link, v, gs) = _setup()
    gs.send(link.local_port, "HEARTBEAT", {"type": 6})
    let _early = _pump(link, v, gs, 2)
    assert_eq(
        v.gcs_seen,
        0,
        "a heartbeat within the first HEARTBEAT_TIMEOUT_US of boot is not checked yet"
    )
    v.t = 3000000
    gs.send(
        link.local_port,
        "HEARTBEAT",
        {"type": 6, "autopilot": 8, "system_status": 4, "mavlink_version": 3}
    )
    gs.send(link.local_port, "PARAM_REQUEST_LIST", {"target_system": 1, "target_component": 1})
    let msgs = _pump(link, v, gs, 40)
    assert_true(v.gcs_seen >= 1)
    var names: dict[str, int] = {}
    var hash = -1
    var heartbeats = 0
    for m in msgs {
        if m.name == "HEARTBEAT" { heartbeats += 1 }
        if m.name != "PARAM_VALUE" { continue }
        let name: str = m.get("param_id")
        if name == "_HASH_CHECK" {
            let raw: list[any] = __prim__.bytes_unpack("I", m.payload.slice(0, 4), 0, 0)
            hash = raw[0]
        } else {
            names[name] = m.int_of("param_index")
            assert_eq(m.int_of("param_count"), 1006)
        }
    }
    assert_eq(names.len(), 1006)
    assert_eq(names["ADSB_CALLSIGN_1"], 0)
    assert_eq(hash, v.p.hash())
    assert_true(heartbeats >= 1)
    gs.send(
        link.local_port,
        "PARAM_SET",
        {
            "target_system": 1,
            "target_component": 1,
            "param_id": "MPC_XY_CRUISE",
            "param_value": 7.5,
            "param_type": 9,
        }
    )
    let raw: list[any] = __prim__.bytes_unpack("f", __prim__.bytes_pack(0, "i", [1]), 0, 0)
    gs.send(
        link.local_port,
        "PARAM_SET",
        {
            "target_system": 1,
            "target_component": 1,
            "param_id": "NAV_DLL_ACT",
            "param_value": raw[0],
            "param_type": 6,
        }
    )
    gs.send(
        link.local_port,
        "PARAM_REQUEST_READ",
        {"target_system": 1, "target_component": 1, "param_id": "", "param_index": 3}
    )
    let echo = _pump(link, v, gs, 3)
    assert_eq(v.p.get("MPC_XY_CRUISE"), 7.5)
    assert_eq(v.p.get_int("NAV_DLL_ACT"), 1)
    var echoed = 0
    for m in echo {
        if m.name == "PARAM_VALUE" { echoed += 1 }
    }
    assert_eq(echoed, 3)
    link.close()
}

fn test_mission_upload_retries_a_lost_item() -> void {
    let (link, v, gs) = _setup()
    gs.send(link.local_port, "HEARTBEAT", {"type": 6})
    let _h = _pump(link, v, gs, 2)
    gs.send(
        link.local_port,
        "MISSION_COUNT",
        {"target_system": 1, "target_component": 1, "count": 3, "mission_type": 0}
    )
    var requests: list[int] = []
    var ack = -1
    var dropped = false
    for _k in 0..200 {
        for m in _pump(link, v, gs, 1) {
            if m.name == "MISSION_REQUEST_INT" {
                let seq = m.int_of("seq")
                requests.push(seq)
                if seq == 1 and not dropped {
                    dropped = true
                } else {
                    gs.send(link.local_port, "MISSION_ITEM_INT", _item(seq))
                }
            } elif m.name == "MISSION_ACK" {
                ack = m.int_of("type")
            }
        }
        if ack >= 0 { break }
    }
    assert_eq(ack, 0)
    assert_eq(requests, [0, 1, 1, 2])
    assert_eq(v.missions[0].len(), 3)
    assert_eq(v.missions[0][2].x, 473979910)
    assert_true(link.crc[0] != 0)
    gs.send(
        link.local_port,
        "MISSION_REQUEST_LIST",
        {"target_system": 1, "target_component": 1, "mission_type": 0}
    )
    var count = -1
    var items: list[int] = []
    for _k in 0..20 {
        for m in _pump(link, v, gs, 1) {
            if m.name == "MISSION_COUNT" {
                count = m.int_of("count")
                assert_eq(m.int_of("opaque_id"), link.crc[0])
                gs.send(
                    link.local_port,
                    "MISSION_REQUEST_INT",
                    {"target_system": 1, "target_component": 1, "seq": 0, "mission_type": 0}
                )
            } elif m.name == "MISSION_ITEM_INT" {
                let seq = m.int_of("seq")
                items.push(m.int_of("x"))
                if seq + 1 < count {
                    gs.send(
                        link.local_port,
                        "MISSION_REQUEST_INT",
                        {
                            "target_system": 1,
                            "target_component": 1,
                            "seq": seq + 1,
                            "mission_type": 0,
                        }
                    )
                } else {
                    gs.send(
                        link.local_port,
                        "MISSION_ACK",
                        {"target_system": 1, "target_component": 1, "type": 0, "mission_type": 0}
                    )
                }
            }
        }
    }
    assert_eq(count, 3)
    assert_eq(items, [473979710, 473979810, 473979910])
    gs.send(
        link.local_port,
        "MISSION_CLEAR_ALL",
        {"target_system": 1, "target_component": 1, "mission_type": 0}
    )
    let cleared = _pump(link, v, gs, 2)
    assert_eq(v.missions[0].len(), 0)
    var clear_ack = false
    for m in cleared {
        if m.name == "MISSION_ACK" and m.int_of("type") == 0 { clear_ack = true }
    }
    assert_true(clear_ack)
    link.close()
}

fn test_cancelled_upload_keeps_the_old_mission_and_times_out() -> void {
    let (link, v, gs) = _setup()
    v.missions[0] = [MissionItem()]
    gs.send(link.local_port, "HEARTBEAT", {"type": 6})
    let _h = _pump(link, v, gs, 2)
    gs.send(
        link.local_port,
        "MISSION_COUNT",
        {"target_system": 1, "target_component": 1, "count": 4, "mission_type": 0}
    )
    let _r = _pump(link, v, gs, 3)
    gs.send(
        link.local_port,
        "MISSION_ACK",
        {"target_system": 1, "target_component": 1, "type": 15, "mission_type": 0}
    )
    let after = _pump(link, v, gs, 200)
    assert_eq(v.missions[0].len(), 1)
    var requests = 0
    for m in after {
        if m.name == "MISSION_REQUEST_INT" { requests += 1 }
    }
    assert_eq(requests, 0)
    gs.send(
        link.local_port,
        "MISSION_COUNT",
        {"target_system": 1, "target_component": 1, "count": 2, "mission_type": 0}
    )
    var timeouts = 0
    for m in _pump(link, v, gs, 1600) {
        if m.name == "STATUSTEXT" {
            let text: str = m.get("text")
            if text.starts_with("Mission sync timeout") { timeouts += 1 }
        }
    }
    assert_eq(timeouts, 1)
    link.close()
}

fn test_commands_reach_the_vehicle_and_set_mode_maps_to_do_set_mode() -> void {
    let (link, v, gs) = _setup()
    gs.send(link.local_port, "HEARTBEAT", {"type": 6})
    let _h = _pump(link, v, gs, 2)
    gs.send(
        link.local_port,
        "COMMAND_LONG",
        {"target_system": 1, "target_component": 1, "command": 400, "param1": 1.0}
    )
    gs.send(
        link.local_port,
        "COMMAND_INT",
        {
            "target_system": 1,
            "target_component": 1,
            "command": 192,
            "x": 473979710,
            "y": 85461637,
            "z": 10.0,
        }
    )
    gs.send(
        link.local_port,
        "SET_MODE",
        {"target_system": 1, "base_mode": 1, "custom_mode": 4 << 16 | 4 << 24}
    )
    gs.send(
        link.local_port,
        "COMMAND_LONG",
        {"target_system": 1, "target_component": 1, "command": 512, "param1": 300.0}
    )
    let msgs = _pump_until(link, v, gs, fn(ms: list[Message]) -> bool {
        return v.commands.len() >= 3 and _has_ack(ms, 512)
    })
    assert_eq(v.commands.len(), 3)
    assert_eq(v.commands[0].command, 400)
    assert_true(v.commands[0].from_external)
    assert_eq(v.commands[0].source_component, 190)
    assert_eq(v.commands[1].param5, 47.397971)
    assert_eq(v.commands[2].command, 176)
    assert_eq(v.commands[2].param2, 4.0)
    assert_eq(v.commands[2].param3, 4.0)
    var unsupported = false
    for m in msgs {
        if m.name == "COMMAND_ACK" and m.int_of("command") == 512 {
            unsupported = m.int_of("result") == 3
        }
    }
    assert_true(unsupported)
    link.ack(400, 0, 255, 190)
    let acks = _pump_until(link, v, gs, |ms| _has_ack(ms, 400))
    assert_true(_has_ack(acks, 400))
    link.close()
}

#: mavlink_receiver's MAV_CMD_INJECT_FAILURE gate: denied by the link while SYS_FAILURE_EN is 0, else passed on
#: with no link ack (the failure injection manager answers).
fn test_inject_failure_is_gated_by_sys_failure_en() -> void {
    let (link, v, gs) = _setup()
    gs.send(link.local_port, "HEARTBEAT", {"type": 6})
    let _h = _pump(link, v, gs, 2)
    let _s = v.p.set("SYS_FAILURE_EN", 0.0)
    let cmd: dict[str, any] = {
        "target_system": 1,
        "target_component": 1,
        "command": 420,
        "param1": 4.0,
        "param2": 1.0,
        "param3": 1.0,
    }
    gs.send(link.local_port, "COMMAND_LONG", cmd)
    let denied = _pump_until(link, v, gs, |ms| _has_ack(ms, 420))
    var result = -1
    for m in denied {
        if m.name == "COMMAND_ACK" and m.int_of("command") == 420 { result = m.int_of("result") }
    }
    assert_eq(result, 2)
    assert_eq(v.commands.len(), 0)
    let _e = v.p.set("SYS_FAILURE_EN", 1.0)
    gs.send(link.local_port, "COMMAND_LONG", cmd)
    let passed = _pump_until(link, v, gs, fn(ms: list[Message]) -> bool {
        return v.commands.len() > 0
    })
    assert_false(_has_ack(passed, 420))
    assert_eq(v.commands[0].command, 420)
    assert_eq(v.commands[0].param3, 1.0)
    link.close()
}
