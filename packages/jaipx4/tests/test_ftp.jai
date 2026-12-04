#: MAVLink FTP, `@PARAM/param.pck` and the log protocol as PX4 serves them: listings with skip entries, a burst read
#: with a lost packet recovered by ReadFile, CRC32, NAK codes with PX4's sticky errno, the resend cache, the packed
#: parameter download decoded independently, a packed upload, and LOG_REQUEST_LIST/DATA, in process and over loopback.
from std.test import assert_eq, assert_true, assert_false
import std.io as io
import std.os as os
from std.net import UdpSocket
import jaipx4.mavlink as mav
from jaipx4.mavlink import Message
from jaipx4.mavlink_link import MavlinkLink, Vehicle, MODE_NORMAL
from jaipx4.paramstore import ParamStore, crc32part
from jaipx4.ftp import MavlinkFtp
from jaipx4.param_pck import RUNTIME_DEFAULTS
from jaipx4.log_handler import LogHandler
from jaipx4.metadata import Metadata, install

class Reply {
    pub var seq: int
    pub var session: int
    pub var opcode: int
    pub var size: int
    pub var req_opcode: int
    pub var burst_complete: int
    pub var offset: int
    pub var data: list[int]
    pub var target_system: int

    pub fn init(self, fields: dict[str, any]) {
        let p: list[int] = fields["payload"].to_list()
        self.seq = p[0] | p[1] << 8
        self.session = p[2]
        self.opcode = p[3]
        self.size = p[4]
        self.req_opcode = p[5]
        self.burst_complete = p[6]
        self.offset = p[8] | p[9] << 8 | p[10] << 16 | p[11] << 24
        self.data = p.slice(12, 12 + self.size)
        self.target_system = fields["target_system"]
    }

    pub fn u32(self) -> int {
        return self.data[0] | self.data[1] << 8 | self.data[2] << 16 | self.data[3] << 24
    }
}

fn _payload(seq: int, opcode: int, data: list[int], offset: int = 0, size: int = -1) -> bytes {
    let n = if size < 0 { data.len() } else { size }
    let p: list[int] = [
        seq & 0xFF,
        seq >> 8,
        0,
        opcode,
        n,
        0,
        0,
        0,
        offset & 0xFF,
        offset >> 8 & 0xFF,
        offset >> 16 & 0xFF,
        offset >> 24 & 0xFF,
    ]
    p.extend(data)
    while p.len() < 251 { p.push(0) }
    return bytes(p)
}

class Client {
    pub var ftp: MavlinkFtp
    pub var seq: int
    pub var now: int

    pub fn init(self, ftp: MavlinkFtp) {
        self.ftp = ftp
        self.seq = 0
        self.now = 1000000
    }

    pub fn ask(self, opcode: int, text: str = "", offset: int = 0, size: int = -1) -> Reply {
        return self.raw(opcode, text.to_bytes().to_list(), offset, size)
    }

    pub fn raw(self, opcode: int, data: list[int], offset: int = 0, size: int = -1) -> Reply {
        self.seq += 1
        let out = self.ftp.handle(
            1,
            1,
            _payload(self.seq, opcode, data, offset, size),
            255,
            190,
            self.now
        )
        assert_eq(out.len(), 1)
        let r = Reply(out[0])
        assert_eq(r.seq, self.seq + 1)
        assert_eq(r.req_opcode, opcode)
        assert_eq(r.target_system, 255)
        self.seq += 1
        return r
    }
}

fn _root(tag: str) -> str {
    let root = f"{os.temp_dir()}/jaipx4-ftp-{tag}-{os.pid()}"
    let _rm = os.run(["rm", "-rf", root])
    __prim__.io_mkdir(f"{root}/fs/log/2026-12-03", true)
    __prim__.io_mkdir(f"{root}/etc/extras", true)
    return root
}

fn _names(r: Reply) -> list[str] {
    let out: list[str] = []
    var start = 0
    for k in 0..r.data.len() {
        if r.data[k] == 0 {
            out.push(__prim__.str_decode(bytes(r.data.slice(start, k))))
            start = k + 1
        }
    }
    return out
}

fn test_list_open_read_crc_and_naks() -> void {
    let root = _root("basic")
    let content: list[int] = []
    for k in 0..1000 { content.push(k * 7 & 0xFF) }
    io.write_bytes(f"{root}/etc/extras/data.bin", bytes(content))
    let c = Client(MavlinkFtp(root, ParamStore()))
    let listing = c.ask(3, "etc/extras")
    assert_eq(listing.opcode, 128)
    assert_eq(_names(listing), ["S", "S", "Fdata.bin\t1000"])
    let more = c.ask(3, "etc/extras", 3)
    assert_eq(more.opcode, 129)
    assert_eq(more.data, [6])
    let timed = c.ask(16, "@MAV_LOG")
    assert_eq(_names(timed)[2].split("\t").len(), 3)
    assert_true(_names(timed)[2].starts_with("D2026-12-03\t0\t"))
    let crc = c.ask(14, "etc/extras/data.bin")
    assert_eq(crc.u32(), crc32part(content, 0))
    let opened = c.ask(4, "etc/extras/data.bin")
    assert_eq(opened.opcode, 128)
    assert_eq(opened.size, 4)
    assert_eq(opened.u32(), 1000)
    let read = c.ask(5, "", 990, 239)
    assert_eq(read.data, content.slice(990, 1000))
    let eof = c.ask(5, "", 1000, 239)
    assert_eq(eof.data, [6])
    assert_eq(c.ask(1).opcode, 128)
    assert_eq(c.ask(1).data, [4])
    assert_eq(c.ask(4, "no/such").data, [10])
    assert_eq(c.ask(42).data, [7])
    assert_eq(c.ask(4, "../etc").data, [9])
    assert_eq(c.ask(6, "etc/new").data, [9])
    assert_eq(c.ask(3, "missing").data, [10])
    assert_eq(c.ask(9, "fs/d").opcode, 128)
    assert_eq(c.ask(9, "fs/d").data, [8])
    assert_eq(c.ask(5, "", 0, 10).data, [8])
    assert_eq(c.ask(3, "fs/d", 2).data, [6])
    assert_eq(c.ask(5, "", 0, 10).data, [4])
    assert_eq(c.ask(6, "fs/d/a.txt").opcode, 128)
    assert_eq(c.raw(7, "hello world".to_bytes().to_list()).u32(), 11)
    assert_eq(c.ask(1).opcode, 128)
    assert_eq(c.ask(12, "fs/d/a.txt", 5).opcode, 128)
    assert_eq(c.raw(13, "fs/d/a.txt\0fs/d/b.txt".to_bytes().to_list()).opcode, 128)
    assert_eq(io.read_bytes(f"{root}/fs/d/b.txt").to_list(), "hello".to_bytes().to_list())
    assert_eq(c.ask(10, "fs/d").data, [2, 66])
    assert_eq(c.ask(8, "fs/d/b.txt").opcode, 128)
    assert_eq(c.ask(8, "fs/d/b.txt").data, [10])
    assert_eq(c.ask(10, "fs/d").opcode, 128)
    let _rm = os.run(["rm", "-rf", root])
}

fn test_resend_cache_and_invalid_size() -> void {
    let root = _root("resend")
    io.write_bytes(f"{root}/etc/extras/x", bytes([1, 2, 3]))
    let ftp = MavlinkFtp(root, ParamStore())
    let first = ftp.handle(0, 0, _payload(10, 4, "etc/extras/x".to_bytes().to_list()), 255, 190, 0)
    let again = ftp.handle(0, 0, _payload(10, 4, "etc/extras/x".to_bytes().to_list()), 255, 190, 0)
    assert_eq(again.len(), 1)
    assert_eq(again[0]["payload"].to_list(), first[0]["payload"].to_list())
    let bad = Reply(ftp.handle(1, 1, _payload(20, 5, [], 0, 240), 255, 190, 0)[0])
    assert_eq(bad.data, [3])
    assert_eq(ftp.handle(2, 1, _payload(30, 0, []), 255, 190, 0).len(), 0)
    let _rm = os.run(["rm", "-rf", root])
}

fn test_burst_read_with_a_lost_packet_resumes() -> void {
    let root = _root("burst")
    let content: list[int] = []
    for k in 0..50000 { content.push(k * 31 + (k >> 8) & 0xFF) }
    io.write_bytes(f"{root}/fs/log/2026-12-03/12_00_00.ulg", bytes(content))
    let c = Client(MavlinkFtp(root, ParamStore()))
    let opened = c.ask(4, "@MAV_LOG/2026-12-03/12_00_00.ulg")
    assert_eq(opened.u32(), 50000)
    let got: list[int] = [0] * 50000
    var expected = 0
    let holes: list[list[int]] = []
    var seen = 0
    var bursts = 0
    var finished = false
    var calls_per_burst: list[int] = []
    while not finished {
        c.seq += 1
        let none = c.ftp.handle(1, 1, _payload(c.seq, 15, [], expected, 239), 255, 190, c.now)
        assert_eq(none.len(), 0)
        bursts += 1
        var calls = 0
        var done = false
        while not done {
            c.now += 12000
            calls += 1
            let pkts = c.ftp.send(c.now)
            assert_true(pkts.len() <= 56)
            for f in pkts {
                let r = Reply(f)
                c.seq = r.seq
                if r.opcode == 129 {
                    assert_eq(r.data, [6])
                    assert_eq(r.burst_complete, 1)
                    finished = true
                    done = true
                    break
                }
                seen += 1
                if seen == 3 { continue }
                if r.offset > expected { holes.push([expected, r.offset - expected]) }
                for k in 0..r.size { got[r.offset + k] = r.data[k] }
                expected = r.offset + r.size
                if r.burst_complete == 1 { done = true }
            }
        }
        calls_per_burst.push(calls)
    }
    assert_eq(bursts, 2)
    assert_eq(calls_per_burst[0], 3)
    assert_eq(holes, [[478, 239]])
    let fill = c.ask(5, "", 478, 239)
    assert_eq(fill.offset, 478)
    for k in 0..fill.size { got[478 + k] = fill.data[k] }
    assert_eq(got, content)
    assert_eq(c.ask(2).opcode, 128)
    c.now += 31000000
    let _quiet = c.ftp.send(c.now)
    assert_eq(c.ask(5, "", 0, 10).data, [4])
    let _rm = os.run(["rm", "-rf", root])
}

fn _decode_pck(data: list[int]) -> list[tuple[str, int, list[int], list[int]]] {
    let out: list[tuple[str, int, list[int], list[int]]] = []
    let num = data[2] | data[3] << 8
    let with_defaults = data[0] | data[1] << 8 == 0x671C
    var prev = ""
    var i = 6
    while i < data.len() and out.len() < num {
        if data[i] == 0 {
            i += 1
            continue
        }
        let ptype = data[i] & 15
        let common = data[i + 1] & 15
        let nlen = (data[i + 1] >> 4) + 1
        let name = prev[:common] + __prim__.str_decode(bytes(data.slice(i + 2, i + 2 + nlen)))
        i += 2 + nlen
        let value = data.slice(i, i + 4)
        i += 4
        var dflt: list[int] = []
        if with_defaults {
            dflt = data.slice(i, i + 4)
            i += 4
        }
        out.push((name, ptype, value, dflt))
        prev = name
    }
    return out
}

fn _raw(v: float, is_int: bool) -> list[int] {
    return (if is_int {
        __prim__.bytes_pack(0, "i", [int(v)])
    } else {
        __prim__.bytes_pack(0, "f", [v])
    }).to_list()
}

fn _download(c: Client, path: str) -> list[int] {
    let size = c.ask(4, path).u32()
    let data: list[int] = []
    while data.len() < size {
        let r = c.ask(5, "", data.len(), 239)
        assert_eq(r.opcode, 128)
        if r.size < 239 { assert_eq(data.len() + r.size, size) }
        data.extend(r.data)
    }
    let _t = c.ask(2)
    return data
}

fn test_param_pck_matches_the_store() -> void {
    let root = _root("pck")
    let store = ParamStore()
    let _c = store.set("MPC_XY_CRUISE", 7.5)
    let c = Client(MavlinkFtp(root, store))
    let data = _download(c, "@PARAM/param.pck?withdefaults=1")
    assert_eq(data[0] | data[1] << 8, 0x671C)
    assert_eq(data[4] | data[5] << 8, store.count())
    let entries = _decode_pck(data)
    assert_eq(entries.len(), store.count())
    assert_eq(RUNTIME_DEFAULTS.len(), 8)
    for k in 0..entries.len() {
        let (name, ptype, value, dflt) = entries[k]
        assert_eq(name, store.names[k])
        assert_eq(ptype, if store.is_int[k] { 3 } else { 4 })
        assert_eq(value, _raw(store.values[k], store.is_int[k]))
        let expect = RUNTIME_DEFAULTS.get(name) ?? store.defaults[k]
        assert_eq(dflt, _raw(expect, store.is_int[k]))
    }
    let part = _decode_pck(_download(c, "@PARAM/param.pck?start=10&count=5"))
    assert_eq([e[0] for e in part], store.names.slice(10, 15))
    assert_eq(c.ask(4, "@PARAM/param.pck?start=5000").data, [2, 22])
    let _rm = os.run(["rm", "-rf", root])
}

fn test_param_pck_upload_sets_parameters_out_of_order() -> void {
    let root = _root("upload")
    let store = ParamStore()
    let c = Client(MavlinkFtp(root, store))
    let body: list[int] = [0x1B, 0x67, 2, 0, 0, 0, 4, 12 << 4]
    body.extend("MPC_XY_CRUISE".to_bytes().to_list())
    body.extend(__prim__.bytes_pack(0, "f", [6.5]).to_list())
    body.extend([1, 10 << 4])
    body.extend("NAV_DLL_ACT".to_bytes().to_list())
    body.push(1)
    body[4] = body.len()
    assert_eq(c.ask(6, "@PARAM/param.pck").opcode, 128)
    assert_eq(c.raw(7, body.slice(10, body.len()), 10).u32(), body.len() - 10)
    assert_eq(c.raw(7, body.slice(0, 10), 0).u32(), 10)
    assert_eq(c.ask(1).opcode, 128)
    assert_eq(store.get("MPC_XY_CRUISE"), 6.5)
    assert_eq(store.get_int("NAV_DLL_ACT"), 1)
    assert_eq(c.ask(6, "@PARAM/param.pck").opcode, 128)
    assert_eq(c.raw(7, body.slice(0, 8), 0).u32(), 8)
    assert_eq(c.ask(1).data, [2, 22])
    let _rm = os.run(["rm", "-rf", root])
}

fn test_log_protocol_lists_and_streams() -> void {
    let root = _root("logs")
    let content: list[int] = []
    for k in 0..1000 { content.push(k & 0xFF) }
    io.write_bytes(f"{root}/fs/log/2026-12-03/10_00_00.ulg", bytes(content))
    io.write_bytes(f"{root}/fs/log/stray.ulg", bytes([1]))
    let h = LogHandler(root)
    h.handle(
        "LOG_REQUEST_DATA",
        {"ofs": 0, "count": 90, "id": 0, "target_system": 1, "target_component": 1}
    )
    assert_eq(h.send().len(), 0)
    h.handle(
        "LOG_REQUEST_LIST",
        {"start": 0, "end": 0xFFFF, "target_system": 1, "target_component": 1}
    )
    let entries = h.send()
    assert_eq(entries.len(), 1)
    let (name, e) = entries[0]
    assert_eq(name, "LOG_ENTRY")
    assert_eq(e["size"], 1000)
    assert_eq(e["num_logs"], 1)
    assert_eq(e["last_log_num"], 1)
    assert_true(
        io.read_file(f"{root}/fs/logdata.txt").ends_with(" 1000 ./fs/log/2026-12-03/10_00_00.ulg\n")
    )
    h.handle(
        "LOG_REQUEST_DATA",
        {"ofs": 100, "count": 200, "id": 0, "target_system": 1, "target_component": 1}
    )
    let frames = h.send()
    assert_eq(frames.len(), 3)
    let got: list[int] = []
    for (n, f) in frames {
        assert_eq(n, "LOG_DATA")
        got.extend(f["data"].to_list().slice(0, f["count"]))
    }
    assert_eq(got, content.slice(100, 370))
    h.handle(
        "LOG_REQUEST_DATA",
        {"ofs": 0, "count": 0xFFFFFFFF, "id": 0, "target_system": 1, "target_component": 1}
    )
    assert_eq(h.send().len(), 12)
    h.handle(
        "LOG_REQUEST_DATA",
        {"ofs": 0, "count": 90, "id": 5, "target_system": 1, "target_component": 1}
    )
    assert_eq(h.send().len(), 0)
    h.handle("LOG_ERASE", {"target_system": 1, "target_component": 1})
    assert_eq(__prim__.io_listdir(f"{root}/fs/log").len(), 0)
    let _rm = os.run(["rm", "-rf", root])
}

class FakeVehicle extends Vehicle {
    pub var p: ParamStore

    pub fn init(self) { self.p = ParamStore() }

    pub fn now(self) -> int { return 5000000 }

    pub fn params(self) -> ParamStore { return self.p }
}

fn test_link_serves_ftp_and_component_metadata() -> void {
    let root = _root("link")
    io.write_bytes(f"{root}/etc/extras/component_general.json.xz", bytes([9, 8, 7]))
    let gs = UdpSocket()
    gs.bind("127.0.0.1", 0)
    let link = MavlinkLink(FakeVehicle(), 0, gs.local_addr()[1], MODE_NORMAL)
    link.enable_files(root, Metadata("mftp://etc/extras/component_general.json.xz", 1959092720))
    let send = fn(name: str, fields: dict[str, any], seq: int) -> void {
        let _n = gs.send_to(mav.encode(name, fields, seq, 255, 190), "127.0.0.1", link.local_port)
    }
    send(
        "COMMAND_LONG",
        {"target_system": 1, "target_component": 1, "command": 512, "param1": 397.0},
        0
    )
    send(
        "FILE_TRANSFER_PROTOCOL",
        {
            "target_system": 1,
            "target_component": 1,
            "payload": _payload(1, 4, "etc/extras/component_general.json.xz".to_bytes().to_list()),
        },
        1
    )
    let parser = mav.Parser()
    let got: list[Message] = []
    for k in 0..50 {
        link.receive()
        link.update(5000000 + k * 4000)
        loop {
            let r = gs.try_recv_from(65535, 0.0)
            if r is null { break }
            let (data, _h, _p) = r
            for m in parser.feed(data) { got.push(m) }
        }
    }
    var meta: Message? = null
    var ftp: Message? = null
    var ack = -1
    for m in got {
        if m.name == "COMPONENT_METADATA" { meta = m }
        if m.name == "FILE_TRANSFER_PROTOCOL" { ftp = m }
        if m.name == "COMMAND_ACK" and m.int_of("command") == 512 { ack = m.int_of("result") }
    }
    assert_eq(ack, 0)
    let mm = meta ?? (throw ValueError("no COMPONENT_METADATA"))
    assert_eq(mm.get("uri"), "mftp://etc/extras/component_general.json.xz")
    assert_eq(mm.int_of("file_crc"), 1959092720)
    let fm = ftp ?? (throw ValueError("no FTP reply"))
    let r = Reply(fm.values)
    assert_eq(r.opcode, 128)
    assert_eq(r.u32(), 3)
    link.close()
    gs.close()
    let _rm = os.run(["rm", "-rf", root])
}

fn test_bad_requests_nak_instead_of_raising() -> void {
    let root = _root("bad")
    let c = Client(MavlinkFtp(root, ParamStore()))
    assert_eq(c.raw(4, [0xFF, 0xFE]).opcode, 129)
    assert_eq(c.raw(3, [0xFF, 0xFE]).opcode, 129)
    assert_eq(c.raw(13, [0x66, 0x73, 0, 0xFF, 0xFE]).opcode, 129)
    assert_eq(c.ask(12, "fs/log", 3).opcode, 129)
    assert_eq(c.ask(10, "fs/log/2026-12-03").opcode, 128)
    let h = LogHandler(f"{root}/missing")
    h.handle(
        "LOG_REQUEST_LIST",
        {"start": 0, "end": 0xFFFF, "target_system": 1, "target_component": 1}
    )
    assert_eq(h.send().len(), 0)
    let _rm = os.run(["rm", "-rf", root])
}

fn test_metadata_falls_back_to_what_the_build_has() -> void {
    let root = _root("meta")
    assert_true(install(root, f"{root}/no_build") is null)
    let build = f"{root}/build"
    __prim__.io_mkdir(build, true)
    let general = "{\"version\": 1, \"metadataTypes\": [{\"type\": 1, \"uri\": \"mftp://etc/extras/parameters.json.xz\", \"fileCrc\": 1}, {\"type\": 5, \"uri\": \"mftp://etc/extras/actuators.json.xz\", \"fileCrc\": 2}]}"
    io.write_file(f"{build}/component_general.json", general)
    io.write_bytes(f"{build}/parameters.json.xz", bytes([1, 2, 3]))
    let meta = install(root, build) ?? (throw ValueError("no metadata"))
    let plain = io.read_file(f"{root}/etc/extras/component_general.json")
    assert_eq(meta.crc, crc32part(plain.to_bytes().to_list(), 0))
    assert_true("parameters.json.xz" in plain)
    assert_false("actuators" in plain)
    assert_eq(io.read_bytes(f"{root}/etc/extras/parameters.json.xz").to_list(), [1, 2, 3])
    let served = if meta.uri.ends_with(".xz") {
        f"{root}/etc/extras/component_general.json.xz"
    } else {
        f"{root}/etc/extras/component_general.json"
    }
    assert_true(__prim__.io_stat(served) is not null)
    let _rm = os.run(["rm", "-rf", root])
}
