#: PX4's MAVLink FTP server (src/modules/mavlink/mavlink_ftp.cpp) over a SITL working directory: every opcode, NAK
#: codes with PX4's sticky errno, the one-reply resend cache, burst reads paced as on a POSIX UDP link, `@MAV_LOG`.
import std.io as io
from .param_pck import ParamPck, is_param_path
from .paramstore import ParamStore, crc32part

pub const MAX_DATA: int = 239
const HEADER: int = 12
const PAYLOAD: int = 251
const UDP_TX_BUF: int = 15000
const BURST_PACKET: int = 266
const CHUNK: int = 35000
const SESSION_TIMEOUT: int = 30000000

pub const CMD_NONE: int = 0
pub const CMD_TERMINATE_SESSION: int = 1
pub const CMD_RESET_SESSIONS: int = 2
pub const CMD_LIST_DIRECTORY: int = 3
pub const CMD_OPEN_FILE_RO: int = 4
pub const CMD_READ_FILE: int = 5
pub const CMD_CREATE_FILE: int = 6
pub const CMD_WRITE_FILE: int = 7
pub const CMD_REMOVE_FILE: int = 8
pub const CMD_CREATE_DIRECTORY: int = 9
pub const CMD_REMOVE_DIRECTORY: int = 10
pub const CMD_OPEN_FILE_WO: int = 11
pub const CMD_TRUNCATE_FILE: int = 12
pub const CMD_RENAME: int = 13
pub const CMD_CALC_FILE_CRC32: int = 14
pub const CMD_BURST_READ_FILE: int = 15
pub const CMD_LIST_DIRECTORY_WITH_TIME: int = 16
pub const RSP_ACK: int = 128
pub const RSP_NAK: int = 129

pub const ERR_NONE: int = 0
pub const ERR_FAIL: int = 1
pub const ERR_FAIL_ERRNO: int = 2
pub const ERR_INVALID_DATA_SIZE: int = 3
pub const ERR_INVALID_SESSION: int = 4
pub const ERR_NO_SESSIONS_AVAILABLE: int = 5
pub const ERR_EOF: int = 6
pub const ERR_UNKNOWN_COMMAND: int = 7
pub const ERR_FILE_EXISTS: int = 8
pub const ERR_FILE_PROTECTED: int = 9
pub const ERR_FILE_NOT_FOUND: int = 10

const EPERM: int = 1
const ENOENT: int = 2
const EIO: int = 5
const EBADF: int = 9
const EACCES: int = 13
const EEXIST: int = 17
const ENOTDIR: int = 20
const EISDIR: int = 21
const EINVAL: int = 22
const ENOTEMPTY: int = 66

let _ERRNO_TEXT: list[tuple[str, int]] = [
    ("No such file or directory", ENOENT),
    ("File exists", EEXIST),
    ("Not a directory", ENOTDIR),
    ("Is a directory", EISDIR),
    ("Directory not empty", ENOTEMPTY),
    ("Permission denied", EACCES),
    ("Operation not permitted", EPERM),
    ("Invalid argument", EINVAL),
    ("not open for writing", EBADF),
    ("not open for reading", EBADF),
]

fn _errno_of(message: str) -> int {
    for (text, code) in _ERRNO_TEXT {
        if text in message { return code }
    }
    return EIO
}

fn _text(raw: list[int]) -> str {
    try {
        return __prim__.str_decode(bytes(raw))
    } catch e {
        var out = ""
        for c in raw { out += __prim__.str_from_codepoint(c) }
        return out
    }
}

fn _u32(v: int) -> list[int] { return [v & 0xFF, v >> 8 & 0xFF, v >> 16 & 0xFF, v >> 24 & 0xFF] }

fn _validate(path: str) -> bool {
    var i = 0
    while i < path.len() {
        if (i == 0 or path[i - 1] == "/") and path[i:].starts_with("..") {
            if i + 2 == path.len() or path[i + 2] == "/" { return false }
        }
        i += 1
    }
    return true
}

fn _writable(path: str) -> bool { return path.starts_with("./fs/") and "/../" not in path }

fn _construct(path: str, cap: int) -> str {
    var out = ""
    if path.starts_with("@MAV_LOG") and (path.len() == 8 or path[8] == "/") {
        out = "./fs/log" + path[8:]
    } else {
        out = if path.starts_with("/") { "." + path } else { "./" + path }
    }
    return if out.len() > cap - 1 { out[:cap - 1] } else { out }
}

fn _kind(path: str, follow: bool) -> dict[str, any]? { return __prim__.io_stat(path, follow) }

#: One FTP server: requests in through `handle`, burst packets out through `send`, both as FILE_TRANSFER_PROTOCOL fields.
pub class MavlinkFtp {
    pub var root: str
    pub var sysid: int
    pub var compid: int
    var fd: io.File?
    var file_size: int
    var stream_download: bool
    var stream_offset: int
    var stream_seq: int
    var stream_sys: int
    var stream_comp: int
    var chunk_transmitted: int
    var stream_size: int
    var param: ParamPck
    var our_errno: int
    var last_reply: list[int]
    var last_reply_valid: bool
    var last_reply_target: int
    var last_access: int

    #: Serve `root` (PX4's `.`; writes only below `root/fs`, logs in `root/fs/log`) and `params` as `@PARAM/param.pck`.
    pub fn init(self, root: str, params: ParamStore, sysid: int = 1, compid: int = 1) {
        self.root = root
        self.sysid = sysid
        self.compid = compid
        self.fd = null
        self.file_size = 0
        self.stream_download = false
        self.stream_offset = 0
        self.stream_seq = 0
        self.stream_sys = 0
        self.stream_comp = 0
        self.chunk_transmitted = 0
        self.stream_size = 0
        self.param = ParamPck(params)
        self.our_errno = 0
        self.last_reply = []
        self.last_reply_valid = false
        self.last_reply_target = 0
        self.last_access = 0
    }

    #: True while a burst download is streaming out.
    pub fn burst_active(self) -> bool { return self.stream_download }

    fn _real(self, literal: str) -> str { return self.root + literal[1:] }

    fn _session_open(self) -> bool { return self.fd is not null or self.param.is_open() }

    fn _close_session(self) -> void {
        let f = self.fd
        if f is not null { f.close() }
        self.fd = null
        self.param.close()
        self.stream_download = false
        self.file_size = 0
        self.last_reply_valid = false
    }

    fn _read_session(self, offset: int, count: int) -> list[int]? {
        if self.param.is_open() {
            let got = self.param.read(offset, count)
            if got is null { self.our_errno = EIO }
            return got
        }
        if offset >= self.file_size { return [] }
        let f = self.fd ?? (throw ValueError("no session"))
        try {
            let _pos = f.seek(offset)
            return f.read_bytes(count).to_list()
        } catch e {
            self.our_errno = _errno_of(e.message)
            return null
        }
    }

    fn _cstring(self, req: list[int]) -> str {
        let n = if req[4] < MAX_DATA { req[4] } else { MAX_DATA - 1 }
        var end = HEADER
        while end < HEADER + n and req[end] != 0 { end += 1 }
        return _text(req.slice(HEADER, end))
    }

    fn _set_data(self, req: list[int], data: list[int]) -> void {
        req[4] = data.len()
        for k in 0..data.len() { req[HEADER + k] = data[k] }
    }

    #: A FILE_TRANSFER_PROTOCOL from `sysid`/`compid` at sim time `now`; the replies to send.
    pub fn handle(
        self,
        target_system: int,
        target_component: int,
        payload: bytes,
        sysid: int,
        compid: int,
        now: int
    ) -> list[dict[str, any]] {
        if target_system != self.sysid and target_system != 0 or
            target_component != self.compid and target_component != 0 {
            return []
        }
        let req = payload.to_list()
        while req.len() < PAYLOAD { req.push(0) }
        return self._process(req, sysid, compid, now)
    }

    fn _process(self, req: list[int], sysid: int, compid: int, now: int) -> list[dict[str, any]] {
        var stream_send = false
        var code = ERR_NONE
        self.last_access = now
        let opcode = req[3]
        let seq = req[0] | req[1] << 8
        if req[4] > MAX_DATA {
            code = ERR_INVALID_DATA_SIZE
        } else {
            if self.last_reply_valid {
                let last = self.last_reply
                let last_seq = last[3] | last[4] << 8
                if seq + 1 == last_seq and self.last_reply_target == sysid and last[2] == compid {
                    let out = last.slice(3, last.len())
                    while out.len() < PAYLOAD { out.push(0) }
                    return [self._fields(last[0], sysid, last[2], out)]
                }
            }
            try {
                code = self._dispatch(req, opcode, sysid, compid)
            } catch e {
                self.our_errno = _errno_of(e.message)
                code = ERR_FAIL_ERRNO
            }
            stream_send = opcode == CMD_BURST_READ_FILE
        }
        let next = seq + 1 & 0xFFFF
        req[0] = next & 0xFF
        req[1] = next >> 8
        req[5] = req[3]
        if code == ERR_NONE {
            req[3] = RSP_ACK
        } else {
            req[3] = RSP_NAK
            req[4] = 1
            if self.our_errno == EEXIST {
                code = ERR_FILE_EXISTS
            } elif self.our_errno == ENOENT and code == ERR_FAIL_ERRNO {
                code = ERR_FILE_NOT_FOUND
            }
            req[HEADER] = code
            if code == ERR_FAIL_ERRNO {
                req[4] = 2
                req[HEADER + 1] = self.our_errno & 0xFF
            }
        }
        self.last_reply_valid = false
        if not stream_send or code != ERR_NONE { return [self._reply(req, sysid, compid)] }
        return []
    }

    fn _dispatch(self, req: list[int], opcode: int, sysid: int, compid: int) -> int {
        if opcode == CMD_NONE { return ERR_NONE }
        if opcode == CMD_TERMINATE_SESSION { return self._terminate(req) }
        if opcode == CMD_RESET_SESSIONS {
            self._close_session()
            req[4] = 0
            return ERR_NONE
        }
        if opcode == CMD_LIST_DIRECTORY { return self._list(req, false) }
        if opcode == CMD_LIST_DIRECTORY_WITH_TIME { return self._list(req, true) }
        if opcode == CMD_OPEN_FILE_RO { return self._open(req, 0) }
        if opcode == CMD_CREATE_FILE { return self._open(req, 1) }
        if opcode == CMD_OPEN_FILE_WO { return self._open(req, 2) }
        if opcode == CMD_READ_FILE { return self._read(req) }
        if opcode == CMD_BURST_READ_FILE { return self._burst(req, sysid, compid) }
        if opcode == CMD_WRITE_FILE { return self._write(req) }
        if opcode == CMD_REMOVE_FILE { return self._remove_file(req) }
        if opcode == CMD_RENAME { return self._rename(req) }
        if opcode == CMD_TRUNCATE_FILE { return self._truncate(req) }
        if opcode == CMD_CREATE_DIRECTORY { return self._create_directory(req) }
        if opcode == CMD_REMOVE_DIRECTORY { return self._remove_directory(req) }
        if opcode == CMD_CALC_FILE_CRC32 { return self._crc32(req) }
        return ERR_UNKNOWN_COMMAND
    }

    fn _fields(
        self,
        network: int,
        target_system: int,
        target_component: int,
        payload: list[int]
    ) -> dict[str, any] {
        return {
            "target_network": network,
            "target_system": target_system & 0xFF,
            "target_component": target_component,
            "payload": bytes(payload),
        }
    }

    fn _reply(self, req: list[int], target_system: int, target_component: int) -> dict[str, any] {
        if req[4] > MAX_DATA { req[4] = MAX_DATA }
        for k in HEADER + req[4]..PAYLOAD { req[k] = 0 }
        if req[4] <= 4 and not (req[3] == RSP_NAK and req[HEADER] == ERR_NO_SESSIONS_AVAILABLE) {
            self.last_reply_valid = true
            let cached: list[int] = [0, target_system & 0xFF, target_component]
            cached.extend(req.slice(0, HEADER + 4))
            self.last_reply = cached
            self.last_reply_target = target_system
        }
        return self._fields(0, target_system, target_component, req)
    }

    fn _list(self, req: list[int], with_time: bool) -> int {
        let dir = _construct(self._cstring(req), MAX_DATA)
        if not _validate(dir) { return ERR_FILE_PROTECTED }
        var names: list[str] = []
        try {
            names = __prim__.io_listdir(self._real(dir))
        } catch e {
            self.our_errno = _errno_of(e.message)
            return ERR_FILE_NOT_FOUND
        }
        let entries: list[str] = [".", ".."]
        entries.extend(names)
        let sep = if dir.len() > 0 and dir[dir.len() - 1] == "/" { "" } else { "/" }
        let out: list[int] = []
        var code = ERR_NONE
        var i = req[8] | req[9] << 8 | req[10] << 16 | req[11] << 24
        loop {
            if i >= entries.len() {
                self.our_errno = 0
                if out.len() == 0 { code = ERR_EOF }
                break
            }
            let name = entries[i]
            let full = dir + sep + name
            let info = _kind(self._real(full), false)
            let kind: str = if info is null { "other" } else { info["kind"] }
            var tag = "S"
            var text = ""
            if kind == "file" {
                tag = "F"
                var size = 0
                var mtime = 0
                let st = _kind(self._real(full), true)
                if st is not null and full.len() < 256 {
                    size = st["size"] & 0xFFFFFFFF
                    mtime = st["modified"] // 1000000000 & 0xFFFFFFFF
                }
                text = if with_time { f"{name}\t{size}\t{mtime}" } else { f"{name}\t{size}" }
            } elif kind == "dir" and name != "." and name != ".." {
                tag = "D"
                if with_time {
                    var mtime = 0
                    let st = _kind(self._real(full), true)
                    if st is not null and full.len() < 256 {
                        mtime = st["modified"] // 1000000000 & 0xFFFFFFFF
                    }
                    text = f"{name}\t0\t{mtime}"
                } else {
                    text = name
                }
            }
            let raw = text.to_bytes().to_list()
            let clipped = if raw.len() > 255 { raw.slice(0, 255) } else { raw }
            if out.len() + clipped.len() + 2 > MAX_DATA { break }
            out.push(tag.to_bytes()[0])
            out.extend(clipped)
            out.push(0)
            i += 1
        }
        self._set_data(req, out)
        return code
    }

    fn _open(self, req: list[int], mode: int) -> int {
        if self._session_open() { self._close_session() }
        let path = self._cstring(req)
        let for_write = mode != 0
        var size = 0
        if is_param_path(path) {
            if for_write {
                let _w = self.param.open_write()
            } elif not self.param.open(path, MAX_DATA) {
                self.our_errno = EINVAL
                return ERR_FAIL_ERRNO
            } else {
                size = self.param.size()
            }
        } else {
            let lit = _construct(path, MAX_DATA)
            if not _validate(lit) { return ERR_FILE_PROTECTED }
            if for_write and not _writable(lit) { return ERR_FILE_PROTECTED }
            let real = self._real(lit)
            let st = _kind(real, true)
            if st is not null {
                size = st["size"]
            } elif not for_write {
                self.our_errno = ENOENT
                return ERR_FAIL_ERRNO
            }
            let how = if mode == 0 { "r" } elif mode == 1 or st is null { "w" } else { "r+" }
            try {
                self.fd = io.open(real, how)
            } catch e {
                self.our_errno = _errno_of(e.message)
                return ERR_FAIL_ERRNO
            }
        }
        self.file_size = size
        self.stream_download = false
        req[2] = 0
        self._set_data(req, _u32(size))
        return ERR_NONE
    }

    fn _read(self, req: list[int]) -> int {
        if req[2] != 0 or not self._session_open() { return ERR_INVALID_SESSION }
        let offset = req[8] | req[9] << 8 | req[10] << 16 | req[11] << 24
        let got = self._read_session(offset, req[4])
        if got is null { return ERR_FAIL_ERRNO }
        if got.len() == 0 { return ERR_EOF }
        self._set_data(req, got)
        return ERR_NONE
    }

    fn _burst(self, req: list[int], sysid: int, compid: int) -> int {
        if req[2] != 0 or not self._session_open() { return ERR_INVALID_SESSION }
        self.stream_download = true
        self.stream_offset = req[8] | req[9] << 8 | req[10] << 16 | req[11] << 24
        self.chunk_transmitted = 0
        self.stream_size = req[4]
        self.stream_seq = (req[0] | req[1] << 8) + 1 & 0xFFFF
        self.stream_sys = sysid
        self.stream_comp = compid
        return ERR_NONE
    }

    fn _write(self, req: list[int]) -> int {
        if req[2] != 0 or not self._session_open() { return ERR_INVALID_SESSION }
        let offset = req[8] | req[9] << 8 | req[10] << 16 | req[11] << 24
        let data = req.slice(HEADER, HEADER + req[4])
        if self.param.is_open() {
            if not self.param.is_writing() { return ERR_FILE_PROTECTED }
            let n = self.param.write(offset, data)
            if n < 0 {
                self.our_errno = EINVAL
                return ERR_FAIL_ERRNO
            }
            self._set_data(req, _u32(n))
            return ERR_NONE
        }
        let f = self.fd ?? (throw ValueError("no session"))
        var n = 0
        try {
            let _pos = f.seek(offset)
            n = f.write_bytes(bytes(data))
            f.flush()
        } catch e {
            self.our_errno = _errno_of(e.message)
            return ERR_FAIL_ERRNO
        }
        self._set_data(req, _u32(n))
        return ERR_NONE
    }

    fn _remove_file(self, req: list[int]) -> int {
        let lit = _construct(self._cstring(req), MAX_DATA)
        if not _validate(lit) or not _writable(lit) { return ERR_FILE_PROTECTED }
        let real = self._real(lit)
        let st = _kind(real, false)
        if st is null {
            self.our_errno = ENOENT
            return ERR_FAIL_ERRNO
        }
        if st["kind"] == "dir" {
            self.our_errno = EPERM
            return ERR_FAIL_ERRNO
        }
        try {
            __prim__.io_remove(real)
        } catch e {
            self.our_errno = _errno_of(e.message)
            return ERR_FAIL_ERRNO
        }
        req[4] = 0
        return ERR_NONE
    }

    fn _truncate(self, req: list[int]) -> int {
        let lit = _construct(self._cstring(req), MAX_DATA)
        req[4] = 0
        if not _validate(lit) or not _writable(lit) { return ERR_FILE_PROTECTED }
        let real = self._real(lit)
        let st = _kind(real, true)
        if st is null or st["kind"] != "file" { return ERR_FAIL_ERRNO }
        let length = req[8] | req[9] << 8 | req[10] << 16 | req[11] << 24
        let data = io.read_bytes(real)
        let kept = if length <= data.len() {
            data.slice(0, length)
        } else {
            data.concat(bytes([0] * (length - data.len())))
        }
        io.write_bytes(real, kept)
        return ERR_NONE
    }

    fn _terminate(self, req: list[int]) -> int {
        if req[2] != 0 or not self._session_open() { return ERR_INVALID_SESSION }
        let write_ok = not self.param.is_writing() or self.param.finish_write()
        self._close_session()
        if not write_ok {
            self.our_errno = EINVAL
            return ERR_FAIL_ERRNO
        }
        req[4] = 0
        return ERR_NONE
    }

    fn _rename(self, req: list[int]) -> int {
        let old = self._cstring(req)
        let n = old.to_bytes().len()
        if n + 2 >= req[4] { return ERR_FAIL_ERRNO }
        var end = HEADER + n + 1
        let limit = HEADER + (if req[4] < MAX_DATA { req[4] } else { MAX_DATA - 1 })
        while end < limit and req[end] != 0 { end += 1 }
        let new = _text(req.slice(HEADER + n + 1, end))
        let src = _construct(old, MAX_DATA)
        let dst = _construct(new, 256)
        if not _validate(src) or not _validate(dst) or not _writable(dst) {
            return ERR_FILE_PROTECTED
        }
        try {
            __prim__.io_rename(self._real(src), self._real(dst))
        } catch e {
            self.our_errno = _errno_of(e.message)
            return ERR_FAIL_ERRNO
        }
        req[4] = 0
        return ERR_NONE
    }

    fn _remove_directory(self, req: list[int]) -> int {
        let lit = _construct(self._cstring(req), MAX_DATA)
        if not _validate(lit) or not _writable(lit) { return ERR_FILE_PROTECTED }
        let real = self._real(lit)
        let st = _kind(real, false)
        if st is null {
            self.our_errno = ENOENT
            return ERR_FAIL_ERRNO
        }
        if st["kind"] != "dir" {
            self.our_errno = ENOTDIR
            return ERR_FAIL_ERRNO
        }
        let inside: list[str] = __prim__.io_listdir(real)
        if inside.len() > 0 {
            self.our_errno = ENOTEMPTY
            return ERR_FAIL_ERRNO
        }
        __prim__.io_remove(real)
        req[4] = 0
        return ERR_NONE
    }

    fn _create_directory(self, req: list[int]) -> int {
        let lit = _construct(self._cstring(req), MAX_DATA)
        if not _validate(lit) or not _writable(lit) { return ERR_FILE_PROTECTED }
        try {
            __prim__.io_mkdir(self._real(lit))
        } catch e {
            self.our_errno = _errno_of(e.message)
            return ERR_FAIL_ERRNO
        }
        req[4] = 0
        return ERR_NONE
    }

    fn _crc32(self, req: list[int]) -> int {
        let lit = _construct(self._cstring(req), 256)
        if not _validate(lit) { return ERR_FILE_PROTECTED }
        let real = self._real(lit)
        let st = _kind(real, true)
        if st is null { return ERR_FAIL_ERRNO }
        if st["kind"] == "dir" {
            self.our_errno = EISDIR
            return ERR_FAIL_ERRNO
        }
        var data = bytes([])
        try {
            data = io.read_bytes(real)
        } catch e {
            return ERR_FAIL_ERRNO
        }
        self._set_data(req, _u32(crc32part(data.to_list(), 0)))
        return ERR_NONE
    }

    #: The burst packets due at sim time `now` (one call per mavlink receiver loop): up to 56 on a UDP link,
    #: `burst_complete` after 35000 bytes, a NAK EOF at the end; closes a session idle for 30 s.
    pub fn send(self, now: int) -> list[dict[str, any]] {
        let out: list[dict[str, any]] = []
        if self._session_open() and now - self.last_access > SESSION_TIMEOUT {
            self._close_session()
        }
        if not self.stream_download { return out }
        var max_bytes = UDP_TX_BUF
        var more = true
        while more {
            more = false
            let pkt: list[int] = [0] * PAYLOAD
            pkt[0] = self.stream_seq & 0xFF
            pkt[1] = self.stream_seq >> 8 & 0xFF
            pkt[3] = RSP_ACK
            pkt[5] = CMD_BURST_READ_FILE
            for k in 0..4 { pkt[8 + k] = self.stream_offset >> 8 * k & 0xFF }
            self.stream_seq = self.stream_seq + 1 & 0xFFFF
            let want = if self.stream_size == 0 {
                MAX_DATA
            } else {
                min(self.stream_size, MAX_DATA)
            }
            let got = self._read_session(self.stream_offset, want)
            var code = ERR_NONE
            if got is null {
                code = ERR_FAIL_ERRNO
            } elif got.len() == 0 {
                code = ERR_EOF
            } else {
                self._set_data(pkt, got)
                self.stream_offset += got.len()
                self.chunk_transmitted += got.len()
            }
            if code != ERR_NONE {
                pkt[3] = RSP_NAK
                pkt[6] = 1
                pkt[4] = 1
                pkt[HEADER] = code
                if code == ERR_FAIL_ERRNO {
                    pkt[4] = 2
                    pkt[HEADER + 1] = self.our_errno & 0xFF
                }
                self.stream_download = false
            } elif max_bytes < BURST_PACKET * 2 {
                if self.chunk_transmitted > CHUNK {
                    pkt[6] = 1
                    self.stream_download = false
                    self.chunk_transmitted = 0
                }
            } else {
                more = true
                max_bytes -= BURST_PACKET
            }
            out.push(self._reply(pkt, self.stream_sys, self.stream_comp))
            self.last_access = now
        }
        return out
    }
}
