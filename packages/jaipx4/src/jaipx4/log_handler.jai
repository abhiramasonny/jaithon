#: PX4's MAVLink log protocol (src/modules/mavlink/mavlink_log_handler.cpp): LOG_REQUEST_LIST over the ULogs in
#: `fs/log/<date>/`, listed through `fs/logdata.txt` as PX4 does, LOG_REQUEST_DATA streamed as LOG_DATA, END, ERASE.
import std.io as io

const MAX_BYTES_BURST: int = 262144
const LOG_DATA_PACKET: int = 109
const STATE_IDLE: int = 0
const STATE_LISTING: int = 1
const STATE_SENDING: int = 2

#: The log handler of one link; `handle` takes LOG_* messages, `send` returns the messages due.
pub class LogHandler {
    pub var sysid: int
    pub var compid: int
    var root: str
    var storage: str
    var state: int
    var num_logs: int
    var logs_listed: bool
    var first_id: int
    var last_id: int
    var current_id: int
    var lines: list[str]
    var entry_id: int
    var entry_size: int
    var entry_path: str
    var entry_offset: int
    var entry_file: io.File?
    var req_start: int
    var req_count: int
    var send_finished: bool

    #: Logs under `root/fs/log` (PX4_STORAGEDIR is `./fs` in SITL, run from `root`).
    pub fn init(self, root: str, sysid: int = 1, compid: int = 1) {
        self.root = root
        self.storage = f"{root}/fs"
        self.sysid = sysid
        self.compid = compid
        self.state = STATE_IDLE
        self.num_logs = 0
        self.logs_listed = false
        self.first_id = 0
        self.last_id = 0
        self.current_id = 0
        self.lines = []
        self.entry_file = null
        self.send_finished = false
        self._clear_entry()
    }

    fn _clear_entry(self) -> void {
        let f = self.entry_file
        if f is not null { f.close() }
        self.entry_file = null
        self.entry_id = 0xFFFF
        self.entry_size = 0
        self.entry_path = ""
        self.entry_offset = 0
        self.req_start = 0
        self.req_count = 0
    }

    fn _targets_us(self, ts: int, tc: int) -> bool {
        return (ts == 0 or ts == self.sysid) and (tc == 0 or tc == self.compid)
    }

    fn _list_path(self) -> str { return f"{self.storage}/logdata.txt" }

    fn _create_list(self) -> bool {
        let dir = f"{self.storage}/log"
        let _gone = self._unlink(self._list_path())
        self.num_logs = 0
        var subdirs: list[str] = []
        try {
            subdirs = __prim__.io_listdir(dir)
        } catch e {
            return false
        }
        var text = ""
        for sub in subdirs {
            let st: dict[str, any]? = __prim__.io_stat(f"{dir}/{sub}")
            if st is null or st["kind"] != "dir" { continue }
            let files: list[str] = __prim__.io_listdir(f"{dir}/{sub}")
            for name in files {
                let fs: dict[str, any]? = __prim__.io_stat(f"{dir}/{sub}/{name}")
                if fs is null or fs["kind"] != "file" { continue }
                text += f"{fs["modified"] // 1000000000 & 0xFFFFFFFF} {fs["size"] & 0xFFFFFFFF} ./fs/log/{sub}/{name}\n"
                self.num_logs += 1
            }
        }
        let temp = f"{self.storage}/$log$.txt"
        try {
            io.write_file(temp, text)
            __prim__.io_rename(temp, self._list_path())
        } catch e {
            return false
        }
        return true
    }

    fn _unlink(self, path: str) -> bool {
        try {
            __prim__.io_remove(path)
            return true
        } catch e {
            return false
        }
    }

    #: LOG_REQUEST_LIST, LOG_REQUEST_DATA, LOG_REQUEST_END and LOG_ERASE.
    pub fn handle(self, name: str, v: dict[str, any]) -> void {
        if name == "LOG_REQUEST_LIST" {
            if not self._targets_us(v["target_system"], v["target_component"]) { return }
            if not self._create_list() { return }
            self.first_id = v["start"]
            self.last_id = if v["end"] == 0xFFFF { self.num_logs } else { v["end"] }
            self.current_id = 0
            self.lines = []
            self.logs_listed = true
            self.state = STATE_LISTING
        } elif name == "LOG_REQUEST_DATA" {
            self._request_data(v)
        } elif name == "LOG_REQUEST_END" {
            if self._targets_us(v["target_system"], v["target_component"]) {
                self.state = STATE_IDLE
            }
        } elif name == "LOG_ERASE" {
            if not self._targets_us(v["target_system"], v["target_component"]) { return }
            self._clear_entry()
            self.num_logs = 0
            self.logs_listed = false
            self.state = STATE_IDLE
            let _a = self._unlink(self._list_path())
            let _b = self._unlink(f"{self.storage}/$log$.txt")
            self._delete_all(f"{self.storage}/log", 0)
        }
    }

    fn _delete_all(self, dir: str, depth: int) -> void {
        if depth >= 3 { return }
        var names: list[str] = []
        try {
            names = __prim__.io_listdir(dir)
        } catch e {
            return
        }
        for name in names {
            let path = f"{dir}/{name}"
            let st: dict[str, any]? = __prim__.io_stat(path)
            if st is not null and st["kind"] == "dir" {
                self._delete_all(path, depth + 1)
                let _r = self._unlink(path)
            } else {
                let _r = self._unlink(path)
            }
        }
    }

    fn _list_lines(self) -> list[str] {
        try {
            return io.read_lines(self._list_path())
        } catch e {
            return []
        }
    }

    fn _request_data(self, v: dict[str, any]) -> void {
        if not self.logs_listed {
            self.state = STATE_IDLE
            return
        }
        if not self._targets_us(v["target_system"], v["target_component"]) { return }
        let id: int = v["id"]
        let ofs: int = v["ofs"]
        if id >= self.num_logs {
            self.state = STATE_IDLE
            return
        }
        if id != self.entry_id {
            self._clear_entry()
            let lines = self._list_lines()
            if id >= lines.len() {
                self.state = STATE_IDLE
                return
            }
            let parts = lines[id].split(" ")
            let size = if parts.len() >= 3 { parts[1].to_int() } else { null }
            if size is null {
                self.state = STATE_IDLE
                return
            }
            let path = lines[id][parts[0].len() + parts[1].len() + 2:]
            try {
                self.entry_file = io.open(self.root + path[1:], "r")
            } catch e {
                self.state = STATE_IDLE
                return
            }
            self.entry_id = id
            self.entry_size = size ?? 0
            self.entry_path = path
            self.entry_offset = ofs
        }
        if ofs >= self.entry_size {
            self.state = STATE_IDLE
            return
        }
        self.req_start = ofs
        self.req_count = v["count"]
        self.entry_offset = ofs
        self.send_finished = false
        self.state = STATE_SENDING
    }

    #: The LOG_ENTRY or LOG_DATA messages due now, as (name, fields).
    pub fn send(self) -> list[tuple[str, dict[str, any]]] {
        let out: list[tuple[str, dict[str, any]]] = []
        if self.state == STATE_IDLE {
            if self.entry_file is not null and self.send_finished { self._clear_entry() }
        } elif self.state == STATE_LISTING {
            for line in self._list_lines() {
                if self.current_id < self.first_id {
                    self.current_id += 1
                    continue
                }
                let parts = line.split(" ")
                if parts.len() < 3 { continue }
                let t = parts[0].to_int()
                let s = parts[1].to_int()
                if t is null or s is null { continue }
                out.push(
                    (
                        "LOG_ENTRY",
                        {
                            "time_utc": t ?? 0,
                            "size": s ?? 0,
                            "id": self.current_id,
                            "num_logs": self.num_logs,
                            "last_log_num": self.last_id,
                        }
                    )
                )
                self.current_id += 1
            }
            self.current_id = 0
            self.state = STATE_IDLE
        } elif self.state == STATE_SENDING {
            var sent = 0
            while sent < MAX_BYTES_BURST {
                let f = self.entry_file
                if f is null {
                    self.state = STATE_IDLE
                    return out
                }
                if self.entry_offset >= self.entry_size {
                    self.state = STATE_IDLE
                    return out
                }
                let n = min(self.entry_size - self.entry_offset, 90)
                let _p = f.seek(self.entry_offset)
                let data = f.read_bytes(n)
                out.push(
                    (
                        "LOG_DATA",
                        {
                            "ofs": self.entry_offset,
                            "id": self.entry_id,
                            "count": data.len(),
                            "data": data.concat(bytes([0] * (90 - data.len()))),
                        }
                    )
                )
                sent += LOG_DATA_PACKET
                self.entry_offset += data.len()
                let chunk_done = self.entry_offset >= self.req_count + self.req_start
                self.send_finished = self.entry_offset >= self.entry_size
                if chunk_done or self.send_finished {
                    self.state = STATE_IDLE
                    return out
                }
            }
        }
        return out
    }
}
