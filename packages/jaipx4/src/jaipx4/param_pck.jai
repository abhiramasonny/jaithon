#: PX4's virtual `@PARAM/param.pck` (src/modules/mavlink/mavlink_ftp_param.cpp): the used parameters packed in
#: ArduPilot's AP_Filesystem_Param format for MAVLink FTP download, and the packed upload that sets them.
from .paramstore import ParamStore
import .ieee as ie

pub const PATH: str = "@PARAM/param.pck"
const HEADER_LEN: int = 6
const MAX_ENTRY_LEN: int = 33
const MAX_PARAMS: int = 4096
const MAGIC: int = 0x671B
const MAGIC_WITH_DEFAULTS: int = 0x671C
const TYPE_INT8: int = 1
const TYPE_INT16: int = 2
const TYPE_INT32: int = 3
const TYPE_FLOAT: int = 4

#: PX4 SITL x500 runtime defaults (`param_get_default_value`) that differ from the boot values: those parameters are
#: set at boot by `param set`, calibration or learning. Read from PX4's own `param.pck?withdefaults=1`.
pub let RUNTIME_DEFAULTS: dict[str, float] = {
    "CAL_BARO0_ID": 0.0,
    "CAL_BARO0_PRIO": -1.0,
    "EKF2_MAG_DECL": 0.0,
    "EKF2_MULTI_IMU": 3.0,
    "SENS_GNSS0_DELAY": 10.0,
    "SENS_GNSS1_DELAY": 10.0,
    "SENS_IMU_MODE": 0.0,
    "SYS_AUTOSTART": 0.0,
}

#: Whether `path` names the packed parameter file, with or without a query.
pub fn is_param_path(path: str) -> bool {
    if not path.starts_with(PATH) { return false }
    return path.len() == PATH.len() or path[PATH.len()] == "?"
}

fn _strtoul(text: str) -> int {
    var v = 0
    for ch in text.chars() {
        if ch < "0" or ch > "9" { break }
        v = v * 10 + (ch.to_int() ?? 0)
    }
    return v
}

fn _u16(v: int) -> list[int] { return [v & 0xFF, v >> 8 & 0xFF] }

fn _value_len(ptype: int) -> int {
    if ptype == TYPE_INT8 { return 1 }
    if ptype == TYPE_INT16 { return 2 }
    if ptype == TYPE_INT32 or ptype == TYPE_FLOAT { return 4 }
    return 0
}

fn _value_bytes(v: float, is_int: bool) -> list[int] {
    let packed = if is_int {
        __prim__.bytes_pack(0, "i", [int(v)])
    } else {
        __prim__.bytes_pack(0, "f", [v])
    }
    return packed.to_list()
}

#: The open file: a frozen parameter range for reading, or an upload being parsed.
pub class ParamPck {
    var store: ParamStore
    var open_flag: bool
    var write_flag: bool
    var with_defaults: bool
    var block_size: int
    var num: int
    var total: int
    var size_bytes: int
    var entry_ofs: list[int]
    var entry_index: list[int]
    var entry_common: list[int]
    var write_failed: bool
    var header_done: bool
    var write_num: int
    var write_file_len: int
    var write_seen: int
    var applied: int
    var write_ofs: int
    var pending: list[int]
    var prev_name: str
    var buffered: dict[int, int]

    pub fn init(self, store: ParamStore) {
        self.store = store
        self.entry_ofs = []
        self.entry_index = []
        self.entry_common = []
        self.pending = []
        self.buffered = {}
        self.prev_name = ""
        self.close()
    }

    #: Whether a read or an upload is open.
    pub fn is_open(self) -> bool { return self.open_flag }

    #: Whether an upload is open.
    pub fn is_writing(self) -> bool { return self.open_flag and self.write_flag }

    #: The file length of the open read.
    pub fn size(self) -> int { return self.size_bytes }

    #: Close: an upload that changed parameters notifies (the store's version already counts them).
    pub fn close(self) -> void {
        self.size_bytes = 0
        self.open_flag = false
        self.write_flag = false
        self.write_failed = false
        self.header_done = false
        self.write_num = 0
        self.write_file_len = 0
        self.write_seen = 0
        self.applied = 0
        self.write_ofs = 0
        self.pending = []
        self.buffered = {}
        self.entry_ofs = []
        self.entry_index = []
        self.entry_common = []
    }

    #: Parse the `?start=&count=&withdefaults=` query and freeze the range; false on an invalid query or range.
    pub fn open(self, path: str, block_size: int) -> bool {
        self.close()
        var start = 0
        var count = 0
        var with_defaults = 0
        let q = path.find("?")
        if q >= 0 {
            for part in path[q + 1:].split("&") {
                if part.starts_with("start=") {
                    start = _strtoul(part[6:])
                } elif part.starts_with("count=") {
                    count = _strtoul(part[6:])
                } elif part.starts_with("withdefaults=") {
                    with_defaults = _strtoul(part[13:])
                }
            }
        }
        let used = self.store.count()
        if start >= used or
            count >= 65535 or
            with_defaults > 1 or
            block_size == 0 or
            used > MAX_PARAMS {
            return false
        }
        self.total = used
        self.num = used - start
        if count > 0 and count < self.num { self.num = count }
        self.with_defaults = with_defaults == 1
        self.block_size = block_size
        var ofs = HEADER_LEN
        var prev = ""
        for i in start..start + self.num {
            let name = self.store.names[i]
            var common = 0
            while common < name.len() and common < prev.len() and name[common] == prev[common] {
                common += 1
            }
            var name_len = name.len() - common
            if name_len == 0 {
                if common == 0 { return false }
                name_len = 1
                common -= 1
            }
            if common + name_len > 16 { return false }
            self.entry_ofs.push(ofs)
            self.entry_index.push(i)
            self.entry_common.push(common)
            ofs += self._entry_len(ofs, name_len)
            prev = name
        }
        self.entry_ofs.push(ofs)
        self.size_bytes = ofs
        self.open_flag = true
        return true
    }

    fn _data_len(self) -> int { return if self.with_defaults { 8 } else { 4 } }

    fn _pad(self, ofs: int, name_len: int) -> int {
        let packed_len = 2 + name_len + self._data_len()
        let end_mod = (ofs + packed_len) % self.block_size
        return if end_mod > 0 and end_mod < self._data_len() {
            self._data_len() - end_mod
        } else {
            0
        }
    }

    fn _entry_len(self, ofs: int, name_len: int) -> int {
        return self._pad(ofs, name_len) + 2 + name_len + self._data_len()
    }

    fn _pack(self, k: int) -> list[int] {
        let i = self.entry_index[k]
        let name = self.store.names[i]
        let common = self.entry_common[k]
        let suffix = name[common:].to_bytes().to_list()
        let name_len = suffix.len()
        let is_int = self.store.is_int[i]
        let out: list[int] = [0] * self._pad(self.entry_ofs[k], name_len)
        out.push((if is_int {
            TYPE_INT32
        } else {
            TYPE_FLOAT
        }) | (if self.with_defaults {
            0x10
        } else {
            0
        }))
        out.push(common | name_len - 1 << 4)
        out.extend(suffix)
        out.extend(_value_bytes(self.store.values[i], is_int))
        if self.with_defaults {
            let dflt = RUNTIME_DEFAULTS.get(name) ?? self.store.defaults[i]
            out.extend(_value_bytes(dflt, is_int))
        }
        return out
    }

    fn _header(self) -> list[int] {
        let out = _u16(if self.with_defaults { MAGIC_WITH_DEFAULTS } else { MAGIC })
        out.extend(_u16(self.num))
        out.extend(_u16(self.total))
        return out
    }

    #: Up to `count` bytes at `offset` with the values as they are now; empty at EOF, null during an upload.
    pub fn read(self, offset: int, count: int) -> list[int]? {
        if not self.open_flag or self.write_flag or count == 0 or offset >= self.size_bytes {
            return if self.write_flag { null } else { [] }
        }
        let end = min(offset + count, self.size_bytes)
        let out: list[int] = []
        var pos = offset
        if pos < HEADER_LEN {
            let hdr = self._header()
            while pos < HEADER_LEN and pos < end {
                out.push(hdr[pos])
                pos += 1
            }
        }
        var k = 0
        while k + 1 < self.entry_ofs.len() and self.entry_ofs[k + 1] <= pos { k += 1 }
        while pos < end and k + 1 < self.entry_ofs.len() {
            let entry = self._pack(k)
            let base = self.entry_ofs[k]
            while pos < end and pos - base < entry.len() {
                out.push(entry[pos - base])
                pos += 1
            }
            k += 1
        }
        return out
    }

    #: Open for a packed upload.
    pub fn open_write(self) -> bool {
        self.close()
        self.write_flag = true
        self.prev_name = ""
        self.open_flag = true
        return true
    }

    fn _apply(self, name: str, ptype: int, raw: list[int]) -> bool {
        let i = self.store.find(name)
        if i < 0 { return true }
        var as_int = 0
        var as_float = 0.0
        if ptype == TYPE_INT8 {
            as_int = if raw[0] >= 128 { raw[0] - 256 } else { raw[0] }
            as_float = float(as_int)
        } elif ptype == TYPE_INT16 {
            let v: list[any] = __prim__.bytes_unpack("h", bytes(raw.slice(0, 2)), 0, 0)
            as_int = v[0]
            as_float = float(as_int)
        } elif ptype == TYPE_INT32 {
            let v: list[any] = __prim__.bytes_unpack("i", bytes(raw.slice(0, 4)), 0, 0)
            as_int = v[0]
            as_float = float(as_int)
        } elif ptype == TYPE_FLOAT {
            let v: list[any] = __prim__.bytes_unpack("f", bytes(raw.slice(0, 4)), 0, 0)
            as_float = v[0]
        } else {
            return false
        }
        var value = as_float
        if self.store.is_int[i] {
            if ptype == TYPE_FLOAT {
                let in_range = ie.ge(as_float, -2147483648.0) and ie.lt(as_float, 2147483648.0)
                if not in_range { return false }
                as_int = int(as_float)
            }
            value = float(as_int)
        }
        let _changed = self.store.set_index(i, value)
        self.applied += 1
        return true
    }

    fn _parse_pending(self) -> bool {
        if not self.header_done {
            if self.pending.len() < HEADER_LEN { return true }
            let p = self.pending
            let magic = p[0] | p[1] << 8
            self.write_num = p[2] | p[3] << 8
            self.write_file_len = p[4] | p[5] << 8
            if magic != MAGIC or self.write_file_len < HEADER_LEN { return false }
            self.pending = p.slice(HEADER_LEN, p.len())
            self.header_done = true
        }
        while self.pending.len() > 0 {
            let p = self.pending
            if p[0] == 0 {
                self.pending = p.slice(1, p.len())
                continue
            }
            if p.len() < 2 { return true }
            let ptype = p[0] & 0x0F
            let flags = p[0] >> 4
            let common = p[1] & 0x0F
            let name_len = (p[1] >> 4) + 1
            let vlen = _value_len(ptype)
            if flags != 0 or vlen == 0 or common + name_len > 16 or common > self.prev_name.len() {
                return false
            }
            let need = 2 + name_len + vlen
            if need > MAX_ENTRY_LEN { return false }
            if p.len() < need { return true }
            let name = self.prev_name[:common] +
                __prim__.str_decode(bytes(p.slice(2, 2 + name_len)))
            if self.write_seen >= self.write_num or
                not self._apply(name, ptype, p.slice(2 + name_len, need)) {
                return false
            }
            self.prev_name = name
            self.pending = p.slice(need, p.len())
            self.write_seen += 1
        }
        return true
    }

    fn _ingest(self, data: list[int]) -> bool {
        var at = 0
        while at < data.len() {
            if self.pending.len() == MAX_ENTRY_LEN {
                if not self._parse_pending() or self.pending.len() == MAX_ENTRY_LEN { return false }
            }
            if self.header_done and data.len() - at > self.write_file_len - self.write_ofs {
                return false
            }
            let limit = if self.header_done { MAX_ENTRY_LEN } else { HEADER_LEN }
            let n = min(data.len() - at, limit - self.pending.len())
            self.pending.extend(data.slice(at, at + n))
            at += n
            self.write_ofs += n
            if not self._parse_pending() { return false }
            if self.header_done and self.write_ofs > self.write_file_len { return false }
        }
        return true
    }

    fn _flush(self) -> bool {
        let run: list[int] = []
        var pos = self.write_ofs
        while pos in self.buffered {
            run.push(self.buffered[pos])
            self.buffered.remove(pos)
            pos += 1
        }
        return run.len() == 0 or self._ingest(run)
    }

    #: A WriteFile chunk at `offset`, buffered when out of order; `count` on success, -1 on invalid data.
    pub fn write(self, offset: int, data: list[int]) -> int {
        let count = data.len()
        if not self.open_flag or not self.write_flag or self.write_failed { return -1 }
        if offset > 65535 or
            count > 65535 - offset or
            self.header_done and offset + count > self.write_file_len {
            self.write_failed = true
            return -1
        }
        if count == 0 or offset + count <= self.write_ofs { return count }
        let skip = if offset < self.write_ofs { self.write_ofs - offset } else { 0 }
        let start = offset + skip
        var ok = true
        if start == self.write_ofs and self.buffered.len() == 0 {
            ok = self._ingest(data.slice(skip, count))
        } else {
            for k in skip..count {
                let at = offset + k
                let prior = self.buffered.get(at)
                if prior is not null and prior != data[k] {
                    ok = false
                    break
                }
                self.buffered[at] = data[k]
            }
            ok = ok and self._flush()
        }
        if not ok {
            self.write_failed = true
            return -1
        }
        return count
    }

    #: Whether the upload is complete and well formed (call before `close` on Terminate).
    pub fn finish_write(self) -> bool {
        if not self.open_flag or not self.write_flag or self.write_failed { return false }
        if not self._parse_pending() {
            self.write_failed = true
            return false
        }
        while self.pending.len() > 0 and self.pending[0] == 0 {
            self.pending = self.pending.slice(1, self.pending.len())
        }
        if not self.header_done or
            self.buffered.len() != 0 or
            self.pending.len() != 0 or
            self.write_ofs != self.write_file_len or
            self.write_seen != self.write_num {
            self.write_failed = true
            return false
        }
        return true
    }
}
