#: PX4's parameter system for JaiPX4: every parameter PX4 SITL uses on the x500, by name and by PX4's used index
#: (alphabetical), int32 or float32 values, change tracking, and `param_hash_check` for MAVLink's `_HASH_CHECK`.
from std.linalg import round32
from .param_table import PARAMS
from .params import Params

let _CRC_TABLE: list[int] = _crc_table()

fn _crc_table() -> list[int] {
    let t: list[int] = [0] * 256
    for i in 0..256 {
        var c = i
        for _k in 0..8 { c = if c & 1 == 1 { 0xEDB88320 ^ c >> 1 } else { c >> 1 } }
        t[i] = c
    }
    return t
}

#: PX4 `crc32part`: CRC-32 (reflected 0xEDB88320) over `data`, continuing from `crc`, no final inversion.
pub fn crc32part(data: list[int], crc: int) -> int {
    var c = crc
    for b in data { c = _CRC_TABLE[(c ^ b) & 0xFF] ^ c >> 8 }
    return c
}

fn _value_bytes(v: float, is_int: bool) -> list[int] {
    let packed = if is_int {
        __prim__.bytes_pack(0, "i", [int(v)])
    } else {
        __prim__.bytes_pack(0, "f", [v])
    }
    return packed.to_list()
}

#: The parameter set: values start at the SITL x500 boot values; `version` counts changes (`parameter_update`).
pub class ParamStore {
    pub var names: list[str]
    pub var is_int: list[bool]
    pub var volatile: list[bool]
    pub var values: list[float]
    pub var defaults: list[float]
    pub var version: int
    var index: dict[str, int]

    pub fn init(self) {
        self.names = []
        self.is_int = []
        self.volatile = []
        self.values = []
        self.defaults = []
        self.index = {}
        self.version = 0
        for (name, is_int, vol, value, _fw) in PARAMS {
            self.index[name] = self.names.len()
            self.names.push(name)
            self.is_int.push(is_int)
            self.volatile.push(vol)
            self.values.push(value)
            self.defaults.push(value)
        }
    }

    #: Number of parameters (PX4's `param_count_used`).
    pub fn count(self) -> int { return self.names.len() }

    #: Used index of `name`, or -1.
    pub fn find(self, name: str) -> int { return self.index.get(name) ?? -1 }

    #: Whether `name` exists.
    pub fn has(self, name: str) -> bool { return name in self.index }

    #: Value of `name`; raises `KeyError` for an unknown name.
    pub fn get(self, name: str) -> float {
        let i = self.index.get(name)
        if i is null { throw KeyError(f"unknown parameter {name}") }
        return self.values[i ?? 0]
    }

    #: `get` as an int.
    pub fn get_int(self, name: str) -> int { return int(self.get(name)) }

    #: `get` as a bool (non-zero).
    pub fn get_bool(self, name: str) -> bool { return self.get(name) != 0.0 }

    #: Set by index, stored as int32 or float32; true when the value changed.
    pub fn set_index(self, i: int, value: float) -> bool {
        let v = if self.is_int[i] { float(int(value)) } else { round32(value) }
        if v == self.values[i] or v != v and self.values[i] != self.values[i] { return false }
        self.values[i] = v
        self.version += 1
        return true
    }

    #: Set `name`; raises `KeyError` for an unknown name. True when the value changed.
    pub fn set(self, name: str, value: float) -> bool {
        let i = self.index.get(name)
        if i is null { throw KeyError(f"unknown parameter {name}") }
        return self.set_index(i ?? 0, value)
    }

    #: Restore every parameter to its SITL x500 boot value.
    pub fn reset_all(self) -> void {
        for i in 0..self.values.len() { let _c = self.set_index(i, self.defaults[i]) }
    }

    #: PX4 `param_hash_check`: CRC-32 over each non-volatile name and its 4 value bytes.
    pub fn hash(self) -> int {
        var h = 0
        for i in 0..self.names.len() {
            if self.volatile[i] { continue }
            h = crc32part(self.names[i].to_bytes().to_list(), h)
            h = crc32part(_value_bytes(self.values[i], self.is_int[i]), h)
        }
        return h
    }

    #: A `jaipx4.params.Params` holding these values, for the flight core's buffer setup.
    pub fn to_params(self) -> Params {
        let p = Params()
        for i in 0..self.names.len() { p.values[self.names[i]] = self.values[i] }
        return p
    }
}
