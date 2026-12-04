#: Readers for the oracle's little-endian binary goldens and bitwise float comparison.
from std.io import read_bytes
from std.os import env, home_dir
from std.io.path import Path

#: The dataset folder holding the robot_localization bags and goldens (RL_DATA overrides it).
pub fn data_dir() -> str {
    return env("RL_DATA") ?? f"{home_dir()}/Developer/datasets/robot-localization-test-bags"
}

#: The golden file `name` under the dataset's goldens folder, or null when it is not there.
pub fn golden(name: str) -> str? {
    let p = f"{data_dir()}/goldens/{name}"
    return if Path(p).exists() { p } else { null }
}

#: `count` doubles from byte `offset` of `data`.
pub fn f64s(data: bytes, offset: int, count: int) -> list[float] {
    return __prim__.bytes_unpack(f"{count}d", data, offset, 0)[0]
}

#: `count` int64 values from byte `offset` of `data`.
pub fn i64s(data: bytes, offset: int, count: int) -> list[int] {
    return __prim__.bytes_unpack(f"{count}q", data, offset, 0)[0]
}

#: The 64 IEEE bits of `x` as a signed integer.
pub fn bits(x: float) -> int {
    return __prim__.bytes_unpack("q", __prim__.bytes_pack(0, "d", [x]), 0, 0)[0]
}

#: True when `a` and `b` have the same bits (so -0.0 differs from 0.0 and equal NaNs match).
pub fn same(a: float, b: float) -> bool { return bits(a) == bits(b) }

#: Read a whole binary file.
pub fn load(path: str) -> bytes { return read_bytes(path) }
