#: Chunk compression for MCAP bags: none, lz4 (frame format) and zstd, through the runtime's optional codecs.
#: A build without libzstd or liblz4 reports them missing from `available` and raises on use.

#: Raised for an unknown or unavailable compression name.
pub class CodecError extends ValueError {
    fn init(self, message: str) { super(message) }
}

#: The compressions this runtime can read and write, always starting with `""` (none).
pub fn available() -> list[str] {
    var names: list[str] = [""]
    for name in __prim__.bytes_codecs() { names.push(name) }
    return names
}

#: The MCAP compression field for `name` (`"none"` and `"None"` mean `""`), or a `CodecError`.
pub fn normalize(name: str) -> str {
    let lower = name.lower()
    if lower == "" or lower == "none" { return "" }
    if lower == "zstd" or lower == "lz4" { return lower }
    throw CodecError(f"unknown compression {repr(name)}; use none, lz4 or zstd")
}

fn _require(name: str) -> void {
    if not available().contains(name) {
        throw CodecError(
            f"this Jaithon build has no {name} support; build with libzstd and liblz4 installed"
        )
    }
}

#: Compress `data` with the MCAP compression `name`; `level` applies to zstd (default 3, lower is faster).
pub fn compress(name: str, data: bytes, level: int = 3) -> bytes {
    if name == "" { return data }
    _require(name)
    if name == "zstd" { return __prim__.bytes_zstd(data, level) }
    return __prim__.bytes_lz4(data)
}

#: Reverse `compress`; `size` is the uncompressed size when known, which saves a reallocation.
pub fn decompress(name: str, data: bytes, size: int = 0) -> bytes {
    if name == "" { return data }
    _require(name)
    if name == "zstd" { return __prim__.bytes_unzstd(data, size) }
    if name == "lz4" { return __prim__.bytes_unlz4(data, size) }
    throw CodecError(f"unknown compression {repr(name)}")
}

#: The CRC-32 of `data`, continuing from `seed` (the CRC of what came before).
pub fn crc32(data: bytes, seed: int = 0) -> int { return __prim__.crc32(data, seed) }
