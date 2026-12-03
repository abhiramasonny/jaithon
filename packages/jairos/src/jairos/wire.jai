#: Helpers the generated message modules share.

#: A short description of `data` for message reprs: its length and first bytes in hex.
pub fn bytes_text(data: bytes) -> str {
    let n = data.len()
    if n <= 8 { return f"<{n} bytes {data.hex()}>" }
    return f"<{n} bytes {data.slice(0, 8).hex()}...>"
}
