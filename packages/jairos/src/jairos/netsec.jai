#: Security for network streams: the ciphers a process offers, the key two processes share for
#: one stream, the label samples are sealed under, and the MAC on control frames.
from std.json import parse, stringify
from .security.crypto import derive, x25519, same
from .security.guard import link_cipher, ALG_GCM, ALG_CHACHA

#: Cipher names in the one order both ends of a stream pick by, so they always agree.
pub let CIPHER_ORDER: list[str] = ["aes-256-gcm", "chacha20-poly1305"]

#: The ciphers this process offers on the network (comma separated): AES-256-GCM only where
#: `link_cipher()` picks it (hardware AES), ChaCha20-Poly1305 always.
pub fn net_ciphers() -> str {
    if link_cipher() == ALG_GCM { return "aes-256-gcm,chacha20-poly1305" }
    return "chacha20-poly1305"
}

#: The cipher a stream between processes offering `mine` and `theirs` uses: the first of
#: `CIPHER_ORDER` both offer, or "" when they share none.
pub fn net_cipher(mine: str, theirs: str?) -> str {
    if theirs == null { return "" }
    let a = mine.split(",")
    let b = theirs.split(",")
    for c in CIPHER_ORDER {
        if a.contains(c) and b.contains(c) { return c }
    }
    return ""
}

#: The `seal_payload` algorithm for cipher name `cipher`.
pub fn alg_of(cipher: str) -> int {
    return if cipher == "aes-256-gcm" { ALG_GCM } else { ALG_CHACHA }
}

#: The data key of the stream from publisher `pub_gid` to subscription `sub_gid` under `cipher`:
#: X25519 between this process's identity key and the peer's, so only those two processes know it.
pub fn net_key(
    sec: any,
    peer_x: bytes,
    pub_gid: list[int],
    sub_gid: list[int],
    cipher: str
) -> bytes {
    return derive(
        "jairos net key",
        [x25519(sec.x_secret, peer_x), bytes(pub_gid).hex(), bytes(sub_gid).hex(), cipher]
    )
}

#: The label sample `seq` of a stream is sealed under (with its publication sequence and stamp),
#: so the stream sequence is authenticated too.
pub fn net_label(seq: int) -> str { return f"jairos net {seq}" }

let _UNSIGNED: list[str] = ["rsig", "a0", "host", "hpid", "gk", "gh"]

#: What a secured process signs for discovery record `rec` of process `pid` on `host`: its fields
#: (without the signature, the changing assertion stamp and what importers add), in the JSON form
#: they keep after a round trip.
pub fn record_statement(domain_id: int, pid: int, host: int, rec: dict[str, any]) -> str {
    let core: dict[str, any] = {}
    for (k, v) in rec.items() {
        if not _UNSIGNED.contains(k) { core[k] = v }
    }
    return f"jairos rec|{domain_id}|{pid}|{host}|{stringify(parse(stringify(core)))}"
}

#: HMAC-SHA512 inner and outer keys for the control frames (heartbeats, acknacks) of a stream with
#: data key `secret`.
pub fn control_keys(secret: bytes) -> list[bytes] {
    let k = derive("jairos net control", [secret])
    var inner: list[int] = []
    var outer: list[int] = []
    for i in 0..128 {
        let b = if i < k.len() { k.at(i) } else { 0 }
        inner.push(b ^ 0x36)
        outer.push(b ^ 0x5C)
    }
    return [bytes(inner), bytes(outer)]
}

#: HMAC-SHA512 of `msg` under `keys` (from `control_keys`), cut to 16 bytes.
pub fn mac16(keys: list[bytes], msg: bytes) -> bytes {
    let inner = __prim__.bytes_sha512(keys[0].concat(msg))
    return __prim__.bytes_sha512(keys[1].concat(inner)).slice(0, 16)
}

#: Whether `tag` is the MAC of `msg` under `keys`, compared in constant time.
pub fn mac_ok(keys: list[bytes], msg: bytes, tag: bytes?) -> bool {
    if tag == null { return false }
    return same(mac16(keys, msg), tag)
}
