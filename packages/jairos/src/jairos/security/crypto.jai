#: The primitives jaiROS security is built from: Ed25519 signatures, X25519 key agreement,
#: ChaCha20-Poly1305 authenticated encryption (RFC 8032, 7748, 8439), SHA-512 and system entropy.

#: `n` bytes from the operating system's entropy source (raises when there is none).
pub fn random_bytes(n: int) -> bytes { return __prim__.bytes_random(n) }

#: SHA-512 of `data` (bytes or str).
pub fn sha512(data: any) -> bytes { return __prim__.bytes_sha512(data) }

#: A 32-byte key from `parts`, joined with separators: SHA-512 truncated, for key derivation.
pub fn derive(label: str, parts: list[any]) -> bytes {
    var buf = bytes(label)
    for p in parts {
        let b: bytes = if p is bytes { p } else { bytes(str(p)) }
        buf = buf.concat(bytes([0, b.len() & 255, b.len() >> 8 & 255])).concat(b)
    }
    return sha512(buf).slice(0, 32)
}

#: The Ed25519 public key of the 32-byte secret `seed`.
pub fn ed25519_public(seed: bytes) -> bytes { return __prim__.bytes_ed25519_public(seed) }

#: The 64-byte Ed25519 signature of `message` under the 32-byte secret `seed`.
pub fn ed25519_sign(seed: bytes, message: any) -> bytes { return __prim__.bytes_ed25519_sign(seed, message) }

#: Whether `signature` is a valid Ed25519 signature of `message` by `public`.
pub fn ed25519_verify(public: bytes, message: any, signature: bytes) -> bool {
    if public.len() != 32 or signature.len() != 64 { return false }
    return __prim__.bytes_ed25519_verify(public, message, signature)
}

#: The X25519 public key of the 32-byte secret `scalar`.
pub fn x25519_base(scalar: bytes) -> bytes { return __prim__.bytes_x25519_base(scalar) }

#: The X25519 shared secret of the 32-byte secret `scalar` and the peer's 32-byte public `u`;
#: raises `ValueError` on a wrong length or a low-order peer point (all-zero secret).
pub fn x25519(scalar: bytes, u: bytes) -> bytes { return __prim__.bytes_x25519(scalar, u) }

#: ChaCha20-Poly1305: `plaintext` encrypted under the 32-byte `key` and 12-byte `nonce`, with
#: `aad` authenticated too; the 16-byte tag is appended.
pub fn seal(key: bytes, nonce: bytes, aad: any, plaintext: any) -> bytes { return __prim__.bytes_aead_seal(key, nonce, aad, plaintext) }

#: The plaintext of `sealed`, or null when the tag does not verify (wrong key, nonce, aad or a
#: changed byte).
pub fn open(key: bytes, nonce: bytes, aad: any, sealed: bytes) -> bytes? { return __prim__.bytes_aead_open(key, nonce, aad, sealed) }

#: A 12-byte nonce from a 64-bit counter and a 32-bit domain.
pub fn nonce(counter: int, domain: int = 0) -> bytes {
    return bytes([
        domain & 255, domain >> 8 & 255, domain >> 16 & 255, domain >> 24 & 255,
        counter & 255, counter >> 8 & 255, counter >> 16 & 255, counter >> 24 & 255,
        counter >> 32 & 255, counter >> 40 & 255, counter >> 48 & 255, counter >> 56 & 255,
    ])
}

#: Bytes from lowercase or uppercase hex text.
pub fn unhex(text: str) -> bytes { return __prim__.bytes_from_hex(text) }

#: Compare two byte strings in time independent of where they differ.
pub fn same(a: bytes, b: bytes) -> bool {
    if a.len() != b.len() { return false }
    var d = 0
    for i in 0..a.len() { d = d | (a[i] ^ b[i]) }
    return d == 0
}
