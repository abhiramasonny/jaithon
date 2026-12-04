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
pub fn ed25519_sign(seed: bytes, message: any) -> bytes {
    return __prim__.bytes_ed25519_sign(seed, message)
}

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
pub fn seal(key: bytes, nonce: bytes, aad: any, plaintext: any) -> bytes {
    return __prim__.bytes_aead_seal(key, nonce, aad, plaintext)
}

#: The plaintext of `sealed`, or null when the tag does not verify (wrong key, nonce, aad or a
#: changed byte).
pub fn open(key: bytes, nonce: bytes, aad: any, sealed: bytes) -> bytes? {
    return __prim__.bytes_aead_open(key, nonce, aad, sealed)
}

#: AES-256-GCM: `plaintext` encrypted under the 32-byte `key` and 12-byte `nonce`, `aad`
#: authenticated too, the 16-byte tag appended. Only where `gcm_hardware()` (ARMv8 AES and PMULL;
#: there is no table-based fallback, which would leak timing).
pub fn gcm_seal(key: bytes, nonce: bytes, aad: any, plaintext: any) -> bytes {
    return __prim__.bytes_gcm_seal(key, nonce, aad, plaintext)
}

#: The plaintext of AES-256-GCM `sealed`, or null when the tag does not verify.
pub fn gcm_open(key: bytes, nonce: bytes, aad: any, sealed: bytes) -> bytes? {
    return __prim__.bytes_gcm_open(key, nonce, aad, sealed)
}

#: The AES-256-GCM tag of `aad` and `data` (`data` authenticated as ciphertext, not encrypted).
pub fn gcm_tag(key: bytes, nonce: bytes, aad: any, data: any) -> bytes {
    return __prim__.bytes_gcm_tag(key, nonce, aad, data)
}

#: Protect `length` bytes at `offset` of shared memory `handle`: write `data` there (or, when
#: `data` is null, take what is there), encrypted when `encrypt`, and the 16-byte AES-256-GCM tag
#: right after. The tag is computed from what this call wrote, never read back from shared memory.
pub fn gcm_seal_shm(
    handle: int,
    offset: int,
    length: int,
    key: bytes,
    nonce: bytes,
    aad: any,
    encrypt: bool,
    data: bytes? = null
) -> void {
    __prim__.bytes_gcm_seal_shm(handle, offset, length, key, nonce, aad, encrypt, data)
}

#: Copy what `gcm_seal_shm` wrote out of shared memory once, then verify (and with `decrypt`
#: decrypt) the private copy: the data, or null when it does not verify.
pub fn gcm_open_shm(
    handle: int,
    offset: int,
    length: int,
    key: bytes,
    nonce: bytes,
    aad: any,
    decrypt: bool
) -> any {
    return __prim__.bytes_gcm_open_shm(handle, offset, length, key, nonce, aad, decrypt)
}

#: Whether AES-256-GCM is available: built for and running on a CPU with ARMv8 AES and PMULL.
pub fn gcm_hardware() -> bool { return __prim__.bytes_gcm_hardware() }

#: One AES-256 block encryption, for tests.
pub fn aes_block(key: bytes, block: bytes) -> bytes { return __prim__.bytes_aes_block(key, block) }

#: A 12-byte nonce from a 64-bit counter and a 32-bit domain.
pub fn nonce(counter: int, domain: int = 0) -> bytes {
    return bytes(
        [
            domain & 255,
            domain >> 8 & 255,
            domain >> 16 & 255,
            domain >> 24 & 255,
            counter & 255,
            counter >> 8 & 255,
            counter >> 16 & 255,
            counter >> 24 & 255,
            counter >> 32 & 255,
            counter >> 40 & 255,
            counter >> 48 & 255,
            counter >> 56 & 255,
        ]
    )
}

#: Bytes from lowercase or uppercase hex text.
pub fn unhex(text: str) -> bytes { return __prim__.bytes_from_hex(text) }

#: Compare two byte strings in time independent of where they differ.
pub fn same(a: bytes, b: bytes) -> bool {
    if a.len() != b.len() { return false }
    var d = 0
    for i in 0..a.len() { d = d | a[i] ^ b[i] }
    return d == 0
}
