#: The security primitives against RFC 8032 (Ed25519), RFC 7748 (X25519) and RFC 8439
#: (ChaCha20-Poly1305) test vectors, plus cross-checks generated with Python's `cryptography`.
from jairos.security.crypto import random_bytes, sha512, ed25519_public, ed25519_sign, ed25519_verify
from jairos.security.crypto import x25519, x25519_base, seal, open, unhex, derive, nonce, same
from jairos.security.crypto import gcm_seal, gcm_open, gcm_hardware, aes_block, gcm_seal_shm, gcm_open_shm
from jairos.security.guard import link_cipher, ALG_GCM, ALG_CHACHA
from std.io import read_file
from std.json import parse
from std.os import pid
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn vectors() -> dict[str, any] {
    for line in __prim__.traceback() {
        let at = line.find("test_crypto.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return parse(read_file(dir + "golden/crypto_vectors.json"))
        }
    }
    throw RuntimeError("cannot locate golden/crypto_vectors.json")
}

fn test_sha512_matches_hashlib() -> void {
    for v in vectors()["sha512"] { assert_eq(sha512(unhex(v["msg"])).hex(), v["digest"]) }
}

fn test_ed25519_rfc8032_vectors_and_cross_checks() -> void {
    let vs = vectors()["ed25519"]
    assert_true(vs.len() >= 9)
    for v in vs {
        let seed = unhex(v["sk"])
        let msg = unhex(v["msg"])
        let pk = ed25519_public(seed)
        assert_eq(pk.hex(), v["pk"], f"public key of TEST {v["name"]}")
        let sig = ed25519_sign(seed, msg)
        assert_eq(sig.hex(), v["sig"], f"signature of TEST {v["name"]}")
        assert_true(ed25519_verify(pk, msg, sig), f"verify TEST {v["name"]}")
    }
}

fn test_ed25519_rejects_changed_messages_signatures_and_keys() -> void {
    let v = vectors()["ed25519"][2]
    let seed = unhex(v["sk"])
    let pk = ed25519_public(seed)
    let msg = unhex(v["msg"])
    let sig = unhex(v["sig"])
    var bad = msg.to_list()
    bad[0] = bad[0] ^ 1
    assert_false(ed25519_verify(pk, bytes(bad), sig))
    for at in [0, 31, 32, 63] {
        var s = sig.to_list()
        s[at] = s[at] ^ 0x40
        assert_false(ed25519_verify(pk, msg, bytes(s)), f"flipped signature byte {at}")
    }
    let other = ed25519_public(unhex(vectors()["ed25519"][0]["sk"]))
    assert_false(ed25519_verify(other, msg, sig))
    var high = sig.to_list()
    high[63] = 0xFF
    assert_false(ed25519_verify(pk, msg, bytes(high)), "S >= L is rejected")
    assert_false(ed25519_verify(bytes([1, 2]), msg, sig))
}

fn test_x25519_rfc7748_vectors() -> void {
    let doc = vectors()
    for v in doc["x25519"] { assert_eq(x25519(unhex(v["k"]), unhex(v["u"])).hex(), v["out"]) }
    var k = unhex("0900000000000000000000000000000000000000000000000000000000000000")
    var u = k
    for i in 0..1000 {
        let out = x25519(k, u)
        u = k
        k = out
        if i == 0 { assert_eq(k.hex(), doc["x25519_iter"]["one"]) }
    }
    assert_eq(k.hex(), doc["x25519_iter"]["thousand"])
    let dh = doc["x25519_dh"]
    assert_eq(x25519_base(unhex(dh["a"])).hex(), dh["A"])
    assert_eq(x25519_base(unhex(dh["b"])).hex(), dh["B"])
    assert_eq(x25519(unhex(dh["a"]), unhex(dh["B"])).hex(), dh["K"])
    assert_eq(x25519(unhex(dh["b"]), unhex(dh["A"])).hex(), dh["K"])
}

fn test_chacha20_poly1305_rfc8439_vectors_and_cross_checks() -> void {
    let vs = vectors()["aead"]
    assert_eq(vs[0]["name"], "RFC 8439 2.8.2")
    assert_eq(vs[1]["name"], "RFC 8439 A.5")
    for v in vs {
        let key = unhex(v["key"])
        let n = unhex(v["nonce"])
        let aad = unhex(v["aad"])
        let pt = unhex(v["pt"])
        assert_eq(seal(key, n, aad, pt).hex(), v["ct"], v["name"])
        let back = open(key, n, aad, unhex(v["ct"]))
        assert_true(back != null, v["name"])
        assert_eq(back.hex(), v["pt"], v["name"])
    }
}

fn test_aead_rejects_any_change() -> void {
    let v = vectors()["aead"][0]
    let key = unhex(v["key"])
    let n = unhex(v["nonce"])
    let aad = unhex(v["aad"])
    let ct = unhex(v["ct"])
    for at in [0, 57, ct.len() - 17, ct.len() - 16, ct.len() - 1] {
        var c = ct.to_list()
        c[at] = c[at] ^ 1
        assert_eq(open(key, n, aad, bytes(c)), null, f"flipped byte {at}")
    }
    assert_eq(open(key, n, bytes("other"), ct), null)
    assert_eq(open(key, nonce(1), aad, ct), null)
    assert_eq(open(key, n, aad, ct.slice(0, 10)), null)
    assert_eq(open(random_bytes(32), n, aad, ct), null)
}

fn test_helpers() -> void {
    let a = random_bytes(32)
    let b = random_bytes(32)
    assert_eq(a.len(), 32)
    assert_false(same(a, b))
    assert_true(same(a, a))
    assert_eq(random_bytes(0).len(), 0)
    assert_eq(nonce(1, 2).hex(), "020000000100000000000000")
    assert_eq(derive("x", [a, "b", 3]).len(), 32)
    assert_true(same(derive("x", [a, "b"]), derive("x", [a, "b"])))
    assert_false(same(derive("x", ["ab", "c"]), derive("x", ["a", "bc"])))
    assert_throws(ValueError, || ed25519_public(bytes([1])))
    assert_throws(ValueError, || seal(bytes([1]), nonce(0), "", ""))
}

fn test_x25519_refuses_missing_short_and_low_order_points() -> void {
    let k = random_bytes(32)
    assert_throws(ValueError, || x25519(k, bytes([])))
    assert_throws(ValueError, || x25519(k, random_bytes(31)))
    assert_throws(ValueError, || x25519(k, random_bytes(33)))
    let low_order = [
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
        "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    ]
    for p in low_order { assert_throws(ValueError, || x25519(k, unhex(p))) }
    assert_eq(x25519(k, x25519_base(random_bytes(32))).len(), 32)
}

fn test_aes_256_gcm_against_the_spec_and_cryptography() -> void {
    let doc = vectors()
    let b = doc["aes_block"]
    assert_eq(aes_block(unhex(b["key"]), unhex(b["pt"])).hex(), b["ct"], "FIPS-197 AES-256")
    let vs = doc["gcm"]
    assert_true(vs.len() >= 19)
    for v in vs {
        let key = unhex(v["key"])
        let n = unhex(v["nonce"])
        let aad = unhex(v["aad"])
        assert_eq(gcm_seal(key, n, aad, unhex(v["pt"])).hex(), v["ct"], v["name"])
        let back = gcm_open(key, n, aad, unhex(v["ct"]))
        assert_true(back != null, v["name"])
        assert_eq(back.hex(), v["pt"], v["name"])
    }
    let v = vs[vs.len() - 1]
    let ct = unhex(v["ct"])
    for at in [0, 63, 64, ct.len() - 17, ct.len() - 1] {
        var c = ct.to_list()
        c[at] = c[at] ^ 1
        assert_eq(
            gcm_open(unhex(v["key"]), unhex(v["nonce"]), unhex(v["aad"]), bytes(c)),
            null,
            f"flipped byte {at}"
        )
    }
    assert_eq(gcm_open(unhex(v["key"]), nonce(3), unhex(v["aad"]), ct), null)
    assert_true(gcm_hardware())
}

fn test_this_mac_selects_the_hardware_aes_gcm_path() -> void {
    if __prim__.os_platform() == "macos" and __prim__.os_env().get("JAIROS_EXPECT_NO_AES") == null {
        assert_true(
            gcm_hardware(),
            "Apple silicon has ARMv8 AES and PMULL; AES-GCM must run on them"
        )
        assert_eq(link_cipher(), ALG_GCM)
    }
    if not gcm_hardware() { assert_eq(link_cipher(), ALG_CHACHA) }
}

fn test_shared_memory_crypto_refuses_huge_lengths_and_offsets() -> void {
    let name = f"/jrcr{pid() % 100000}"
    let h = __prim__.shm_open(name, 4096, 1)
    assert_true(h >= 0)
    let key = random_bytes(32)
    let n = nonce(1)
    let max_int = 9223372036854775807
    let gcm_max = (4294967296 - 2) * 16
    for length in [max_int, max_int - 15, max_int - 16, gcm_max + 1, 1 << 62, -1, 4096 - 15] {
        assert_throws(Error, || gcm_seal_shm(h, 0, length, key, n, "", true))
        assert_throws(Error, || gcm_open_shm(h, 0, length, key, n, "", true))
    }
    for offset in [max_int, max_int - 16, 4096, 4096 - 15, -1, -max_int] {
        assert_throws(Error, || gcm_seal_shm(h, offset, 0, key, n, "", true))
        assert_throws(Error, || gcm_open_shm(h, offset, 0, key, n, "", false))
        if offset != 4096 - 15 {
            assert_throws(Error, || __prim__.shm_read_bytes(h, offset, 1))
            assert_throws(Error, || __prim__.shm_write_bytes(h, offset, bytes([1])))
        }
    }
    assert_throws(Error, || __prim__.shm_read_bytes(h, 1, max_int))
    assert_throws(Error, || __prim__.shm_read_bytes(h, max_int, max_int))
    gcm_seal_shm(h, 4096 - 16 - 8, 8, key, n, "", true, bytes([1, 2, 3, 4, 5, 6, 7, 8]))
    assert_eq(gcm_open_shm(h, 4096 - 16 - 8, 8, key, n, "", true), bytes([1, 2, 3, 4, 5, 6, 7, 8]))
    __prim__.shm_close(h)
    __prim__.shm_unlink(name)
}
