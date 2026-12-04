#: Security at run time: the enclave a context runs as (from ROS_SECURITY_* like rcl), access checks on
#: local endpoints and on peers, signed identity records, and the keys that sign or encrypt links.
from std.json import parse
from .crypto import random_bytes, ed25519_sign, ed25519_verify, x25519, x25519_base, seal, open, derive, nonce, unhex
from .keystore import SecurityError, Identity, load_enclave, load_permissions, verify_cert
from .policy import Permissions, classify
from ..log import get_logger

#: What happens when security is on but artifacts are missing or a check fails: ENFORCE refuses,
#: PERMISSIVE warns and carries on (rcl's ROS_SECURITY_STRATEGY).
pub enum Strategy { ENFORCE, PERMISSIVE }

#: An endpoint or a peer the permissions do not allow.
pub class AccessDeniedError extends SecurityError {
    pub fn init(self, message: str) { super(message) }
}

#: Payload protection words in a segment header.
pub const PROTECT_NONE: int = 0
pub const PROTECT_SIGN: int = 1
pub const PROTECT_ENCRYPT: int = 2

#: A verified peer process: its enclave, X25519 key and permissions.
pub class Peer {
    pub let enclave: str
    pub let x_public: bytes
    pub let permissions: Permissions

    pub fn init(self, enclave: str, x_public: bytes, permissions: Permissions) {
        self.enclave = enclave
        self.x_public = x_public
        self.permissions = permissions
    }
}

fn _aad(segment: str, seq: int, ts: int) -> bytes { return bytes(f"{segment}|{seq}|{ts}") }

#: Protect `data` published as sample `seq` at `ts` on `segment`: an appended tag (SIGN) or
#: encryption with a tag (ENCRYPT), under the publisher's data `key`.
pub fn seal_payload(mode: int, key: bytes, segment: str, seq: int, ts: int, data: bytes) -> bytes {
    let aad = _aad(segment, seq, ts)
    if mode == PROTECT_SIGN { return data.concat(seal(key, nonce(seq), aad.concat(data), bytes([]))) }
    return seal(key, nonce(seq), aad, data)
}

#: The data inside `payload`, or null when it was changed or protected under another key.
pub fn open_payload(mode: int, key: bytes, segment: str, seq: int, ts: int, payload: bytes) -> bytes? {
    let aad = _aad(segment, seq, ts)
    if mode == PROTECT_SIGN {
        if payload.len() < 16 { return null }
        let data = payload.slice(0, payload.len() - 16)
        if open(key, nonce(seq), aad.concat(data), payload.slice(payload.len() - 16, payload.len())) == null { return null }
        return data
    }
    return open(key, nonce(seq), aad, payload)
}

fn _net_statement(domain_id: int, pid: int, host: int, ip: str, port: int, key: int, x: str, ciphers: str) -> str {
    return f"jairos net|{domain_id}|{pid}|{host}|{ip}|{port}|{key}|{x}|{ciphers}"
}

fn _truthy(v: str?) -> bool { return v != null and v.lower() == "true" }

let _NODE_SERVICES: list[str] = [
    "/get_parameters", "/get_parameter_types", "/set_parameters", "/set_parameters_atomically",
    "/describe_parameters", "/list_parameters", "/get_type_description", "/get_logger_levels",
    "/set_logger_levels",
]

#: The endpoints every node creates for itself (`/rosout`, `/parameter_events`, and serving its own
#: parameter, type description and logger services), which every enclave may use.
pub fn infrastructure(kind: str, name: str) -> bool {
    if kind == "publish" { return name == "/rosout" or name == "/parameter_events" }
    if kind == "subscribe" { return name == "/parameter_events" }
    if kind == "reply" {
        for s in _NODE_SERVICES { if name.ends_with(s) { return true } }
    }
    return false
}

#: The security state of one context.
pub class Security {
    pub let identity: Identity
    pub let keystore: str
    pub let strategy: Strategy
    pub let x_secret: bytes
    pub let x_public: bytes
    #: Peers and samples refused so far.
    pub var rejected: int
    var peers: dict[str, any]
    var warned: dict[str, bool]
    var record_key: str
    var record: dict[str, any]
    var nets: dict[str, bool]

    pub fn init(self, identity: Identity, keystore: str, strategy: Strategy) {
        self.identity = identity
        self.keystore = keystore
        self.strategy = strategy
        self.x_secret = random_bytes(32)
        self.x_public = x25519_base(self.x_secret)
        self.rejected = 0
        self.peers = {}
        self.warned = {}
        self.record_key = ""
        self.record = {}
        self.nets = {}
    }

    #: The security of a context from the environment, like rcl: `ROS_SECURITY_ENABLE=true` turns
    #: it on, `ROS_SECURITY_KEYSTORE` names the keystore, the enclave is
    #: `ROS_SECURITY_ENCLAVE_OVERRIDE`, else `--ros-args -e`, else `/`. Missing or invalid artifacts
    #: raise `SecurityError` under Enforce and warn (returning null: no security) under Permissive.
    pub static fn from_env(enclave_arg: str?, env: dict[str, str]) -> Security? {
        if not _truthy(env.get("ROS_SECURITY_ENABLE")) { return null }
        let strategy_text = env.get("ROS_SECURITY_STRATEGY") ?? "Permissive"
        var strategy = Strategy.PERMISSIVE
        if strategy_text == "Enforce" {
            strategy = Strategy.ENFORCE
        } elif strategy_text != "Permissive" {
            throw SecurityError(f"ROS_SECURITY_STRATEGY must be Enforce or Permissive, got {strategy_text}")
        }
        let enclave = env.get("ROS_SECURITY_ENCLAVE_OVERRIDE") ?? enclave_arg ?? "/"
        let keystore = env.get("ROS_SECURITY_KEYSTORE")
        try {
            if keystore == null or keystore == "" { throw SecurityError("ROS_SECURITY_ENABLE is true but ROS_SECURITY_KEYSTORE is not set") }
            return Security(load_enclave(keystore, enclave), keystore, strategy)
        } catch e: SecurityError {
            if strategy == Strategy.ENFORCE { throw SecurityError(f"security is enforced and enclave {enclave} cannot be used: {e.message}") }
            get_logger("jairos.security").warn(f"security is on (Permissive) but enclave {enclave} cannot be used, so this context runs without security: {e.message}")
            return null
        }
    }

    #: Whether failed checks refuse (Enforce) rather than warn.
    pub fn enforcing(self) -> bool { return self.strategy == Strategy.ENFORCE }

    fn deny(self, key: str, message: str) -> bool {
        self.rejected += 1
        if self.enforcing() {
            if not self.warned.has(key) {
                self.warned[key] = true
                get_logger("jairos.security").warn(message)
            }
            return false
        }
        if not self.warned.has(key) {
            self.warned[key] = true
            get_logger("jairos.security").warn(f"{message}; allowed anyway because ROS_SECURITY_STRATEGY is Permissive")
        }
        return true
    }

    fn needs_check(self, kind: str, name: str, publishes: bool) -> bool {
        let rule = self.identity.governance.rule_for(name)
        return if publishes { rule.write_access_control } else { rule.read_access_control }
    }

    #: Check that this enclave may create an endpoint on wire topic `topic`; raises
    #: `AccessDeniedError` under Enforce, warns under Permissive.
    pub fn check_local(self, topic: str, publishes: bool, who: str) -> void {
        let (kind, name) = classify(topic, publishes)
        if not self.needs_check(kind, name, publishes) or infrastructure(kind, name) { return }
        if self.identity.permissions.allows(kind, name) { return }
        let message = f"enclave {self.identity.enclave} may not {kind} {name} ({who}); its permissions in {self.keystore} do not allow it. Add it to the policy and run `jros security create_permission`"
        if self.enforcing() { throw AccessDeniedError(message) }
        self.deny(f"local {kind} {name}", message)
    }

    #: The registry record that proves which enclave process `pid` runs as.
    pub fn id_record(self, domain_id: int, pid: int, token: int) -> dict[str, any] {
        let cache_key = f"{domain_id}|{pid}|{token}"
        if self.record_key == cache_key { return self.record }
        let x = self.x_public.hex()
        let statement = f"{domain_id}|{pid}|{token}|{self.identity.enclave}|{x}"
        self.record_key = cache_key
        self.record = {
            "k": "id",
            "enclave": self.identity.enclave,
            "cert": self.identity.cert,
            "csig": self.identity.cert_sig.hex(),
            "x": x,
            "token": token,
            "sig": ed25519_sign(self.identity.seed, statement).hex(),
        }
        return self.record
    }

    #: The signature that binds this process's network address (host id, ip, port, key) and the
    #: ciphers it offers to its identity, carried in its gossiped `net` record.
    pub fn sign_net(self, domain_id: int, pid: int, host: int, ip: str, port: int, key: int, ciphers: str) -> str {
        return ed25519_sign(self.identity.seed, _net_statement(domain_id, pid, host, ip, port, key, self.x_public.hex(), ciphers)).hex()
    }

    #: Whether the identity in record `rec` of process `pid` on `host` signed that process's network
    #: address and ciphers `addr` (`[ip, port, key, signature, ciphers]`), so a copied identity
    #: record cannot be presented from another address and the cipher list cannot be downgraded.
    pub fn net_verified(self, domain_id: int, pid: int, host: int, addr: list[any], rec: dict[str, any]) -> bool {
        if addr.len() < 5 or addr[3] == null or addr[4] == null { return false }
        let key = f"{host}|{pid}|{addr}|{rec.get("sig")}"
        let known = self.nets.get(key)
        if known != null { return known }
        var ok = false
        try {
            let doc = verify_cert(self.identity.ca, rec["cert"], unhex(rec["csig"]), __prim__.time_wall() // 1_000_000_000)
            let statement = _net_statement(domain_id, pid, host, addr[0], addr[1], addr[2], rec["x"], addr[4])
            ok = doc["enclave"] == rec["enclave"] and ed25519_verify(unhex(doc["public"]), statement, unhex(addr[3]))
        } catch e: Error {
            ok = false
        }
        if not ok { get_logger("jairos.security").warn(f"process {pid} on host {host} presents an identity its network address does not prove") }
        self.nets[key] = ok
        return ok
    }

    #: The verified peer behind identity record `rec` of process `pid`, or null when it does not
    #: verify.
    pub fn peer_from(self, domain_id: int, pid: int, rec: dict[str, any]?) -> Peer? {
        if rec == null { return null }
        let r: dict[str, any] = rec
        let key = f"{pid}|{r.get("sig")}|{r.get("x")}|{r.get("enclave")}|{r.get("token")}|{r.get("csig")}|{r.get("cert")}"
        if self.peers.has(key) { return self.peers[key] }
        var found: Peer? = null
        try {
            if unhex(r["x"]).len() != 32 { throw SecurityError("its X25519 key is not 32 bytes") }
            let doc = verify_cert(self.identity.ca, r["cert"], unhex(r["csig"]), __prim__.time_wall() // 1_000_000_000)
            let statement = f"{domain_id}|{pid}|{r["token"]}|{r["enclave"]}|{r["x"]}"
            if doc["enclave"] == r["enclave"] and ed25519_verify(unhex(doc["public"]), statement, unhex(r["sig"])) {
                found = Peer(r["enclave"], unhex(r["x"]), load_permissions(self.keystore, r["enclave"], self.identity.ca))
            }
        } catch e: Error {
            get_logger("jairos.security").warn(f"process {pid} presents an identity that does not verify: {e.message}")
        }
        self.peers[key] = found
        return found
    }

    #: Whether endpoint record `rec` of another process may be linked to: its process proved its
    #: enclave and that enclave may publish (`publishes`) or subscribe on the topic.
    pub fn admit(self, peer: Peer?, rec: dict[str, any], publishes: bool) -> bool {
        let (kind, name) = classify(rec["topic"], publishes)
        let gov = self.identity.governance
        let who = f"{rec["node_ns"]}/{rec["node_name"]} (process {rec["pid"]})".replace("//", "/")
        if peer == null {
            if gov.allow_unauthenticated_participants and gov.protection(name) == PROTECT_NONE and not self.needs_check(kind, name, publishes) { return true }
            return self.deny(f"anon {rec["pid"]} {kind} {name}", f"refusing {who}: it is not authenticated by keystore {self.keystore}, so it may not {kind} {name}")
        }
        let p: Peer = peer
        if not self.needs_check(kind, name, publishes) or infrastructure(kind, name) or p.permissions.allows(kind, name) { return true }
        return self.deny(f"perm {rec["pid"]} {kind} {name}", f"refusing {who}: enclave {p.enclave} may not {kind} {name}")
    }

    #: How the data of wire topic `topic` is protected (`PROTECT_*`).
    pub fn protection(self, topic: str) -> int {
        let (_kind, name) = classify(topic, true)
        return self.identity.governance.protection(name)
    }

    fn link_key(self, peer_x: bytes, segment: str, slot: int, gen: int) -> bytes {
        return derive("jairos link key", [x25519(self.x_secret, peer_x), segment, slot, gen])
    }

    #: `key` encrypted for the reader in `slot`/`gen` of `segment`, whose process key is `peer_x`,
    #: or null when that key is unusable (wrong length or a low-order point).
    pub fn wrap(self, peer_x: bytes, segment: str, slot: int, gen: int, key: bytes) -> bytes? {
        try {
            return seal(self.link_key(peer_x, segment, slot, gen), nonce(gen, 1), segment, key)
        } catch e: ValueError {
            self.rejected += 1
            return null
        }
    }

    #: The data key a writer with process key `peer_x` wrapped for us, or null.
    pub fn unwrap(self, peer_x: bytes, segment: str, slot: int, gen: int, wrapped: bytes) -> bytes? {
        try {
            return open(self.link_key(peer_x, segment, slot, gen), nonce(gen, 1), segment, wrapped)
        } catch e: ValueError {
            self.rejected += 1
            return null
        }
    }
}
