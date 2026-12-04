#: Keystores laid out like SROS2's (public/, private/, enclaves/<path>/), with Ed25519 identities and
#: permissions signed by the keystore's CA: create, add enclaves, apply policies, list, load.
from std.io import Path, read_file, write_file
from std.json import parse, stringify
from std.os import run
from .crypto import random_bytes, ed25519_public, ed25519_sign, ed25519_verify, unhex
from .policy import Permissions, Governance, PolicyError, parse_policy, parse_governance, default_governance_xml

const IDENTITY_DAYS: int = 3650

#: A keystore or enclave that is missing, malformed or not signed by its CA.
pub class SecurityError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

fn _secret(path: Path, text: str) -> void {
    write_file(path.to_str(), text)
    run(["/bin/chmod", "600", path.to_str()])
}

fn _sign_file(seed: bytes, path: Path) -> void {
    write_file(path.to_str() + ".sig", ed25519_sign(seed, read_file(path.to_str())).hex() + "\n")
}

fn _verify_file(ca: bytes, path: Path) -> str {
    let p = path.to_str()
    if not path.exists() { throw SecurityError(f"{p} is missing") }
    if not Path(p + ".sig").exists() { throw SecurityError(f"{p}.sig is missing") }
    let text = read_file(p)
    let sig = unhex(read_file(p + ".sig").strip())
    if not ed25519_verify(ca, text, sig) {
        throw SecurityError(
            f"{p} is not signed by the keystore's CA (changed or from another keystore)"
        )
    }
    return text
}

#: The directory of enclave `name` (`/` is the enclaves directory itself, as in SROS2).
pub fn enclave_dir(keystore: str, name: str) -> Path {
    let rel = name.strip("/")
    let base = Path(keystore).join("enclaves")
    return if rel == "" { base } else { base.join(rel) }
}

fn _ca_seed(keystore: str) -> bytes {
    let p = Path(keystore).join("private", "ca.key")
    if not p.exists() {
        throw SecurityError(
            f"{keystore} is not a keystore (no private/ca.key); create one with `jros security create_keystore {keystore}`"
        )
    }
    return unhex(read_file(p.to_str()).strip())
}

#: The CA public key of `keystore`.
pub fn ca_public(keystore: str) -> bytes {
    let p = Path(keystore).join("public", "ca.pub")
    if not p.exists() { throw SecurityError(f"{keystore} is not a keystore (no public/ca.pub)") }
    return unhex(read_file(p.to_str()).strip())
}

#: Create a keystore at `root` (a new CA key and the default governance). Returns false when one
#: exists already.
pub fn create_keystore(root: str, data_protection: str = "ENCRYPT") -> bool {
    let r = Path(root)
    if r.join("private", "ca.key").exists() { return false }
    for d in ["public", "private", "enclaves"] { r.join(d).mkdir(parents: true, exist_ok: true) }
    let seed = random_bytes(32)
    _secret(r.join("private", "ca.key"), seed.hex() + "\n")
    write_file(r.join("public", "ca.pub").to_str(), ed25519_public(seed).hex() + "\n")
    let gov = r.join("public", "governance.xml")
    write_file(gov.to_str(), default_governance_xml(data_protection))
    _sign_file(seed, gov)
    return true
}

#: Create enclave `name`: an identity key, its certificate signed by the CA, the governance and an
#: allow-everything permissions document (narrow it with `create_permission`). Returns false when
#: the enclave exists already.
pub fn create_enclave(keystore: str, name: str) -> bool {
    if not name.starts_with("/") {
        throw SecurityError(
            f"enclave names are absolute paths like /talker_listener/talker, got {name}"
        )
    }
    let ca = _ca_seed(keystore)
    let dir = enclave_dir(keystore, name)
    if dir.join("identity.json").exists() { return false }
    dir.mkdir(parents: true, exist_ok: true)
    let seed = random_bytes(32)
    _secret(dir.join("key"), seed.hex() + "\n")
    let now = __prim__.time_wall() // 1_000_000_000
    let cert: dict[str, any] = {
        "enclave": name,
        "public": ed25519_public(seed).hex(),
        "not_before": now - 60,
        "not_after": now + IDENTITY_DAYS * 86400,
    }
    write_file(dir.join("identity.json").to_str(), stringify(cert) + "\n")
    _sign_file(ca, dir.join("identity.json"))
    write_file(
        dir.join("ca.pub").to_str(),
        read_file(Path(keystore).join("public", "ca.pub").to_str())
    )
    for f in ["governance.xml", "governance.xml.sig"] {
        write_file(dir.join(f).to_str(), read_file(Path(keystore).join("public", f).to_str()))
    }
    write_permissions(keystore, Permissions.allow_all(name))
    return true
}

#: Sign and store `perms` as its enclave's permissions.
pub fn write_permissions(keystore: str, perms: Permissions) -> void {
    let dir = enclave_dir(keystore, perms.enclave)
    if not dir.join("identity.json").exists() {
        throw SecurityError(
            f"enclave {perms.enclave} does not exist in {keystore}; create it with `jros security create_enclave {keystore} {perms.enclave}`"
        )
    }
    let p = dir.join("permissions.json")
    write_file(p.to_str(), perms.to_json() + "\n")
    _sign_file(_ca_seed(keystore), p)
}

#: Apply the rules a policy file gives enclave `name` (SROS2's `create_permission`).
pub fn create_permission(keystore: str, name: str, policy_file: str) -> Permissions {
    let rules = parse_policy(read_file(policy_file), policy_file)
    let mine = rules.get(name)
    if mine == null {
        throw PolicyError(
            f"{policy_file} has no <enclave path=\"{name}\">; it lists {rules.keys()}"
        )
    }
    let perms = Permissions(name, mine)
    write_permissions(keystore, perms)
    let dir = enclave_dir(keystore, name)
    write_file(dir.join("permissions.xml").to_str(), read_file(policy_file))
    return perms
}

#: Every enclave in `keystore`, sorted.
pub fn list_enclaves(keystore: str) -> list[str] {
    let base = Path(keystore).join("enclaves")
    if not base.is_dir() { throw SecurityError(f"{keystore} is not a keystore (no enclaves/)") }
    var out: list[str] = []
    for p in base.walk() {
        if p.name() == "identity.json" {
            let doc = parse(read_file(p.to_str()))
            out.push(doc["enclave"])
        }
    }
    return sorted(out)
}

#: Create the keystore if needed, the enclaves named and those the policies list, and apply the
#: policies (SROS2's `generate_artifacts`). Returns the enclaves touched.
pub fn generate_artifacts(
    keystore: str,
    enclaves: list[str],
    policy_files: list[str]
) -> list[str] {
    create_keystore(keystore)
    var touched: list[str] = []
    for e in enclaves {
        create_enclave(keystore, e)
        touched.push(e)
    }
    for f in policy_files {
        let rules = parse_policy(read_file(f), f)
        for (name, _r) in rules.items() {
            create_enclave(keystore, name)
            create_permission(keystore, name, f)
            if not touched.contains(name) { touched.push(name) }
        }
    }
    return touched
}

#: A loaded, verified enclave: its secret key, certificate, permissions and governance.
pub class Identity {
    pub let enclave: str
    pub let seed: bytes
    pub let public: bytes
    pub let cert: str
    pub let cert_sig: bytes
    pub let ca: bytes
    pub let permissions: Permissions
    pub let governance: Governance

    pub fn init(
        self,
        enclave: str,
        seed: bytes,
        public: bytes,
        cert: str,
        cert_sig: bytes,
        ca: bytes,
        permissions: Permissions,
        governance: Governance
    ) {
        self.enclave = enclave
        self.seed = seed
        self.public = public
        self.cert = cert
        self.cert_sig = cert_sig
        self.ca = ca
        self.permissions = permissions
        self.governance = governance
    }
}

#: Check a certificate text against `ca`; returns its document.
pub fn verify_cert(ca: bytes, cert: str, sig: bytes, now: int) -> dict[str, any] {
    if not ed25519_verify(ca, cert, sig) {
        throw SecurityError("the identity certificate is not signed by the keystore's CA")
    }
    let doc = parse(cert)
    if now < doc["not_before"] or now > doc["not_after"] {
        throw SecurityError(f"the identity certificate of {doc["enclave"]} is not valid now")
    }
    return doc
}

#: The permissions of enclave `name`, verified against the keystore's CA.
pub fn load_permissions(keystore: str, name: str, ca: bytes) -> Permissions {
    let text = _verify_file(ca, enclave_dir(keystore, name).join("permissions.json"))
    let perms = Permissions.from_doc(parse(text))
    if perms.enclave != name {
        throw SecurityError(f"the permissions of {name} name enclave {perms.enclave}")
    }
    return perms
}

#: Load enclave `name` of `keystore`, verifying every document against the keystore's CA.
pub fn load_enclave(keystore: str, name: str) -> Identity {
    let dir = enclave_dir(keystore, name)
    if not dir.join("identity.json").exists() {
        throw SecurityError(
            f"enclave {name} not found in keystore {keystore} ({dir.to_str()}/identity.json); create it with `jros security create_enclave {keystore} {name}`"
        )
    }
    let ca = ca_public(keystore)
    let cert_path = dir.join("identity.json")
    let cert = _verify_file(ca, cert_path)
    let sig = unhex(read_file(cert_path.to_str() + ".sig").strip())
    let doc = verify_cert(ca, cert, sig, __prim__.time_wall() // 1_000_000_000)
    let seed = unhex(read_file(dir.join("key").to_str()).strip())
    let public = ed25519_public(seed)
    if public.hex() != doc["public"] {
        throw SecurityError(f"the key of enclave {name} does not match its certificate")
    }
    let gov = parse_governance(_verify_file(ca, dir.join("governance.xml")))
    return Identity(name, seed, public, cert, sig, ca, load_permissions(keystore, name, ca), gov)
}
