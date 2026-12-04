#: Access control as SROS2 writes it: policy XML (enclaves, profiles, allow and deny rules per topic,
#: service and action with `*` wildcards), governance XML, and the rules each endpoint is checked by.
from std.json import stringify
from std.xml import Element, parse as parse_xml

#: A permissions or governance document that cannot be read.
pub class PolicyError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

#: `*` and `?` wildcards as POSIX fnmatch without FNM_PATHNAME (`*` also matches `/`), as DDS
#: permissions match names.
pub fn fnmatch(pattern: str, name: str) -> bool {
    var p = 0
    var n = 0
    var star = -1
    var mark = 0
    while n < name.len() {
        if p < pattern.len() and (pattern[p] == "?" or pattern[p] == name[n]) {
            p += 1
            n += 1
        } elif p < pattern.len() and pattern[p] == "*" {
            star = p
            mark = n
            p += 1
        } elif star >= 0 {
            p = star + 1
            mark += 1
            n = mark
        } else {
            return false
        }
    }
    while p < pattern.len() and pattern[p] == "*" { p += 1 }
    return p == pattern.len()
}

#: What an endpoint on wire topic `topic` asks for: `(kind, name)` where kind is publish or
#: subscribe (topics), request or reply (service clients and servers), call or execute (action
#: clients and servers), and name the ROS topic, service or action.
pub fn classify(topic: str, publishes: bool) -> (str, str) {
    var svc: str? = null
    var client = false
    if topic.starts_with("rq/") and topic.ends_with("Request") {
        svc = topic.slice(2, topic.len() - 7)
        client = publishes
    } elif topic.starts_with("rr/") and topic.ends_with("Reply") {
        svc = topic.slice(2, topic.len() - 5)
        client = not publishes
    }
    if svc != null {
        let s: str = svc
        for suffix in ["/_action/send_goal", "/_action/cancel_goal", "/_action/get_result"] {
            if s.ends_with(suffix) {
                return (if client { "call" } else { "execute" }, s.slice(0, s.len() - suffix.len()))
            }
        }
        return (if client { "request" } else { "reply" }, s)
    }
    for suffix in ["/_action/feedback", "/_action/status"] {
        if topic.ends_with(suffix) {
            return (if publishes {
                "execute"
            } else {
                "call"
            }, topic.slice(0, topic.len() - suffix.len()))
        }
    }
    return (if publishes { "publish" } else { "subscribe" }, topic)
}

#: One allow or deny rule: `kind` (publish, subscribe, request, reply, call, execute) on names
#: matching any of `patterns`.
pub class Rule {
    pub let kind: str
    pub let allow: bool
    pub let patterns: list[str]

    pub fn init(self, kind: str, allow: bool, patterns: list[str]) {
        self.kind = kind
        self.allow = allow
        self.patterns = patterns
    }

    pub fn matches(self, kind: str, name: str) -> bool {
        if self.kind != kind { return false }
        for p in self.patterns { if fnmatch(p, name) { return true } }
        return false
    }

    fn __repr__(self) -> str {
        return f"Rule({if self.allow { "ALLOW" } else { "DENY" }} {self.kind} {self.patterns})"
    }
}

#: The permissions of one enclave: deny rules win, then allow rules, and anything else is denied.
pub class Permissions {
    pub let enclave: str
    pub var rules: list[Rule]

    pub fn init(self, enclave: str, rules: list[Rule]) {
        self.enclave = enclave
        self.rules = rules
    }

    #: Permission to grant everything (what `create_enclave` starts an enclave with).
    pub static fn allow_all(enclave: str) -> Permissions {
        var rules: list[Rule] = []
        for k in ["publish", "subscribe", "request", "reply", "call", "execute"] {
            rules.push(Rule(k, true, ["*"]))
        }
        return Permissions(enclave, rules)
    }

    #: Whether `kind` on `name` is allowed.
    pub fn allows(self, kind: str, name: str) -> bool {
        for r in self.rules { if not r.allow and r.matches(kind, name) { return false } }
        for r in self.rules { if r.allow and r.matches(kind, name) { return true } }
        return false
    }

    #: The canonical JSON text that keystores sign.
    pub fn to_json(self) -> str {
        var rules: list[dict[str, any]] = []
        for r in self.rules {
            rules.push({"kind": r.kind, "allow": r.allow, "patterns": r.patterns})
        }
        return stringify({"enclave": self.enclave, "rules": rules})
    }

    #: Read `to_json` output.
    pub static fn from_doc(doc: dict[str, any]) -> Permissions {
        var rules: list[Rule] = []
        for r in doc["rules"] {
            var pats: list[str] = []
            for p in r["patterns"] { pats.push(p) }
            rules.push(Rule(r["kind"], r["allow"], pats))
        }
        return Permissions(doc["enclave"], rules)
    }
}

fn _expand(ns: str, node: str, name: str) -> str {
    let base = if ns == "/" or ns == "" {
        ""
    } else {
        if ns.starts_with("/") {
            ns
        } else {
            "/" + ns
        }
    }
    if name.starts_with("~") {
        let node_fq = base + "/" + node
        return node_fq + name.slice(1, name.len())
    }
    if name.starts_with("/") { return name }
    return base + "/" + name
}

fn _access(e: Element, attr: str, where_: str) -> bool? {
    let v = e.get(attr)
    if v == null { return null }
    if v == "ALLOW" { return true }
    if v == "DENY" { return false }
    throw PolicyError(f"{where_}: {attr}=\"{v}\" must be ALLOW or DENY (line {e.line})")
}

#: Read an SROS2 policy document: the rules of every enclave it lists, by enclave path.
#: Topic, service and action names are expanded against each profile's `ns` and `node` (`~` is
#: the node's private namespace); profiles of one enclave add up.
pub fn parse_policy(text: str, source: str = "policy") -> dict[str, list[Rule]] {
    var root: Element = Element("none")
    try {
        root = parse_xml(text)
    } catch e: Error {
        throw PolicyError(f"{source}: not XML: {e.message}")
    }
    if root.name != "policy" {
        throw PolicyError(f"{source}: the root element is <{root.name}>, expected <policy>")
    }
    let enclaves = root.find("enclaves")
    if enclaves == null { throw PolicyError(f"{source}: <policy> has no <enclaves>") }
    var out: dict[str, list[Rule]] = {}
    let groups = [
        ("topics", "topic", ["publish", "subscribe"]),
        ("services", "service", ["request", "reply"]),
        ("actions", "action", ["call", "execute"]),
    ]
    for enc in enclaves.find_all("enclave") {
        let path = enc.get("path")
        if path == null { throw PolicyError(f"{source}: <enclave> without path (line {enc.line})") }
        var rules: list[Rule] = out.get(path) ?? []
        let profiles = enc.find("profiles")
        if profiles == null { throw PolicyError(f"{source}: enclave {path} has no <profiles>") }
        for prof in profiles.find_all("profile") {
            let ns = prof.get("ns") ?? "/"
            let node = prof.get("node") ?? "*"
            for (group, item, kinds) in groups {
                for block in prof.find_all(group) {
                    var names: list[str] = []
                    for t in block.find_all(item) {
                        names.push(_expand(ns, node, t.text_content().strip()))
                    }
                    for k in kinds {
                        let allow = _access(block, k, f"{source}: enclave {path} <{group}>")
                        if allow != null { rules.push(Rule(k, allow, names)) }
                    }
                }
            }
        }
        out[path] = rules
    }
    return out
}

#: Per-topic governance: which names it covers and how they are protected.
pub class TopicRule {
    pub let expression: str
    pub let read_access_control: bool
    pub let write_access_control: bool
    #: NONE, SIGN or ENCRYPT.
    pub let data_protection: str

    pub fn init(
        self,
        expression: str,
        read_access_control: bool,
        write_access_control: bool,
        data_protection: str
    ) {
        self.expression = expression
        self.read_access_control = read_access_control
        self.write_access_control = write_access_control
        self.data_protection = data_protection
    }
}

#: The governance options of a domain (SROS2's governance.xml).
pub class Governance {
    pub let allow_unauthenticated_participants: bool
    pub let enable_join_access_control: bool
    pub let rtps_protection: str
    pub let discovery_protection: str
    pub let liveliness_protection: str
    pub let topics: list[TopicRule]

    pub fn init(
        self,
        allow_unauthenticated_participants: bool = false,
        enable_join_access_control: bool = true,
        rtps_protection: str = "SIGN",
        discovery_protection: str = "ENCRYPT",
        liveliness_protection: str = "ENCRYPT",
        topics: list[TopicRule]? = null
    ) {
        self.allow_unauthenticated_participants = allow_unauthenticated_participants
        self.enable_join_access_control = enable_join_access_control
        self.rtps_protection = rtps_protection
        self.discovery_protection = discovery_protection
        self.liveliness_protection = liveliness_protection
        self.topics = topics ?? [TopicRule("*", true, true, "ENCRYPT")]
    }

    #: The first topic rule whose expression matches `name` (with or without DDS's `rt` prefix),
    #: or a rule that leaves `name` unprotected and open.
    pub fn rule_for(self, name: str) -> TopicRule {
        let bare = if name.starts_with("/") { name.slice(1, name.len()) } else { name }
        for r in self.topics {
            var e = r.expression
            if e.starts_with("rt/") { e = e.slice(3, e.len()) }
            if e.starts_with("/") { e = e.slice(1, e.len()) }
            if fnmatch(e, bare) { return r }
        }
        return TopicRule("", false, false, "NONE")
    }

    #: 0 for NONE, 1 for SIGN, 2 for ENCRYPT, for the data of topic `name`.
    pub fn protection(self, name: str) -> int {
        let kind = self.rule_for(name).data_protection
        if kind == "ENCRYPT" { return 2 }
        if kind == "SIGN" { return 1 }
        return 0
    }
}

fn _bool(e: Element?, fallback: bool) -> bool {
    if e == null { return fallback }
    let t = e.text_content().strip().lower()
    if t == "true" or t == "1" { return true }
    if t == "false" or t == "0" { return false }
    throw PolicyError(f"governance: <{e.name}> must be true or false, got {t}")
}

fn _kind(e: Element?, fallback: str) -> str {
    if e == null { return fallback }
    let t = e.text_content().strip().upper()
    if t == "NONE" or t == "SIGN" or t == "ENCRYPT" { return t }
    if t == "SIGN_WITH_ORIGIN_AUTHENTICATION" { return "SIGN" }
    if t == "ENCRYPT_WITH_ORIGIN_AUTHENTICATION" { return "ENCRYPT" }
    throw PolicyError(f"governance: <{e.name}> must be NONE, SIGN or ENCRYPT, got {t}")
}

#: Read a DDS-Security governance document as SROS2 generates it (the first domain rule).
pub fn parse_governance(text: str) -> Governance {
    let root = parse_xml(text)
    var rule: Element? = null
    for e in root.iter("domain_rule") {
        if rule == null { rule = e }
    }
    if rule == null { throw PolicyError("governance: no <domain_rule>") }
    let r: Element = rule
    var topics: list[TopicRule] = []
    let access = r.find("topic_access_rules")
    if access != null {
        for t in access.find_all("topic_rule") {
            let ex = t.find("topic_expression")
            topics.push(TopicRule(if ex == null {
                "*"
            } else {
                ex.text_content().strip()
            }, _bool(t.find("enable_read_access_control"), true), _bool(t.find("enable_write_access_control"), true), _kind(t.find("data_protection_kind"), "ENCRYPT")))
        }
    }
    return Governance(_bool(r.find("allow_unauthenticated_participants"), false), _bool(r.find("enable_join_access_control"), true), _kind(r.find("rtps_protection_kind"), "SIGN"), _kind(r.find("discovery_protection_kind"), "ENCRYPT"), _kind(r.find("liveliness_protection_kind"), "ENCRYPT"), if topics.len() > 0 {
        topics
    } else {
        null
    })
}

#: The governance document a new keystore starts with (SROS2's default: authenticated participants
#: only, access control on, every topic's data encrypted).
pub fn default_governance_xml(data_protection: str = "ENCRYPT") -> str {
    return "\n".join(
        [
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
            "<dds>",
            "  <domain_access_rules>",
            "    <domain_rule>",
            "      <domains><id_range><min>0</min><max>230</max></id_range></domains>",
            "      <allow_unauthenticated_participants>false</allow_unauthenticated_participants>",
            "      <enable_join_access_control>true</enable_join_access_control>",
            "      <discovery_protection_kind>ENCRYPT</discovery_protection_kind>",
            "      <liveliness_protection_kind>ENCRYPT</liveliness_protection_kind>",
            "      <rtps_protection_kind>SIGN</rtps_protection_kind>",
            "      <topic_access_rules>",
            "        <topic_rule>",
            "          <topic_expression>*</topic_expression>",
            "          <enable_discovery_protection>true</enable_discovery_protection>",
            "          <enable_liveliness_protection>true</enable_liveliness_protection>",
            "          <enable_read_access_control>true</enable_read_access_control>",
            "          <enable_write_access_control>true</enable_write_access_control>",
            "          <metadata_protection_kind>ENCRYPT</metadata_protection_kind>",
            f"          <data_protection_kind>{data_protection}</data_protection_kind>",
            "        </topic_rule>",
            "      </topic_access_rules>",
            "    </domain_rule>",
            "  </domain_access_rules>",
            "</dds>",
            "",
        ]
    )
}
