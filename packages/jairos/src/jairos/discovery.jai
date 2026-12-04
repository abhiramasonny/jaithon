#: DDS discovery data (SPDP participants, SEDP endpoints) and the DDSI port numbers, as the DDS
#: bridge announces and reads them; ROS 2 conventions for names, types and type hashes.
from .rtps import ParamList, payload_params, param_str, locator_bytes, locator_at, duration_bytes, duration_at, entity_bytes, entity_at
from .rtps import VENDOR, ENTITY_PARTICIPANT, BUILTIN_ENDPOINTS
from .rtps import PID_PROTOCOL_VERSION, PID_VENDORID, PID_PARTICIPANT_GUID, PID_BUILTIN_ENDPOINT_SET, PID_DOMAIN_ID
from .rtps import PID_METATRAFFIC_UNICAST_LOCATOR, PID_DEFAULT_UNICAST_LOCATOR, PID_UNICAST_LOCATOR, PID_PARTICIPANT_LEASE_DURATION
from .rtps import PID_USER_DATA, PID_ENDPOINT_GUID, PID_TOPIC_NAME, PID_TYPE_NAME, PID_RELIABILITY, PID_DURABILITY, PID_HISTORY
from .rtps import PID_DEADLINE, PID_LIVELINESS, PID_LIFESPAN, PID_KEY_HASH, PID_STATUS_INFO

fn _p(fmt: str, values: list[any]) -> bytes { return __prim__.bytes_pack(0, fmt, values) }

fn _u(fmt: str, data: bytes, at: int) -> list[any] {
    return __prim__.bytes_unpack(fmt, data, at, 0)
}

#: DDSI port of SPDP multicast for `domain` (PB 7400, DG 250, d0 0).
pub fn spdp_multicast_port(domain: int) -> int { return 7400 + 250 * domain }

#: DDSI unicast discovery port of participant `index` in `domain` (d1 10, PG 2).
pub fn meta_unicast_port(domain: int, index: int) -> int {
    return 7400 + 250 * domain + 10 + 2 * index
}

#: DDSI unicast user traffic port of participant `index` in `domain` (d3 11, PG 2).
pub fn user_unicast_port(domain: int, index: int) -> int {
    return 7400 + 250 * domain + 11 + 2 * index
}

#: A remote or local DDS participant.
pub class Participant {
    pub let prefix: bytes
    pub var vendor: int
    pub var domain: int
    pub var meta: list[(str, int)]
    pub var user: list[(str, int)]
    pub var lease_ns: int
    pub var endpoints: int
    pub var user_data: str
    pub var seen: int

    pub fn init(self, prefix: bytes) {
        self.prefix = prefix
        self.vendor = 0
        self.domain = 0
        self.meta = []
        self.user = []
        self.lease_ns = 20_000_000_000
        self.endpoints = 0
        self.user_data = ""
        self.seen = 0
    }

    #: The SPDP payload announcing this participant.
    pub fn payload(self) -> bytes {
        let pl = ParamList()
        pl.add(PID_PROTOCOL_VERSION, bytes([2, 3]))
        pl.add(PID_VENDORID, bytes(VENDOR))
        pl.add(PID_PARTICIPANT_GUID, self.prefix.concat(entity_bytes(ENTITY_PARTICIPANT)))
        pl.add_u32(PID_BUILTIN_ENDPOINT_SET, self.endpoints)
        pl.add_u32(PID_DOMAIN_ID, self.domain)
        for (ip, port) in self.meta {
            pl.add(PID_METATRAFFIC_UNICAST_LOCATOR, locator_bytes(ip, port))
        }
        for (ip, port) in self.user { pl.add(PID_DEFAULT_UNICAST_LOCATOR, locator_bytes(ip, port)) }
        pl.add(PID_PARTICIPANT_LEASE_DURATION, duration_bytes(self.lease_ns))
        if self.user_data != "" { pl.add(PID_USER_DATA, octets(bytes(self.user_data))) }
        return pl.payload()
    }
}

#: A CDR sequence of octets (USER_DATA's value).
pub fn octets(data: bytes) -> bytes { return _p("I", [data.len()]).concat(data) }

fn _octets_text(v: bytes) -> str {
    if v.len() < 4 { return "" }
    let n = _u("I", v, 0)[0]
    if 4 + n > v.len() { return "" }
    var end = 4 + n
    while end > 4 and v.at(end - 1) == 0 { end -= 1 }
    return v.slice(4, end).decode()
}

#: The participant an SPDP payload announces, or null.
pub fn parse_participant(payload: bytes) -> Participant? {
    let got = payload_params(payload)
    if got == null { return null }
    let p: dict[int, list[bytes]] = got
    let guid = p.get(PID_PARTICIPANT_GUID)
    if guid == null or guid[0].len() < 16 { return null }
    let part = Participant(guid[0].slice(0, 12))
    let vendor = p.get(PID_VENDORID)
    if vendor != null and vendor[0].len() >= 2 {
        part.vendor = vendor[0].at(0) << 8 | vendor[0].at(1)
    }
    let dom = p.get(PID_DOMAIN_ID)
    if dom != null { part.domain = _u("I", dom[0], 0)[0] }
    for v in p.get(PID_METATRAFFIC_UNICAST_LOCATOR) ?? [] {
        let l = locator_at(v, 0)
        if l != null { part.meta.push(l) }
    }
    for v in p.get(PID_DEFAULT_UNICAST_LOCATOR) ?? [] {
        let l = locator_at(v, 0)
        if l != null { part.user.push(l) }
    }
    let lease = p.get(PID_PARTICIPANT_LEASE_DURATION)
    if lease != null { part.lease_ns = duration_at(lease[0], 0) }
    let set = p.get(PID_BUILTIN_ENDPOINT_SET)
    if set != null { part.endpoints = _u("I", set[0], 0)[0] }
    let ud = p.get(PID_USER_DATA)
    if ud != null { part.user_data = _octets_text(ud[0]) }
    return part
}

#: DDS reliability, durability, history and liveliness kinds as SEDP carries them.
pub const BEST_EFFORT: int = 1
pub const RELIABLE: int = 2
pub const VOLATILE: int = 0
pub const TRANSIENT_LOCAL: int = 1
pub const KEEP_LAST: int = 0
pub const KEEP_ALL: int = 1
pub const AUTOMATIC: int = 0
pub const MANUAL_BY_TOPIC: int = 2

#: A DDS writer or reader as SEDP describes it.
pub class Endpoint {
    pub let guid: bytes
    pub let writer: bool
    pub var topic: str
    pub var type_name: str
    pub var reliability: int
    pub var durability: int
    pub var history: int
    pub var depth: int
    pub var deadline_ns: int
    pub var liveliness: int
    pub var lease_ns: int
    pub var lifespan_ns: int
    pub var type_hash: str
    pub var locators: list[(str, int)]
    pub var disposed: bool

    pub fn init(self, guid: bytes, writer: bool) {
        self.guid = guid
        self.writer = writer
        self.topic = ""
        self.type_name = ""
        self.reliability = RELIABLE
        self.durability = VOLATILE
        self.history = KEEP_LAST
        self.depth = 1
        self.deadline_ns = -1
        self.liveliness = AUTOMATIC
        self.lease_ns = -1
        self.lifespan_ns = -1
        self.type_hash = ""
        self.locators = []
        self.disposed = false
    }

    #: The SEDP payload announcing this endpoint.
    pub fn payload(self) -> bytes {
        let pl = ParamList()
        pl.add(PID_ENDPOINT_GUID, self.guid)
        pl.add(
            PID_PARTICIPANT_GUID,
            self.guid.slice(0, 12).concat(entity_bytes(ENTITY_PARTICIPANT))
        )
        pl.add_str(PID_TOPIC_NAME, self.topic)
        pl.add_str(PID_TYPE_NAME, self.type_name)
        pl.add(PID_RELIABILITY, _p("I", [self.reliability]).concat(duration_bytes(100_000_000)))
        pl.add_u32(PID_DURABILITY, self.durability)
        pl.add(PID_HISTORY, _p("Ii", [self.history, self.depth]))
        pl.add(PID_DEADLINE, duration_bytes(self.deadline_ns))
        pl.add(PID_LIVELINESS, _p("I", [self.liveliness]).concat(duration_bytes(self.lease_ns)))
        if self.writer { pl.add(PID_LIFESPAN, duration_bytes(self.lifespan_ns)) }
        for (ip, port) in self.locators { pl.add(PID_UNICAST_LOCATOR, locator_bytes(ip, port)) }
        if self.type_hash != "" {
            pl.add(PID_USER_DATA, octets(bytes(f"typehash={self.type_hash};")))
        }
        return pl.payload()
    }
}

#: The endpoint an SEDP payload announces (`writer`: from the publications channel), or null.
pub fn parse_endpoint(payload: bytes, writer: bool) -> Endpoint? {
    let got = payload_params(payload)
    if got == null { return null }
    let p: dict[int, list[bytes]] = got
    let guid = p.get(PID_ENDPOINT_GUID)
    if guid == null or guid[0].len() < 16 { return null }
    let e = Endpoint(guid[0].slice(0, 16), writer)
    let topic = p.get(PID_TOPIC_NAME)
    if topic != null { e.topic = param_str(topic[0]) }
    let tn = p.get(PID_TYPE_NAME)
    if tn != null { e.type_name = param_str(tn[0]) }
    let rel = p.get(PID_RELIABILITY)
    if rel != null { e.reliability = _u("I", rel[0], 0)[0] }
    let dur = p.get(PID_DURABILITY)
    if dur != null { e.durability = _u("I", dur[0], 0)[0] }
    let hist = p.get(PID_HISTORY)
    if hist != null {
        let h = _u("Ii", hist[0], 0)
        e.history = h[0]
        e.depth = h[1]
    }
    let dl = p.get(PID_DEADLINE)
    if dl != null { e.deadline_ns = duration_at(dl[0], 0) }
    let lv = p.get(PID_LIVELINESS)
    if lv != null {
        e.liveliness = _u("I", lv[0], 0)[0]
        e.lease_ns = duration_at(lv[0], 4)
    }
    let ls = p.get(PID_LIFESPAN)
    if ls != null { e.lifespan_ns = duration_at(ls[0], 0) }
    for v in p.get(PID_UNICAST_LOCATOR) ?? [] {
        let l = locator_at(v, 0)
        if l != null { e.locators.push(l) }
    }
    let ud = p.get(PID_USER_DATA)
    if ud != null {
        let text = _octets_text(ud[0])
        let at = text.find("typehash=")
        if at >= 0 {
            let rest = text.slice(at + 9, text.len())
            let end = rest.find(";")
            e.type_hash = if end >= 0 { rest.slice(0, end) } else { rest }
        }
    }
    return e
}

#: Whether inline QoS `qos` marks a disposed or unregistered instance (SEDP removal).
pub fn disposed(qos: dict[int, list[bytes]]) -> bool {
    let st = qos.get(PID_STATUS_INFO)
    if st == null or st[0].len() < 4 { return false }
    return st[0].at(3) & 0x03 != 0
}

#: The DDS topic of ROS topic `name` (`/chatter` is `rt/chatter`), and back (null for other DDS
#: topics).
pub fn dds_topic(name: str) -> str { return "rt" + name }

pub fn ros_topic(dds: str) -> str? {
    if dds.starts_with("rt/") { return dds.slice(2, dds.len()) }
    return null
}

#: The DDS type of ROS type `pkg/msg/T` (`pkg::msg::dds_::T_`), and back.
pub fn dds_type(ros_type: str) -> str {
    let parts = ros_type.split("/")
    if parts.len() != 3 { return ros_type }
    return f"{parts[0]}::{parts[1]}::dds_::{parts[2]}_"
}

pub fn ros_type(dds: str) -> str {
    let parts = dds.split("::")
    if parts.len() != 4 or parts[2] != "dds_" or not parts[3].ends_with("_") { return dds }
    return f"{parts[0]}/{parts[1]}/{parts[3].slice(0, parts[3].len() - 1)}"
}
