#: Link selection between processes: mirroring this process's graph into the host registry and
#: other processes' entries back, the per-isolate port that moves samples over shared memory, and
#: the `ros2 topic info -v` view of every publisher/subscription pair.
from std.isolate import Atomic
from std.json import stringify
from std.net import Poller, READABLE
from std.time import monotonic_ns
from .host import HostRegistry
from .transport import TopicWriter, TopicReader, Loan, Inbox, segment_name, ENC_LOAN, ENC_NATIVE_BYTES
from .transport import PUSH_OK, PUSH_EVICTED, PUSH_FULL, PUSH_DROPPED
from .transport import SG_HEADER, READERS, RD_BYTES, RD_STATE, RD_PID, RD_SUB, RD_SENT, RD_DROPPED
from .transport import RD_TAKEN, RD_AGE_SUM, RD_AGE_MAX, RD_FIRST, RD_LAST, RD_REJECTED
from .qos import QoS, History, Reliability, check_compatible, policy_name
from .network import NetSender, NetLink, NetAssert, net_id, CMD_RX
from .netrx import NetReceiver
from .netsec import net_key, net_cipher, net_ciphers, alg_of, record_statement
from .security.guard import PROTECT_NONE
from .security.crypto import random_bytes, gcm_hardware
from .security.guard import ALG_GCM, open_payload

const DATA: int = 0
let SPIN_START_NS: int = (__prim__.os_env().get("JAIROS_SPIN_START_NS") ?? "").to_int() ?? 20_000
const SPIN_MIN_NS: int = 2_000
let SPIN_MAX_NS: int = (__prim__.os_env().get("JAIROS_SPIN_MAX_NS") ?? "").to_int() ?? 200_000
const HOUSEKEEP_NS: int = 50_000_000
const KEEP_ALL_DEFAULT_CAP: int = 1000

export { Loan }

#: The graph id of entity `id` of process `pid` as other processes see it.
pub fn remote_id(pid: int, id: int) -> int { return pid << 32 | id }

fn _qos_json(q: dict[str, any]) -> dict[str, any] {
    let out: dict[str, any] = {}
    for (k, v) in q.items() { out[k] = v }
    return out
}

fn _export(rec: dict[str, any], kind: str, seg: str) -> dict[str, any] {
    let out: dict[str, any] = {"k": kind}
    if kind == "node" {
        out["id"] = rec["id"]
        out["name"] = rec["name"]
        out["ns"] = rec["ns"]
        out["enclave"] = rec["enclave"]
        return out
    }
    out["id"] = rec["id"]
    out["topic"] = rec["topic"]
    out["type"] = rec["type"]
    out["hash"] = rec["hash"]
    out["qos"] = _qos_json(rec["qos"])
    out["node_id"] = rec["node_id"]
    out["node_name"] = rec["node_name"]
    out["node_ns"] = rec["node_ns"]
    out["gid"] = rec["gid"]
    if kind == "pub" {
        out["seg"] = seg
        out["a0"] = rec["assert"].load()
    } else {
        out["filter"] = rec["filter"]
        if rec.get("np") != null { out["np"] = rec["np"] }
        out["ignore_local"] = rec["ignore_local"]
    }
    return out
}

fn _qos_ints(q: dict[str, any]) -> dict[str, any] {
    let out: dict[str, any] = {}
    for (k, v) in q.items() {
        if v is float { out[k] = int(v) } else { out[k] = v }
    }
    return out
}

#: Joins a `Domain` to the host registry: local nodes and endpoints are listed there, and other
#: processes' entries appear in the graph as records with `"remote": true`.
pub class HostGraph {
    pub let reg: HostRegistry
    pub let pid: int
    pub let domain_id: int
    #: The context's security (its identity record goes into the registry), or null.
    pub var security: any

    pub fn init(self, domain_id: int, pid: int, tag: str = "") {
        self.domain_id = domain_id
        self.pid = pid
        self.reg = HostRegistry(domain_id, pid, tag)
        self.security = null
    }

    #: The segment name publisher `id` of this process uses for `topic`.
    pub fn segment_for(self, topic: str, id: int) -> str {
        return segment_name(self.domain_id, topic, self.pid, id, self.reg.token)
    }

    #: Bring the registry and the graph `g` (locked by the caller) in step. Returns whether the
    #: graph took in remote changes.
    pub fn sync(self, g: dict[str, any]) -> bool {
        if not g.has("host_out") {
            g["host_out"] = {}
            g["host_txt"] = {}
            g["host_seen"] = -1
            g["host_inc"] = {}
            g["host_a0"] = {}
        }
        let out = g["host_out"]
        let txt = g["host_txt"]
        let down = g.get("host_down") == true
        var want: dict[str, dict[str, any]] = {}
        var texts: dict[str, str] = {}
        let a0s = g["host_a0"]
        if not g.has("host_cache") { g["host_cache"] = {} }
        let cache: dict[str, list[any]] = g["host_cache"]
        var kept: dict[str, bool] = {}
        for (eid, e) in g["endpoints"].items() {
            if e.get("remote") == true or e["kind"] != "pub" { continue }
            let key = f"s{eid}"
            kept[key] = true
            var c = cache.get(key)
            if c == null {
                let segment: dict[str, any] = {"k": "seg", "seg": self.segment_for(e["topic"], eid)}
                c = ["", segment, stringify(segment)]
                cache[key] = c
            }
            want[key] = c[1]
            texts[key] = c[2]
            if not a0s.has(eid) { a0s[eid] = e["assert"].load() }
        }
        if not down {
            if self.security != null {
                want["id"] = self.security.id_record(self.domain_id, self.pid, self.reg.token)
                texts["id"] = stringify(want["id"])
            }
            for (nid, n) in g["nodes"].items() {
                if n.get("remote") == true { continue }
                let key = f"n{nid}"
                kept[key] = true
                var c = cache.get(key)
                if c == null {
                    let copy: dict[str, any] = {
                        "id": nid,
                        "name": n["name"],
                        "ns": n["ns"],
                        "enclave": n["enclave"],
                    }
                    let rec = _export(copy, "node", "")
                    c = ["", rec, stringify(rec)]
                    cache[key] = c
                }
                want[key] = c[1]
                texts[key] = c[2]
            }
            for (eid, e) in g["endpoints"].items() {
                if e.get("remote") == true { continue }
                let key = f"e{eid}"
                kept[key] = true
                let fp = if e["kind"] == "pub" { "" } else { stringify([e["filter"], e.get("np")]) }
                var c = cache.get(key)
                if c == null or c[0] != fp {
                    let seg = if e["kind"] == "pub" {
                        self.segment_for(e["topic"], eid)
                    } else {
                        ""
                    }
                    let rec = _export(e, e["kind"], seg)
                    if e["kind"] == "pub" { rec["a0"] = a0s[eid] }
                    c = [fp, rec, stringify(rec)]
                    cache[key] = c
                }
                want[key] = c[1]
                texts[key] = c[2]
            }
            for (peer, v) in g["incompat"].items() {
                if peer < 1 << 32 { continue }
                let rec: dict[str, any] = {
                    "k": "incompat",
                    "target_pid": peer >> 32,
                    "target": peer & 0xFFFFFFFF,
                    "count": v[0],
                    "policy": v[1],
                }
                if peer >= 1 << 62 {
                    let e = g["endpoints"].get(peer)
                    if e == null { continue }
                    rec["target_host"] = e["host"]
                    rec["target_pid"] = e["pid"]
                    rec["target"] = e["src_id"]
                }
                want[f"i{peer}"] = rec
            }
        }
        var changed = false
        for key in cache.keys() { if not kept.has(key) { cache.remove(key) } }
        for key in out.keys() {
            if not want.has(key) {
                self.reg.drop(out[key])
                out.remove(key)
                txt.remove(key)
                changed = true
            }
        }
        for (key, rec) in want.items() {
            let text = texts.get(key) ?? stringify(rec)
            if txt.get(key) == text and self.reg.owns(out[key]) { continue }
            let k = rec["k"]
            if self.security != null and (k == "node" or k == "pub" or k == "sub") {
                let statement = record_statement(self.domain_id, self.pid, self.reg.host_id(), rec)
                if not g.has("host_sigs") { g["host_sigs"] = {} }
                let sigs = g["host_sigs"]
                if not sigs.has(statement) { sigs[statement] = self.security.sign_text(statement) }
                rec["rsig"] = sigs[statement]
            }
            let old = out.get(key)
            out[key] = self.reg.put(rec)
            if old != null { self.reg.drop(old) }
            txt[key] = text
            changed = true
        }
        let before = g["host_seen"]
        let mine = if changed { self.reg.bump() } else { -1 }
        let now = self.reg.changes()
        if now == before { return false }
        g["host_seen"] = now
        if mine == now and before == now - 1 { return false }
        self.take_in(g)
        return true
    }

    fn take_in(self, g: dict[str, any]) -> void {
        for k in g["nodes"].keys() {
            if g["nodes"][k].get("remote") == true { g["nodes"].remove(k) }
        }
        for k in g["endpoints"].keys() {
            if g["endpoints"][k].get("remote") == true { g["endpoints"].remove(k) }
        }
        let inc_seen = g["host_inc"]
        var ids: dict[int, any] = {}
        g["ids"] = ids
        let entries = self.reg.entries()
        g["net_ids"] = {}
        var addrs: dict[str, list[any]] = {}
        var net_on = false
        for (_slot, owner, rec) in entries {
            if rec["k"] != "net" { continue }
            if rec.get("host") != null {
                addrs[f"{rec["host"]}/{rec["hpid"]}"] = [
                    rec["ip"],
                    rec["port"],
                    rec["key"],
                    rec.get("nsig"),
                    rec.get("ciph"),
                ]
            } elif owner != 0 {
                net_on = true
            }
        }
        if net_on and not g.has("net_assert") { g["net_assert"] = {} }
        let asserts: dict[int, any] = g.get("net_assert") ?? {}
        var live_asserts: dict[int, bool] = {}
        let my_host = if net_on { self.reg.host_id() } else { 0 }
        if net_on and self.security != null {
            for (_s, _o, rec) in entries {
                if rec.get("host") != null and rec["k"] == "id" {
                    self.take_net(g, rec, addrs, asserts, live_asserts, my_host, inc_seen)
                }
            }
        }
        for (slot, owner, rec) in entries {
            if rec.get("host") != null {
                if net_on and rec["k"] != "id" {
                    self.take_net(g, rec, addrs, asserts, live_asserts, my_host, inc_seen)
                }
                continue
            }
            if owner == self.pid { continue }
            let kind = rec["k"]
            if kind == "id" {
                ids[owner] = rec
            } elif kind == "node" {
                let n: dict[str, any] = {
                    "name": rec["name"],
                    "ns": rec["ns"],
                    "rid": -1,
                    "enclave": rec["enclave"],
                    "remote": true,
                    "pid": owner,
                }
                g["nodes"][remote_id(owner, rec["id"])] = n
            } elif kind == "pub" or kind == "sub" {
                let cid = remote_id(owner, rec["id"])
                let e: dict[str, any] = {
                    "id": cid,
                    "kind": kind,
                    "topic": rec["topic"],
                    "type": rec["type"],
                    "hash": rec["hash"],
                    "qos": _qos_ints(rec["qos"]),
                    "node_id": remote_id(owner, rec["node_id"]),
                    "node_name": rec["node_name"],
                    "node_ns": rec["node_ns"],
                    "gid": rec["gid"],
                    "rid": -1,
                    "remote": true,
                    "pid": owner,
                    "src_id": rec["id"],
                    "pending": null,
                    "adapter": 0,
                    "filter": null,
                    "ignore_local": false,
                }
                if kind == "pub" {
                    e["seg"] = rec["seg"]
                    e["assert"] = RemoteAssert(rec["seg"], rec["a0"])
                } else {
                    e["filter"] = rec["filter"]
                    e["ignore_local"] = rec["ignore_local"]
                }
                g["endpoints"][cid] = e
            } elif kind == "incompat" and
                rec["target_pid"] == self.pid and
                rec.get("target_host") == null {
                self.take_incompat(g, f"{owner}", rec, inc_seen)
            }
        }
        for k in asserts.keys() { if not live_asserts.has(k) { asserts.remove(k) } }
    }

    fn take_incompat(
        self,
        g: dict[str, any],
        origin: str,
        rec: dict[str, any],
        inc_seen: dict[any, any]
    ) -> void {
        let target = rec["target"]
        let key = f"{origin}:{target}"
        let before = inc_seen.get(key) ?? 0
        if rec["count"] > before {
            let seen = g["incompat"].get(target) ?? [0, 0]
            g["incompat"][target] = [seen[0] + rec["count"] - before, rec["policy"]]
            inc_seen[key] = rec["count"]
        }
    }

    fn signed(self, rec: dict[str, any], host: int, hpid: int, g: dict[str, any]) -> bool {
        if self.security == null { return false }
        let id_rec = g["net_ids"].get(f"{host}/{hpid}")
        if id_rec == null { return false }
        return self.security.signed_by(
            id_rec,
            record_statement(self.domain_id, hpid, host, rec),
            rec.get("rsig")
        )
    }

    fn take_net(
        self,
        g: dict[str, any],
        rec: dict[str, any],
        addrs: dict[str, list[any]],
        asserts: dict[int, any],
        live_asserts: dict[int, bool],
        my_host: int,
        inc_seen: dict[any, any]
    ) -> void {
        let host = rec["host"]
        let hpid = rec["hpid"]
        if host == my_host { return }
        let kind = rec["k"]
        if kind == "id" {
            let addr = addrs.get(f"{host}/{hpid}")
            if self.security == null or
                addr == null or
                not self.security.net_verified(self.domain_id, hpid, host, addr, rec) {
                return
            }
            g["net_ids"][f"{host}/{hpid}"] = rec
            return
        }
        if kind == "node" {
            let n: dict[str, any] = {
                "name": rec["name"],
                "ns": rec["ns"],
                "rid": -1,
                "enclave": rec["enclave"],
                "remote": true,
                "pid": hpid,
                "host": host,
                "signed": self.signed(rec, host, hpid, g),
            }
            g["nodes"][net_id(host, hpid, rec["id"])] = n
            return
        }
        if kind == "incompat" {
            if rec.get("target_host") == my_host and rec["target_pid"] == self.pid {
                self.take_incompat(g, f"{host}/{hpid}", rec, inc_seen)
            }
            return
        }
        if kind != "pub" and kind != "sub" { return }
        let addr = addrs.get(f"{host}/{hpid}")
        if addr == null { return }
        let cid = net_id(host, hpid, rec["id"])
        let e: dict[str, any] = {"id": cid, "kind": kind, "topic": rec["topic"], "type": rec["type"], "hash": rec["hash"], "qos": _qos_ints(rec["qos"]), "node_id": net_id(host, hpid, rec["node_id"]), "node_name": rec["node_name"], "node_ns": rec["node_ns"], "gid": rec["gid"], "rid": -1, "remote": true, "pid": hpid, "host": host, "net": if kind == "sub" and rec.get("np") != null {
            [addr[0], rec["np"], addr[2]]
        } else {
            addr
        }, "src_id": rec["id"], "ciph": addr[4], "signed": self.signed(rec, host, hpid, g), "pending": null, "adapter": 0, "filter": null, "ignore_local": false}
        if kind == "pub" {
            var a = asserts.get(cid)
            if a == null {
                a = Atomic(monotonic_ns())
                asserts[cid] = a
            }
            live_asserts[cid] = true
            e["assert"] = NetAssert(a, 0)
        } else {
            e["filter"] = rec["filter"]
            e["ignore_local"] = rec["ignore_local"]
        }
        g["endpoints"][cid] = e
    }

    #: Whether the registry moved since `seen`.
    pub fn moved(self, seen: int) -> bool { return self.reg.changes() != seen }
}

#: The liveliness assertion time of a publisher in another process: the steady time of its last
#: publish as its segment records it, or its creation time before that.
pub class RemoteAssert {
    pub let segment: str
    pub let created: int
    var handle: int

    pub fn init(self, segment: str, created: int) {
        self.segment = segment
        self.created = created
        self.handle = 0
    }

    pub fn load(self) -> int {
        if self.handle <= 0 {
            let h = __prim__.shm_open(self.segment, 0, 0)
            if h < 0 { return self.created }
            self.handle = h
        }
        return max(self.created, __prim__.shm_load_u64(self.handle, 64))
    }
}

class _Attached {
    pub let reader: TopicReader
    pub let gid: list[int]
    pub let cap: int
    pub let keep_all: bool
    #: How the segment protects payloads, what this reader's governance requires, the writer
    #: process's X25519 key and the unwrapped data key.
    pub var mode: int
    pub var alg: int
    pub var need: int
    pub var peer_x: any
    pub var key: any

    pub fn init(self, reader: TopicReader, gid: list[int], cap: int, keep_all: bool) {
        self.reader = reader
        self.gid = gid
        self.cap = cap
        self.keep_all = keep_all
        self.mode = 0
        self.alg = 0
        self.need = 0
        self.peer_x = null
        self.key = null
    }
}

#: One isolate's end of the host transport: its doorbell, the segments of its publishers that have
#: subscribers in other processes, and its subscriptions' attachments to other processes' segments.
pub class HostPort {
    pub let reg: HostRegistry
    pub let slot: int
    let rt: any
    let graph: HostGraph
    let bell: int
    var writers: dict[int, TopicWriter]
    var staged: dict[int, (int, int)]
    var readers: dict[int, dict[int, _Attached]]
    var spin: int
    var next_housekeep: int
    var polls: int
    #: The publishing side of network links, or null when this process is off the network.
    pub let net: any
    #: The receiving side (`netrx.NetReceiver`), or null when this process is off the network.
    pub let recv: any
    let rx_poller: any

    pub fn init(self, rt: any, graph: HostGraph, inbox: Inbox) {
        self.rt = rt
        self.graph = graph
        self.reg = graph.reg
        self.slot = inbox.slot
        self.bell = self.reg.bell(inbox.slot)
        self.writers = {}
        self.staged = {}
        self.readers = {}
        self.spin = SPIN_START_NS
        self.next_housekeep = 0
        self.polls = 0
        let shared = rt.domain.net
        self.net = if shared != null { NetSender(shared) } else { null }
        self.recv = if shared != null { NetReceiver(rt, shared, shared.fault) } else { null }
        if shared != null { shared.commands.send([CMD_RX, self.recv.sock.fd, inbox.slot]) }
        self.rx_poller = null
        if shared != null {
            let p = Poller()
            p.register(self.recv.sock, READABLE)
            self.rx_poller = p
        }
    }

    #: Open a network stream from publisher `p` to the subscription `rec` on another host, or null
    #: when this process is off the network.
    pub fn net_link(
        self,
        p: any,
        rec: dict[str, any],
        reliable: bool,
        keep_all: bool,
        cap: int,
        peer: any = null
    ) -> NetLink? {
        if self.net == null or rec.get("net") == null { return null }
        let sender: NetSender = self.net
        let sec = self.rt.ctx.security
        let sid = self.rt.domain.next_id()
        if sec == null { return sender.open(sid, p.id, rec, reliable, keep_all, cap) }
        let mode = sec.net_protection(p.topic)
        if mode == PROTECT_NONE { return sender.open(sid, p.id, rec, reliable, keep_all, cap) }
        if peer == null {
            if sec.protection(p.topic) != PROTECT_NONE { return null }
            return sender.open(sid, p.id, rec, reliable, keep_all, cap)
        }
        let cipher = net_cipher(net_ciphers(), rec.get("ciph"))
        if cipher == "" { return null }
        return sender.open(
            sid,
            p.id,
            rec,
            reliable,
            keep_all,
            cap,
            mode,
            net_key(sec, peer.x_public, p.gid, rec["gid"], cipher),
            alg_of(cipher)
        )
    }

    #: Queue the sample `p` is publishing on network stream `link`; returns a `PUSH_*` code.
    pub fn net_push(self, p: any, link: NetLink, msg: any, ts: int, seq: int) -> int {
        let sender: NetSender = self.net
        return sender.push(p.id, link, msg, seq, ts, max(p.qos.keep_all_timeout_ns, 0))
    }

    #: Close network stream `link`.
    pub fn net_close(self, link: NetLink) -> void {
        if self.net == null { return }
        let sender: NetSender = self.net
        sender.close(link)
    }

    #: Send every datagram batched in this isolate.
    pub fn flush_net(self) -> void {
        if self.net == null { return }
        let sender: NetSender = self.net
        sender.flush()
    }

    #: The segment of publisher `p`, created on first use.
    pub fn writer(self, p: any) -> TopicWriter {
        let found = self.writers.get(p.id)
        if found != null { return found }
        let q = p.qos
        let depth = if q.history == History.KEEP_ALL { max(q.depth, 16) } else { q.depth }
        let sec = self.rt.ctx.security
        let mode = if sec != null { sec.protection(p.topic) } else { 0 }
        let plain_size = if p.msg_type.PLAIN {
            p.msg_type.NATIVE_SIZE + (if mode > 0 {
                16
            } else {
                0
            })
        } else {
            0
        }
        let w = TopicWriter(
            self.reg,
            self.graph.segment_for(p.topic, p.id),
            plain_size,
            depth,
            self.slot
        )
        if mode > 0 { w.protect(mode, random_bytes(32)) }
        self.writers[p.id] = w
        self.reg.bump()
        return w
    }

    #: The reader slot of the remote subscription `rec` in publisher `p`'s segment, creating the
    #: segment first: `(slot, generation)`, or `(-1, 0)` until the subscriber attaches. On a
    #: protected segment the data key is wrapped for the reader's process (`peer`).
    pub fn link_for(self, p: any, rec: dict[str, any], peer: any = null) -> (int, int) {
        let w = self.writer(p)
        w.reap_readers()
        let found = w.reader_slot(rec["pid"], rec["src_id"])
        if found[0] >= 0 and w.mode > 0 and peer != null {
            let wrapped = self.rt.ctx.security.wrap(
                peer.x_public,
                w.name,
                found[0],
                found[1],
                w.key
            )
            if wrapped != null { w.grant(found[0], wrapped) }
        }
        return found
    }

    #: Queue the sample being published by `p` for the reader slot `slot`/`gen`, writing it into
    #: the segment once per publish. Returns a `PUSH_*` code.
    pub fn push(
        self,
        p: any,
        slot: int,
        gen: int,
        msg: any,
        ts: int,
        seq: int,
        expires: int
    ) -> int {
        let w = self.writer(p)
        let timeout = if p.qos.reliability == Reliability.RELIABLE {
            max(p.qos.keep_all_timeout_ns, 0)
        } else {
            0
        }
        let held = self.staged.get(p.id)
        var ref = -1
        if held != null and held[0] == seq {
            ref = held[1]
        } else {
            if held != null { w.release(held[1]) }
            self.staged.remove(p.id)
            ref = w.stage(msg.to_native(), ts, seq, expires, monotonic_ns(), timeout)
            if ref < 0 { return if w.keep_all(slot) { PUSH_FULL } else { PUSH_DROPPED } }
            self.staged[p.id] = (seq, ref)
        }
        return w.push(ref, slot, gen, max(p.qos.keep_all_timeout_ns, 0))
    }

    #: Use `loan` as the sample `p` is publishing now (no copy).
    pub fn stage_loan(self, p: any, loan: Loan, ts: int, seq: int, expires: int) -> void {
        let w = self.writer(p)
        w.stamp(loan.ref, loan.length, ts, seq, expires, monotonic_ns())
        if w.mode > 0 and w.protect_slot(loan.ref, loan.length, seq, ts) < 0 {
            throw RuntimeError(
                f"{p.topic} is signed or encrypted: loans need AES-GCM hardware (ARMv8 AES and PMULL) and 16 bytes after the {loan.length} written"
            )
        }
        w.loans += 1
        self.staged[p.id] = (seq, loan.ref)
    }

    #: A slot of publisher `p`'s segment to fill in place.
    pub fn loan(self, p: any, size: int) -> Loan {
        let w = self.writer(p)
        let extra = if w.mode > 0 { 16 } else { 0 }
        return w.loan(size + extra, max(p.qos.keep_all_timeout_ns, 0))
    }

    #: Finish `p`'s publish: drop the writer's reference, ring the subscribers' doorbells and hand
    #: network samples on (sent now unless `batching`, inside a callback).
    pub fn published(self, p: any, batching: bool = false) -> void {
        if self.net != null {
            let sender: NetSender = self.net
            sender.published(p.id, batching)
        }
        let w = self.writers.get(p.id)
        if w == null { return }
        let held = self.staged.get(p.id)
        if held != null {
            self.staged.remove(p.id)
            w.release(held[1])
        }
        w.ring()
    }

    #: `(sent, dropped)` of `p`'s link to reader slot `slot`.
    pub fn counters(self, p: any, slot: int) -> (int, int) {
        let w = self.writers.get(p.id)
        if w == null { return (0, 0) }
        return w.counters(slot)
    }

    #: `(bytes copied, loans)` through `p`'s segment.
    pub fn writer_stats(self, p: any) -> (int, int) {
        let w = self.writers.get(p.id)
        if w == null { return (0, 0) }
        return (w.copied, w.loans)
    }

    #: `(bytes copied, loans)` into subscription `sub_id` from other processes.
    pub fn reader_stats(self, sub_id: int) -> (int, int) {
        var copied = 0
        var loans = 0
        for a in (self.readers.get(sub_id) ?? {}).values() {
            copied += a.reader.copied
            loans += a.reader.loans
        }
        return (copied, loans)
    }

    #: Attach subscription `s` to the segments of the remote publishers `recs` and leave those of
    #: publishers that are gone.
    pub fn sync_sub(self, s: any, recs: list[dict[str, any]]) -> void {
        var mine = self.readers.get(s.id)
        if mine == null {
            if recs.len() == 0 { return }
            mine = {}
            self.readers[s.id] = mine
        }
        let attached: dict[int, _Attached] = mine
        var changed = false
        var live: dict[int, bool] = {}
        let keep_all = s.qos.history == History.KEEP_ALL
        let cap = if s.qos.depth > 0 { s.qos.depth } else { KEEP_ALL_DEFAULT_CAP }
        let reliable = s.qos.reliability != Reliability.BEST_EFFORT
        let sec = self.rt.ctx.security
        for rec in recs {
            live[rec["id"]] = true
            if attached.has(rec["id"]) { continue }
            let r = TopicReader.attach(
                rec["seg"],
                self.reg.pid,
                self.slot,
                s.id,
                cap,
                keep_all,
                reliable
            )
            if r == null { continue }
            let a = _Attached(r, rec["gid"], cap, keep_all)
            a.mode = r.protection() & 255
            a.alg = r.protection() >> 8
            a.need = if sec != null { sec.protection(s.topic) } else { 0 }
            a.peer_x = rec.get("xpub")
            attached[rec["id"]] = a
            changed = true
        }
        for pid in attached.keys() {
            if not live.has(pid) {
                attached[pid].reader.detach()
                attached.remove(pid)
                changed = true
            }
        }
        if changed { self.reg.bump() }
    }

    #: How many publishers in other processes subscription `sub_id` is attached to.
    pub fn attached(self, sub_id: int) -> int { return (self.readers.get(sub_id) ?? {}).len() }

    #: Leave every segment subscription `sub_id` is attached to.
    pub fn close_sub(self, sub_id: int) -> void {
        let mine = self.readers.get(sub_id)
        if mine == null { return }
        for a in mine.values() { a.reader.detach() }
        self.readers.remove(sub_id)
        self.reg.bump()
    }

    #: Remove publisher `pub_id`'s segment.
    pub fn close_pub(self, pub_id: int) -> void {
        let w = self.writers.get(pub_id)
        if w == null { return }
        w.close()
        self.writers.remove(pub_id)
        self.reg.bump()
    }

    #: Remove every segment this isolate's publishers created (on shutdown).
    pub fn close_all(self) -> void {
        for id in self.writers.keys() { self.close_pub(id) }
        if self.recv != null { self.recv.close() }
        if self.net != null { self.net.close_socket() }
    }

    #: Move queued samples from other processes into their subscriptions, samples of one
    #: subscription from several publishers in source-timestamp order. Returns how many.
    pub fn drain(self) -> int {
        var n = if self.recv != null { self.recv.drain() } else { 0 }
        if self.readers.len() == 0 { return n }
        for (sub_id, mine) in list(self.readers.items()) {
            let s = self.rt.subs.get(sub_id)
            if s == null { continue }
            let loaned = s.loaned
            let time = self.rt.domain.time
            var batch: list[list[any]] = []
            for (pub_id, a) in list(mine.items()) {
                let r = a.reader
                loop {
                    if not self.rt.subs.has(sub_id) or not self.readers.has(sub_id) { break }
                    if a.keep_all and s.queued() >= a.cap { break }
                    let ref = r.pop()
                    if ref < 0 { break }
                    let hd = r.header(ref)
                    var payload: any = null
                    var enc = ENC_NATIVE_BYTES
                    if a.mode > 0 or a.need > 0 {
                        let got = self.unprotect(a, r, ref, hd, loaned)
                        if got == null {
                            r.reject()
                            continue
                        }
                        payload = got
                        if loaned {
                            payload = Loan.private(got, r.name)
                            enc = ENC_LOAN
                        }
                    } elif loaned {
                        payload = r.take_loan(ref, hd[0])
                        enc = ENC_LOAN
                    } else {
                        payload = r.take_bytes(ref, hd[0])
                    }
                    r.note(hd[1], time.system_ns())
                    let entry: list[any] = [
                        DATA,
                        sub_id,
                        payload,
                        hd[1],
                        pub_id,
                        hd[2],
                        enc,
                        hd[3],
                        null,
                        0,
                    ]
                    batch.push([entry, a.gid])
                }
            }
            if batch.len() > 1 and mine.len() > 1 { batch = sorted(batch, |b| b[0][3]) }
            for b in batch {
                if not self.rt.subs.has(sub_id) { break }
                let entry: list[any] = b[0]
                let hook = s.intercept
                if hook != null and entry[6] == ENC_NATIVE_BYTES and hook(entry) {
                    self.rt.completions += 1
                    n += 1
                    continue
                }
                s.enqueue(entry, b[1])
                n += 1
            }
        }
        return n
    }

    fn unprotect(self, a: _Attached, r: TopicReader, ref: int, hd: list[int], loaned: bool) -> any {
        let sec = self.rt.ctx.security
        if a.mode < a.need and (sec == null or sec.enforcing()) or a.mode > 0 and hd[0] < 16 {
            r.drop(ref)
            return null
        }
        if a.mode == 0 {
            return if loaned { r.take_loan(ref, hd[0]) } else { r.take_bytes(ref, hd[0]) }
        }
        if a.key == null and sec != null and a.peer_x != null {
            let (state, wrapped, gen) = r.wrapped_key()
            if state == 1 { a.key = sec.unwrap(a.peer_x, r.name, r.slot, gen, wrapped) }
        }
        if a.key == null {
            r.drop(ref)
            return null
        }
        if a.alg != ALG_GCM {
            return open_payload(
                a.mode,
                a.key,
                r.name,
                hd[2],
                hd[1],
                r.take_bytes(ref, hd[0]),
                a.alg
            )
        }
        if not gcm_hardware() {
            r.drop(ref)
            return null
        }
        let out = r.verify(ref, hd[0] - 16, a.mode, a.key, hd[2], hd[1])
        r.drop(ref)
        return out
    }

    fn any_ready(self) -> bool {
        for mine in self.readers.values() {
            for a in mine.values() { if a.reader.ready() { return true } }
        }
        return false
    }

    #: Housekeeping for isolates that publish without spinning; returns whether the registry moved
    #: since this isolate last looked.
    pub fn poll(self) -> bool {
        self.polls += 1
        if self.polls & 63 == 0 {
            let now = monotonic_ns()
            if now >= self.next_housekeep { self.housekeep(now) }
        }
        return self.rt.domain.host_moved()
    }

    fn housekeep(self, now: int) -> void {
        if now < self.next_housekeep { return }
        self.next_housekeep = now + HOUSEKEEP_NS
        if self.recv != null { self.recv.housekeep(now) }
        self.reg.heartbeat(self.slot, now)
        self.reg.reap()
        for w in self.writers.values() { if w.reap_readers() > 0 { self.reg.bump() } }
    }

    #: Block until an inbox entry, a sample from another process or a graph change arrives, or the
    #: steady clock reaches `until_ns` (negative waits forever). Spins briefly on the doorbell, then
    #: sleeps on it. Returns how many entries were handled.
    pub fn wait(self, until_ns: int) -> int {
        let rt = self.rt
        let h = self.reg.handle
        let bell = self.bell
        let began = monotonic_ns()
        let rxfd = if self.recv != null { self.recv.sock.fd } else { -1 }
        self.flush_net()
        loop {
            if not rt.ctx.ok() { return 0 }
            let n = rt.pump()
            if n > 0 {
                self.adapt(monotonic_ns() - began)
                return n
            }
            let now = monotonic_ns()
            self.housekeep(now)
            if until_ns >= 0 and now >= until_ns { return 0 }
            let seen = __prim__.shm_load_u32(h, bell)
            var end = now + self.spin
            if until_ns >= 0 and until_ns < end { end = until_ns }
            var spins = 0
            while __prim__.shm_load_u32(h, bell) == seen and monotonic_ns() < end {
                spins += 1
                if rxfd >= 0 and spins & 3 == 0 and __prim__.net_wait(rxfd, 1, 0) > 0 { break }
            }
            if __prim__.shm_load_u32(h, bell) != seen { continue }
            if rxfd >= 0 and __prim__.net_wait(rxfd, 1, 0) > 0 { continue }
            if until_ns >= 0 and monotonic_ns() >= until_ns { continue }
            let on_socket = rxfd >= 0 and self.readers.len() == 0
            if on_socket {
                self.reg.sleep_on_socket(self.slot, self.recv.port)
            } else {
                __prim__.shm_store_u32(h, bell + 4, 1)
            }
            if rxfd >= 0 and not on_socket {
                let _armed = __prim__.net_poller_set(rt.domain.net.poller_fd, rxfd, 1)
            }
            let word = __prim__.shm_fetch_add_u32(h, bell, 0)
            if word == seen and
                (rxfd < 0 or __prim__.net_wait(rxfd, 1, 0) <= 0) and
                rt.inbox.len() == 0 and
                not self.any_ready() and
                not self.graph.moved(rt.domain.host_seen) {
                let cap = if until_ns < 0 {
                    100_000_000
                } else {
                    min(100_000_000, until_ns - monotonic_ns())
                }
                if cap > 0 {
                    if on_socket {
                        let _ready = self.rx_poller.wait(float(min(cap, 50_000_000)) / 1e9)
                    } else {
                        __prim__.shm_wait_u32(h, bell, word, cap)
                    }
                }
            }
            __prim__.shm_store_u32(h, bell + 4, 0)
        }
    }

    fn adapt(self, waited: int) -> void {
        if waited < SPIN_MAX_NS {
            self.spin = min(SPIN_MAX_NS, max(self.spin, waited + waited // 2))
        } else {
            self.spin = max(SPIN_MIN_NS, self.spin // 2)
        }
    }
}

#: One publisher/subscription pair on a topic as `topic_info` reports it.
pub class TopicLink {
    #: Fully qualified node name and type of the publisher.
    pub let publisher: str
    pub let subscription: str
    #: "same-isolate", "cross-isolate", "shared-memory", "network", or "incompatible (<policy>)".
    pub let kind: str
    #: Samples sent on the link (-1 when this process cannot see the counter).
    pub let sent: int
    #: Samples dropped on the link (-1 when this process cannot see the counter).
    pub let dropped: int
    #: Samples the subscriber took, -1 when unknown (shared memory links count them).
    pub var taken: int
    #: Mean and largest publish-to-take age in milliseconds (shared memory links; -1 otherwise).
    pub var age_ms: float
    pub var age_max_ms: float
    #: Take rate in Hz over the link's life (shared memory links; -1 otherwise).
    pub var rate_hz: float
    #: Samples the subscriber refused (security: failed authentication or decryption).
    pub var rejected: int

    pub fn init(self, publisher: str, subscription: str, kind: str, sent: int, dropped: int) {
        self.publisher = publisher
        self.subscription = subscription
        self.kind = kind
        self.sent = sent
        self.dropped = dropped
        self.taken = -1
        self.age_ms = -1.0
        self.age_max_ms = -1.0
        self.rate_hz = -1.0
        self.rejected = 0
    }

    #: The counters as `ros2 topic info -v` style text (empty when none are visible).
    pub fn counters(self) -> str {
        if self.sent < 0 { return "" }
        var out = f"sent {self.sent}, dropped {self.dropped}"
        if self.taken >= 0 {
            out = out + f", taken {self.taken}"
            if self.taken > 0 {
                out = out + f", age {self.age_ms:.3f} ms (max {self.age_max_ms:.3f})"
            }
            if self.rate_hz >= 0.0 { out = out + f", {self.rate_hz:.1f} Hz" }
        }
        if self.rejected > 0 { out = out + f", rejected {self.rejected}" }
        return out
    }

    fn __repr__(self) -> str {
        var counts = if self.sent < 0 { "" } else { f", sent={self.sent}, dropped={self.dropped}" }
        if self.taken >= 0 { counts = counts + f", taken={self.taken}" }
        if self.rejected > 0 { counts = counts + f", rejected={self.rejected}" }
        return f"TopicLink({self.publisher} -> {self.subscription}: {self.kind}{counts})"
    }
}

fn _fqn(e: dict[str, any]) -> str {
    let ns = e["node_ns"]
    let base = if ns == "/" { "/" + e["node_name"] } else { ns + "/" + e["node_name"] }
    var where_ = if e.get("remote") == true { f" pid {e["pid"]}" } else { "" }
    if e.get("net") != null { where_ = f" pid {e["pid"]} at {e["net"][0]}" }
    return base + where_
}

fn _shm_link(
    who_p: str,
    who_s: str,
    e_pub: dict[str, any],
    e_sub: dict[str, any],
    my_pid: int
) -> TopicLink {
    let seg = if e_pub.get("remote") == true { e_pub["seg"] } else { e_pub.get("seg_local") ?? "" }
    if seg == "" { return TopicLink(who_p, who_s, "shared-memory", -1, -1) }
    let h = __prim__.shm_open(seg, 0, 0)
    if h < 0 { return TopicLink(who_p, who_s, "shared-memory", 0, 0) }
    let sub_pid = if e_sub.get("remote") == true { e_sub["pid"] } else { my_pid }
    let sub_id = if e_sub.get("remote") == true { e_sub["src_id"] } else { e_sub["id"] }
    var out = TopicLink(who_p, who_s, "shared-memory", 0, 0)
    for r in 0..READERS {
        let at = SG_HEADER + r * RD_BYTES
        if __prim__.shm_load_u32(h, at + RD_STATE) != 2 { continue }
        if __prim__.shm_load_u64(h, at + RD_PID) != sub_pid or
            __prim__.shm_load_u64(h, at + RD_SUB) != sub_id {
            continue
        }
        out = TopicLink(
            who_p,
            who_s,
            "shared-memory",
            __prim__.shm_load_u64(h, at + RD_SENT),
            __prim__.shm_load_u64(h, at + RD_DROPPED)
        )
        let taken = __prim__.shm_load_u64(h, at + RD_TAKEN)
        out.taken = taken
        out.rejected = __prim__.shm_load_u64(h, at + RD_REJECTED)
        if taken > 0 {
            out.age_ms = float(__prim__.shm_load_u64(h, at + RD_AGE_SUM)) / float(taken) / 1e6
            out.age_max_ms = float(__prim__.shm_load_u64(h, at + RD_AGE_MAX)) / 1e6
        }
        let span = __prim__.shm_load_u64(h, at + RD_LAST) - __prim__.shm_load_u64(h, at + RD_FIRST)
        if taken > 1 and span > 0 { out.rate_hz = float(taken - 1) * 1e9 / float(span) }
    }
    __prim__.shm_close(h)
    return out
}

#: Every publisher/subscription pair on `topic` in graph `g` with the link it uses and, where this
#: process can see them, its counters (`ros2 topic info -v` plus links). `local_stats(pub_id)` maps
#: a publisher of this isolate to its `link_stats()`.
pub fn topic_links(
    g: dict[str, any],
    topic: str,
    my_pid: int,
    my_rid: int,
    host: any,
    local_stats: any
) -> list[TopicLink] {
    var pubs: list[dict[str, any]] = []
    var subs: list[dict[str, any]] = []
    for e in g["endpoints"].values() {
        if e["topic"] != topic { continue }
        if e["kind"] == "pub" { pubs.push(e) } else { subs.push(e) }
    }
    var out: list[TopicLink] = []
    for p in sorted(pubs, |e| e["id"]) {
        let stats = if p.get("remote") == true { null } else { local_stats(p["id"]) }
        for s in sorted(subs, |e| e["id"]) {
            let who_p = f"{_fqn(p)} ({p["type"]})"
            let who_s = f"{_fqn(s)} ({s["type"]})"
            let reasons = check_compatible(QoS.from_dict(p["qos"]), QoS.from_dict(s["qos"]))
            if reasons.len() > 0 or p["type"] != s["type"] {
                let why = if p["type"] != s["type"] {
                    "type"
                } else {
                    policy_name(reasons[0].policy)
                }
                out.push(TopicLink(who_p, who_s, f"incompatible ({why})", 0, 0))
                continue
            }
            let p_remote = p.get("remote") == true
            let s_remote = s.get("remote") == true
            if p.get("host") != null or s.get("host") != null {
                var sent = -1
                var dropped = -1
                if stats != null {
                    for l in stats {
                        if l.peer == s["id"] {
                            sent = l.sent
                            dropped = l.dropped
                        }
                    }
                }
                out.push(TopicLink(who_p, who_s, "network", sent, dropped))
                continue
            }
            let same_process = p_remote == s_remote and (not p_remote or p["pid"] == s["pid"])
            if not same_process {
                var pe = p
                if not p_remote and host != null {
                    let copy: dict[str, any] = {}
                    for (k, v) in p.items() { copy[k] = v }
                    copy["seg_local"] = host.segment_for(p["topic"], p["id"])
                    pe = copy
                }
                out.push(_shm_link(who_p, who_s, pe, s, my_pid))
                continue
            }
            let kind = if p_remote {
                "same-process"
            } elif p["rid"] == s["rid"] {
                "same-isolate"
            } else {
                "cross-isolate"
            }
            var sent = -1
            var dropped = -1
            if stats != null {
                for l in stats {
                    if l.peer == s["id"] {
                        sent = l.sent
                        dropped = l.dropped
                    }
                }
            }
            out.push(TopicLink(who_p, who_s, kind, sent, dropped))
        }
    }
    return out
}
