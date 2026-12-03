#: `ros2 topic info -v` for jaiROS: every endpoint of a topic and the link each publisher and
#: subscription pair uses, with its counters.
from .link import TopicLink, topic_links
from .graph import endpoints_on, endpoint_info

#: Every publisher/subscription pair on `topic` (expanded for `node`) with its link kind
#: ("same-isolate", "cross-isolate", "shared-memory", "same-process" for two endpoints of another
#: process, or "incompatible (<policy>)") and, where this process can see them, sent and dropped
#: counts (-1 otherwise).
pub fn topic_info(node: any, topic: str) -> list[TopicLink] {
    let ctx = node.context
    let rt = ctx.runtime()
    let name = node.resolve_topic_name(topic)
    let g = ctx.domain.snapshot()
    return topic_links(g, name, ctx.domain.pid, rt.rid, ctx.domain.host, fn(pub_id: int) -> any {
        let p = rt.pubs.get(pub_id)
        if p == null {
            return null
        }
        return p.link_stats()
    })
}

#: The text `ros2 topic info -v` prints, plus the link table.
pub fn describe_topic(node: any, topic: str) -> str {
    let name = node.resolve_topic_name(topic)
    let g = node.context.domain.snapshot()
    let pubs = endpoints_on(g, name, "pub")
    let subs = endpoints_on(g, name, "sub")
    var types: list[str] = []
    for e in pubs + subs { if not types.contains(e["type"]) { types.push(e["type"]) } }
    var lines: list[str] = [f"Type: {", ".join(types)}", "", f"Publisher count: {pubs.len()}", ""]
    for e in pubs + subs {
        if e["kind"] == "sub" and
            lines.len() > 0 and
            lines[lines.len() - 1] == "" and
            not lines.contains(f"Subscription count: {subs.len()}") {
            lines.push(f"Subscription count: {subs.len()}")
            lines.push("")
        }
        let info = endpoint_info(e)
        let where_ = if e.get("remote") == true { f"process {e["pid"]}" } else { "this process" }
        lines.push(f"Node name: {e["node_name"]}")
        lines.push(f"Node namespace: {e["node_ns"]}")
        lines.push(f"Topic type: {e["type"]}")
        lines.push(f"Topic type hash: {e["hash"]}")
        lines.push(
            f"Endpoint type: {if e["kind"] == "pub" { "PUBLISHER" } else { "SUBSCRIPTION" }}"
        )
        lines.push(f"GID: {".".join(info.endpoint_gid.map(|b| f"{b:02x}"))}")
        lines.push(f"Location: {where_}")
        lines.push(f"QoS profile: {info.qos_profile.describe()}")
        lines.push("")
    }
    if subs.len() > 0 and not lines.contains(f"Subscription count: {subs.len()}") {
        lines.push(f"Subscription count: {subs.len()}")
    }
    lines.push("Links:")
    for l in topic_info(node, topic) { lines.push(f"  {repr(l)}") }
    return "\n".join(lines)
}
