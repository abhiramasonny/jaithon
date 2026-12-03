#: The display base class: properties with defaults, subscriptions with configurable QoS, status
#: entries per display (ok, warn, error), enable and disable, and the per-frame update hook.
from jairos import Durability, QoS, Reliability
from jairos.tf2 import stamp_ns
from std.render import Frame
from jaiviz.context import Pickable, VizContext

#: Status level: everything works.
pub const OK: int = 0
#: Status level: working, but something is off (no messages yet, a frame is missing).
pub const WARN: int = 1
#: Status level: the display cannot show its data.
pub const ERROR: int = 2

#: The name of a status level.
pub fn level_name(level: int) -> str {
    if level == ERROR { return "Error" }
    if level == WARN { return "Warn" }
    return "Ok"
}

#: An RGB or RGBA color property as linear floats in 0..1: accepts `[r, g, b]` floats, `[r, g, b]`
#: ints in 0..255, or RViz's `"r; g; b"` text.
pub fn parse_color(value: any, alpha: float = 1.0) -> list[float] {
    var parts: list[float] = []
    if value is str {
        for p in value.split(";") {
            let t = p.strip()
            if t.len() > 0 { parts.push(float(t)) }
        }
        return [parts[0] / 255.0, parts[1] / 255.0, parts[2] / 255.0, alpha]
    }
    var ints = true
    for v in value {
        parts.push(float(v))
        if not v is int { ints = false }
    }
    if ints and parts.len() >= 3 and (parts[0] > 1.0 or parts[1] > 1.0 or parts[2] > 1.0) {
        for k in 0..min(parts.len(), 3) { parts[k] = parts[k] / 255.0 }
    }
    if parts.len() == 3 { parts.push(alpha) }
    return parts
}

#: The linear value of an sRGB channel in 0..1.
pub fn srgb_to_linear(c: float) -> float {
    if c <= 0.04045 { return c / 12.92 }
    return ((c + 0.055) / 1.055) ** 2.4
}

fn _inverse_aces(y: float) -> float {
    let t = min(max(y, 0.0), 0.985)
    let a = 2.51 - 2.43 * t
    let b = 0.03 - 0.59 * t
    let c = -0.14 * t
    if t <= 0.0 { return 0.0 }
    return (-b + (b * b - 4.0 * a * c) ** 0.5) / (2.0 * a)
}

#: The HDR value an unlit material needs so that, after the ACES tonemap and sRGB encoding, the screen
#: shows the sRGB color `rgba` (alpha kept).
pub fn unlit_color(rgba: list[float]) -> list[float] {
    let a = if rgba.len() > 3 { rgba[3] } else { 1.0 }
    return [
        _inverse_aces(srgb_to_linear(rgba[0])),
        _inverse_aces(srgb_to_linear(rgba[1])),
        _inverse_aces(srgb_to_linear(rgba[2])),
        a,
    ]
}

#: The HDR multiplier `texture_bytes` assumes: the base color of an unlit textured material.
pub fn texture_gain() -> float { return _inverse_aces(0.985) }

fn _linear_to_srgb(c: float) -> float {
    if c <= 0.0031308 { return c * 12.92 }
    return 1.055 * c ** (1.0 / 2.4) - 0.055
}

#: For each sRGB byte, the texel byte an unlit texture with base color `texture_gain()` needs so the
#: screen shows that byte after the tonemap.
pub fn texture_bytes() -> list[int] {
    let gain = texture_gain()
    var out: list[int] = []
    for k in 0..256 {
        let hdr = _inverse_aces(srgb_to_linear(k / 255.0))
        out.push(int(min(max(_linear_to_srgb(hdr / gain), 0.0), 1.0) * 255.0 + 0.5))
    }
    return out
}

let _LINEAR: list[float] = [srgb_to_linear(k / 1023.0) for k in 0..1024]
let _UNLIT: list[float] = [_inverse_aces(srgb_to_linear(k / 1023.0)) for k in 0..1024]

fn _index(c: float) -> int { return int(min(max(c, 0.0), 1.0) * 1023.0 + 0.5) }

#: The linear albedo for a lit material of sRGB color `rgba` (alpha kept), from a 1024-step table.
pub fn lit_color(rgba: list[float]) -> list[float] {
    let a = if rgba.len() > 3 { rgba[3] } else { 1.0 }
    return [_LINEAR[_index(rgba[0])], _LINEAR[_index(rgba[1])], _LINEAR[_index(rgba[2])], a]
}

#: `unlit_color` from a 1024-step table, for per-instance colors.
pub fn unlit_color_fast(rgba: list[float]) -> list[float] {
    let a = if rgba.len() > 3 { rgba[3] } else { 1.0 }
    return [_UNLIT[_index(rgba[0])], _UNLIT[_index(rgba[1])], _UNLIT[_index(rgba[2])], a]
}

#: One display: a topic (or none), properties, status and its scene objects.
pub class Display {
    pub let kind: str
    pub var name: str
    pub var enabled: bool
    pub var props: dict[str, any]
    pub var status: dict[str, list[any]]
    pub var messages: int
    pub var last_stamp_ns: int
    pub var ctx: VizContext?
    var _subs: list[any]

    #: A display of `kind` called `name`; `props` override `defaults()`.
    pub fn init(self, kind: str, name: str, props: dict[str, any] = {}) {
        self.kind = kind
        self.name = name
        self.enabled = true
        self.props = self.defaults()
        for (k, v) in props.items() { self.props[k] = v }
        self.status = {}
        self.messages = 0
        self.last_stamp_ns = 0
        self.ctx = null
        self._subs = []
    }

    #: Default properties of this kind of display.
    pub fn defaults(self) -> dict[str, any] { return {} }

    #: The value of property `key`, or `fallback`.
    pub fn prop(self, key: str, fallback: any = null) -> any {
        return self.props.get(key, fallback)
    }

    #: A float property.
    pub fn fprop(self, key: str) -> float { return float(self.props[key]) }

    #: A color property as RGBA floats, with alpha from the `alpha` property when present.
    pub fn cprop(self, key: str) -> list[float] {
        return parse_color(self.props[key], float(self.props.get("alpha", 1.0)))
    }

    #: Change property `key` and apply it.
    pub fn set_prop(self, key: str, value: any) -> void {
        self.props[key] = value
        if self.ctx is not null { self.reconfigure() }
    }

    #: The context, which exists once the display is attached.
    pub fn context(self) -> VizContext {
        let c = self.ctx
        if c is null { throw RuntimeError(f"display {self.name} is not attached") }
        return c
    }

    #: Join `ctx`: create scene objects, then subscribe when enabled.
    pub fn attach(self, ctx: VizContext) -> void {
        self.ctx = ctx
        self.setup()
        if self.enabled {
            self.subscribe()
        } else {
            self.show(false)
        }
    }

    #: Create scene objects (override).
    pub fn setup(self) -> void { }

    #: Create subscriptions (override); use `sub`.
    pub fn subscribe(self) -> void { }

    #: Subscribe `callback` to `topic` with the display's QoS (or `qos`), counting messages.
    pub fn sub(self, msg_type: any, topic: str, callback: any, qos: QoS? = null) -> void {
        if topic.len() == 0 {
            self.set_status("Topic", ERROR, "no topic set")
            return
        }
        let q = qos ?? self.qos()
        let s = self.context().node.subscribe(msg_type, topic, callback, qos: q)
        self._subs.push(s)
        self.set_status("Topic", WARN, f"no messages received on {topic}")
    }

    #: Count one message stamped by `header` on the topic status.
    pub fn received(self, header: any = null) -> void {
        self.messages += 1
        if header is not null { self.last_stamp_ns = stamp_ns(header.stamp) }
        self.set_status("Topic", OK, f"{self.messages} messages received")
    }

    #: Drop every subscription.
    pub fn unsubscribe(self) -> void {
        let c = self.ctx
        if c is not null {
            for s in self._subs { c.node.destroy_subscription(s) }
        }
        self._subs = []
    }

    #: The QoS from the `depth`, `reliability` ("reliable" or "best_effort") and `durability`
    #: ("volatile" or "transient_local") properties.
    pub fn qos(self) -> QoS {
        let depth = int(self.props.get("depth", 5))
        let rel = str(self.props.get("reliability", "reliable")).lower()
        let dur = str(self.props.get("durability", "volatile")).lower()
        let r = if rel.starts_with("best") { Reliability.BEST_EFFORT } else { Reliability.RELIABLE }
        let d = if dur.starts_with("transient") {
            Durability.TRANSIENT_LOCAL
        } else {
            Durability.VOLATILE
        }
        return QoS(depth, reliability: r, durability: d)
    }

    #: Turn the display on or off.
    pub fn set_enabled(self, on: bool) -> void {
        if on == self.enabled { return }
        self.enabled = on
        if self.ctx is null { return }
        if on {
            self.subscribe()
            self.show(true)
        } else {
            self.unsubscribe()
            self.show(false)
            self.status = {}
        }
    }

    #: Show or hide the scene objects (override).
    pub fn show(self, visible: bool) -> void { }

    #: Per-frame work: place objects in the fixed frame, add labels and pickables (override).
    pub fn update(self) -> void { }

    #: Objects the tools can pick that the display does not list every frame (override).
    pub fn pick_objects(self) -> list[Pickable] { return [] }

    #: Draw 2D content (image panels) over the view in the overlay pass (override).
    pub fn draw_2d(self, f: Frame, width: int, height: int) -> void { }

    #: Apply changed properties: by default resubscribe and reset.
    pub fn reconfigure(self) -> void {
        if self.enabled {
            self.unsubscribe()
            self.reset()
            self.subscribe()
        }
    }

    #: Drop received data (override).
    pub fn reset(self) -> void { }

    #: Leave the context: unsubscribe and free scene objects.
    pub fn detach(self) -> void {
        self.unsubscribe()
        self.free()
        self.ctx = null
    }

    #: Release scene objects (override).
    pub fn free(self) -> void { }

    #: Set status entry `key`.
    pub fn set_status(self, key: str, level: int, text: str) -> void {
        self.status[key] = [level, text]
    }

    #: Remove status entry `key`.
    pub fn clear_status(self, key: str) -> void {
        if self.status.has(key) { self.status.remove(key) }
    }

    #: The worst status level.
    pub fn level(self) -> int {
        var worst = OK
        for v in self.status.values() { worst = max(worst, int(v[0])) }
        return worst
    }

    #: The status entries as text lines, worst first.
    pub fn status_lines(self) -> list[str] {
        var out: list[str] = []
        for lv in [ERROR, WARN, OK] {
            for (k, v) in self.status.items() {
                if v[0] == lv { out.push(f"{level_name(lv)} {k}: {v[1]}") }
            }
        }
        return out
    }

    #: The pose of the message's frame in the fixed frame, or null with a Transform error status.
    pub fn frame_of(self, header: any) -> list[float]? {
        let c = self.context()
        let m = c.header_matrix(header)
        if m is null {
            self.set_status("Transform", ERROR, c.last_error)
        } else {
            self.clear_status("Transform")
        }
        return m
    }
}
