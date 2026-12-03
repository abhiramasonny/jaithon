#: Config files: jaiviz's own `.jaiviz.yaml` (load and save) and RViz2 `.rviz` files, whose known
#: displays, global options, view and tool topics are mapped onto jaiviz's displays and properties.
from jaiyaml import safe_dump, safe_load
from std.io import read_file, write_file
from jaiviz.registry import KINDS, make_display

#: A config: the fixed frame, background, frame rate, view, displays and tool topics, plus what an
#: `.rviz` file named that jaiviz does not draw.
pub class VizConfig {
    pub var fixed_frame: str
    pub var background: list[int]
    pub var frame_rate: int
    pub var view: dict[str, any]
    pub var displays: list[dict[str, any]]
    pub var tools: dict[str, str]
    pub var skipped: list[str]

    #: The defaults RViz starts with.
    pub fn init(self) {
        self.fixed_frame = "map"
        self.background = [48, 48, 48]
        self.frame_rate = 30
        self.view = {
            "kind": "Orbit",
            "distance": 10.0,
            "yaw": 0.785,
            "pitch": 0.785,
            "focal": [0.0, 0.0, 0.0],
        }
        self.displays = []
        self.tools = {
            "2D Pose Estimate": "/initialpose",
            "2D Goal Pose": "/goal_pose",
            "Publish Point": "/clicked_point",
        }
        self.skipped = []
    }

    #: The config as plain data, the `.jaiviz.yaml` layout.
    pub fn to_data(self) -> dict[str, any] {
        return {
            "fixed_frame": self.fixed_frame,
            "background": self.background,
            "frame_rate": self.frame_rate,
            "view": self.view,
            "displays": self.displays,
            "tools": self.tools,
        }
    }
}

fn _strip_slash(s: str) -> str {
    if s.starts_with("/") { return s.slice(1, s.len()) }
    return s
}

fn _snake(name: str) -> str {
    var out = ""
    var gap = false
    for ch in name.lower() {
        if ch >= "a" and ch <= "z" or ch >= "0" and ch <= "9" {
            if gap and out.len() > 0 { out += "_" }
            out += ch
            gap = false
        } else {
            gap = true
        }
    }
    return out
}

#: Parse `.jaiviz.yaml` text.
pub fn parse_jaiviz(text: str) -> VizConfig {
    let data = safe_load(text) ?? {}
    let cfg = VizConfig()
    if data.has("fixed_frame") { cfg.fixed_frame = _strip_slash(str(data["fixed_frame"])) }
    if data.has("background") { cfg.background = [int(x) for x in data["background"]] }
    if data.has("frame_rate") { cfg.frame_rate = int(data["frame_rate"]) }
    if data.has("view") {
        for (k, v) in data["view"].items() { cfg.view[k] = v }
    }
    if data.has("tools") {
        for (k, v) in data["tools"].items() { cfg.tools[k] = str(v) }
    }
    for d in data.get("displays", []) {
        var entry: dict[str, any] = {}
        for (k, v) in d.items() { entry[k] = v }
        if not entry.has("kind") { throw ValueError(f"display without a kind: {d}") }
        cfg.displays.push(entry)
    }
    return cfg
}

let _RVIZ_KINDS: dict[str, str] = {"Wrench": "WrenchStamped"}

let _RVIZ_KEYS: dict[str, str] = {
    "plane_cell_count": "cell_count",
    "size_pixels": "point_size",
    "interactive_markers_namespace": "topic_ns",
    "buffer_length": "buffer",
    "update_topic": "topic_ns",
}

fn _value(v: any) -> any {
    if v is dict and v.has("Value") { return v["Value"] }
    return v
}

fn _merge_topic(props: dict[str, any], v: any) -> void {
    if v is dict {
        if v.has("Value") { props["topic"] = str(v["Value"]) }
        if v.has("Depth") { props["depth"] = int(v["Depth"]) }
        if v.has("Reliability Policy") {
            props["reliability"] = if str(v["Reliability Policy"]).lower().starts_with("best") {
                "best_effort"
            } else {
                "reliable"
            }
        }
        if v.has("Durability Policy") {
            props["durability"] = if str(v["Durability Policy"]).lower().starts_with("transient") {
                "transient_local"
            } else {
                "volatile"
            }
        }
    } else {
        props["topic"] = str(v)
    }
}

fn _rviz_display(raw: dict[str, any], cfg: VizConfig, out: list[dict[str, any]]) -> void {
    let cls = str(raw.get("Class", ""))
    let short = if cls.contains("/") { cls.slice(cls.rfind("/") + 1, cls.len()) } else { cls }
    if short == "Group" {
        for d in raw.get("Displays", []) { _rviz_display(d, cfg, out) }
        return
    }
    let kind = _RVIZ_KINDS.get(short, short)
    if not KINDS.contains(kind) {
        cfg.skipped.push(f"{raw.get("Name", short)} ({cls})")
        return
    }
    let defaults = make_display(kind, kind).props
    var props: dict[str, any] = {}
    for (k, v) in raw.items() {
        if k == "Class" or k == "Name" or k == "Enabled" or k == "Value" { continue }
        if k == "Topic" {
            _merge_topic(props, v)
            continue
        }
        if k == "Description Topic" {
            _merge_topic(props, v)
            if props.has("topic") {
                props["description_topic"] = props["topic"]
                props.remove("topic")
            }
            continue
        }
        if k == "Unreliable" {
            props["reliability"] = if bool(v) { "best_effort" } else { "reliable" }
            continue
        }
        if k == "Offset" and v is dict {
            props["offset"] = [
                float(v.get("X", 0.0)),
                float(v.get("Y", 0.0)),
                float(v.get("Z", 0.0)),
            ]
            continue
        }
        if k == "Autocompute Value Bounds" and v is dict {
            props["autocompute_value_bounds"] = bool(v.get("Value", true))
            if v.has("Min Value") { props["min_value"] = float(v["Min Value"]) }
            if v.has("Max Value") { props["max_value"] = float(v["Max Value"]) }
            continue
        }
        let key0 = _snake(k)
        let key = _RVIZ_KEYS.get(key0, key0)
        if not defaults.has(key) { continue }
        var val = _value(v)
        if key == "topic_ns" and str(val).ends_with("/update") {
            val = str(val).slice(0, str(val).len() - 7)
        }
        if key == "reference_frame" and str(val) == "<Fixed Frame>" { val = "" }
        let old = defaults[key]
        if old is float and (val is int or val is float) { val = float(val) }
        if old is int and val is float { val = int(val) }
        if key == "color_transformer" and str(val).len() == 0 { continue }
        props[key] = val
    }
    out.push(
        {
            "kind": kind,
            "name": str(raw.get("Name", kind)),
            "enabled": bool(raw.get("Enabled", true)),
            "props": props,
        }
    )
}

#: Parse an RViz2 `.rviz` file's text: displays RViz and jaiviz both know are mapped, the rest are
#: listed in `skipped`.
pub fn parse_rviz(text: str) -> VizConfig {
    let data = safe_load(text) ?? {}
    let cfg = VizConfig()
    let vm = data.get("Visualization Manager", {})
    let g = vm.get("Global Options", {})
    if g.has("Fixed Frame") { cfg.fixed_frame = _strip_slash(str(g["Fixed Frame"])) }
    if g.has("Background Color") {
        var rgb: list[int] = []
        for p in str(g["Background Color"]).split(";") { rgb.push(int(p.strip())) }
        cfg.background = rgb
    }
    if g.has("Frame Rate") { cfg.frame_rate = int(g["Frame Rate"]) }
    var displays: list[dict[str, any]] = []
    for d in vm.get("Displays", []) { _rviz_display(d, cfg, displays) }
    cfg.displays = displays
    for t in vm.get("Tools", []) {
        let cls = str(t.get("Class", ""))
        let topic = t.get("Topic")
        if topic is null { continue }
        let value = str(_value(topic))
        if cls.ends_with("SetInitialPose") { cfg.tools["2D Pose Estimate"] = value }
        if cls.ends_with("SetGoal") { cfg.tools["2D Goal Pose"] = value }
        if cls.ends_with("PublishPoint") { cfg.tools["Publish Point"] = value }
    }
    let cur = vm.get("Views", {}).get("Current", {})
    if cur.len() > 0 {
        let cls = str(cur.get("Class", ""))
        let kind = if cls.ends_with("TopDownOrtho") { "TopDownOrtho" } else { "Orbit" }
        var view: dict[str, any] = {"kind": kind}
        if cur.has("Distance") { view["distance"] = float(cur["Distance"]) }
        if cur.has("Yaw") { view["yaw"] = float(cur["Yaw"]) }
        if cur.has("Pitch") { view["pitch"] = float(cur["Pitch"]) }
        if cur.has("Scale") { view["scale"] = float(cur["Scale"]) }
        if cur.has("Angle") { view["angle"] = float(cur["Angle"]) }
        let fp = cur.get("Focal Point")
        if fp is not null {
            view["focal"] = [
                float(fp.get("X", 0.0)),
                float(fp.get("Y", 0.0)),
                float(fp.get("Z", 0.0)),
            ]
        } elif cur.has("X") {
            view["focal"] = [float(cur["X"]), float(cur.get("Y", 0.0)), 0.0]
        }
        if kind == "TopDownOrtho" and cur.has("Scale") {
            view["scale"] = 1.0 / float(cur["Scale"]) * 1000.0
        }
        cfg.view = view
    }
    return cfg
}

#: Load a config file: `.rviz` through `parse_rviz`, anything else as `.jaiviz.yaml`.
pub fn load_config(path: str) -> VizConfig {
    let text = read_file(path)
    if path.ends_with(".rviz") { return parse_rviz(text) }
    return parse_jaiviz(text)
}

#: Write `cfg` as `.jaiviz.yaml`.
pub fn save_config(cfg: VizConfig, path: str) -> void {
    write_file(path, safe_dump(cfg.to_data(), sort_keys: false))
}
