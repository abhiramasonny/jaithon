#: The panels drawn over the 3D view: a tool bar with the fixed frame selector, the Displays panel
#: (add, remove, toggle, select, edit properties, status per display), the Selection panel and the
#: Time panel. Each is cached as an image and redrawn only when its text changes.
from std.gui.canvas import Canvas
from std.gui.image import Image
from std.gui.input import Key
from std.render import Frame
from jaiviz.display import ERROR, OK, WARN
from jaiviz.overlay import blit
from jaiviz.registry import KINDS

const _S: int = 2
const _ROW: int = 22
const _BAR: int = 28
const _PANEL_W: int = 360
const _CHAR: int = 12

fn _clip(text: str, chars: int) -> str {
    if text.len() <= chars { return text }
    return text.slice(0, max(chars - 1, 0)) + "~"
}

fn _level_color(level: int) -> int {
    if level == ERROR { return 0xFFE04040 }
    if level == WARN { return 0xFFE0C040 }
    return 0xFF50C050
}

fn _format(v: any) -> str {
    if v is float { return f"{v:.4g}" }
    if v is list {
        var parts: list[str] = []
        for x in v { parts.push(_format(x)) }
        return ", ".join(parts)
    }
    return str(v)
}

#: Parse the text typed for a property whose current value is `old`.
pub fn parse_value(text: str, old: any) -> any {
    let t = text.strip()
    if old is bool { return t.lower() == "true" or t == "1" or t.lower() == "on" }
    if old is int { return int(float(t)) }
    if old is float { return float(t) }
    if old is list {
        var out: list[any] = []
        for p in t.replace(";", ",").split(",") {
            let s = p.strip()
            if s.len() == 0 { continue }
            if s.contains(".") or s.contains("e") { out.push(float(s)) } else { out.push(int(s)) }
        }
        return out
    }
    return t
}

class _Hit {
    pub let x: int
    pub let y: int
    pub let w: int
    pub let h: int
    pub let action: str

    pub fn init(self, x: int, y: int, w: int, h: int, action: str) {
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.action = action
    }
}

class _Layer {
    pub var image: Image?
    pub var sig: str
    pub var x: int
    pub var y: int

    pub fn init(self) {
        self.image = null
        self.sig = ""
        self.x = 0
        self.y = 0
    }
}

#: The panel state: which display is selected, the add menu, the property being edited.
pub class Panels {
    pub var selected: int
    pub var menu: bool
    pub var editing: str
    pub var buffer: str
    pub var scroll: int
    var _hits: list[_Hit]
    var _bar: _Layer
    var _left: _Layer
    var _sel: _Layer
    var _time: _Layer
    var _captured: bool
    var _frames: list[str]

    #: Fresh panels.
    pub fn init(self) {
        self.selected = -1
        self.menu = false
        self.editing = ""
        self.buffer = ""
        self.scroll = 0
        self._hits = []
        self._bar = _Layer()
        self._left = _Layer()
        self._sel = _Layer()
        self._time = _Layer()
        self._captured = false
        self._frames = []
    }

    fn _layer(self, layer: _Layer, sig: str, w: int, h: int, draw: fn(Canvas) -> void) -> Image {
        let img = layer.image
        if img is not null and layer.sig == sig and img.width() == w and img.height() == h {
            return img
        }
        let fresh = Image(w, h, 0x00000000)
        draw(Canvas(fresh))
        layer.image = fresh
        layer.sig = sig
        return fresh
    }

    #: Draw every panel onto the frame.
    pub fn draw(self, app: any, f: Frame) -> void {
        self._hits = []
        self._draw_bar(app, f)
        self._draw_left(app, f)
        self._draw_selection(app, f)
        self._draw_time(app, f)
    }

    fn _draw_bar(self, app: any, f: Frame) -> void {
        var x = 6
        var items: list[list[any]] = []
        for (i, t) in app.tools.tools.enumerate() {
            let w = t.name.len() * _CHAR + 12
            items.push([x, w, t.name, i == app.tools.active])
            self._hits.push(_Hit(x, 2, w, _BAR - 4, f"tool:{t.name}"))
            x += w + 4
        }
        let ff = f"Fixed Frame: {app.ctx.fixed_frame}"
        let fx = x + 16
        let fw = ff.len() * _CHAR + 12
        self._hits.push(_Hit(fx, 2, fw, _BAR - 4, "frame:next"))
        let sig = f"{[i[2] + str(i[3]) for i in items]}{ff}{app.width}"
        let img = self._layer(
            self._bar,
            sig,
            app.width,
            _BAR,
            |c| _paint_bar(c, items, ff, fx, fw, app.width)
        )
        blit(f, img, 0, 0)
    }

    fn _draw_left(self, app: any, f: Frame) -> void {
        let h = app.height - 2 * _BAR
        var rows: list[list[any]] = []
        var y = 30
        for (i, d) in app.displays.enumerate() {
            rows.push(["display", y, d.name, d.kind, d.enabled, d.level(), i == self.selected])
            self._hits.push(_Hit(8, _BAR + y, 18, _ROW, f"toggle:{i}"))
            self._hits.push(_Hit(30, _BAR + y, _PANEL_W - 36, _ROW, f"select:{i}"))
            y += _ROW
        }
        y += 6
        rows.push(["buttons", y])
        self._hits.push(_Hit(8, _BAR + y, 80, _ROW, "add"))
        self._hits.push(_Hit(96, _BAR + y, 100, _ROW, "remove"))
        y += _ROW + 8
        if self.menu {
            for k in KINDS {
                rows.push(["kind", y, k])
                self._hits.push(_Hit(16, _BAR + y, _PANEL_W - 32, _ROW - 2, f"addkind:{k}"))
                y += _ROW - 2
            }
        } elif self.selected >= 0 and self.selected < app.displays.len() {
            let d = app.displays[self.selected]
            rows.push(["title", y, f"{d.name} ({d.kind})"])
            y += _ROW
            for key in sorted(d.props.keys()) {
                let value = if self.editing == key {
                    self.buffer + "_"
                } else {
                    _format(d.props[key])
                }
                rows.push(["prop", y, key, value, self.editing == key])
                self._hits.push(_Hit(8, _BAR + y, _PANEL_W - 16, _ROW, f"prop:{key}"))
                y += _ROW
            }
            y += 6
            for line in d.status_lines() {
                rows.push(["status", y, line])
                y += _ROW
            }
        }
        let sig = f"{rows}{h}"
        let img = self._layer(self._left, sig, _PANEL_W, h, |c| _paint_left(c, rows, h))
        blit(f, img, 0, _BAR)
    }

    fn _draw_selection(self, app: any, f: Frame) -> void {
        let s = app.selection
        if s is null { return }
        var lines: list[str] = [f"{s.display}: {s.name}"]
        for k in sorted(s.props.keys()) { lines.push(f"{k}: {s.props[k]}") }
        let h = (lines.len() + 1) * _ROW + 8
        let img = self._layer(
            self._sel,
            f"{lines}",
            _PANEL_W,
            h,
            |c| _paint_lines(c, "Selection", lines, h)
        )
        blit(f, img, app.width - _PANEL_W, _BAR)
    }

    fn _draw_time(self, app: any, f: Frame) -> void {
        let ros = app.ctx.now_ns / 1e9
        let ros_el = (app.ctx.now_ns - app.ros_start_ns) / 1e9
        let wall_el = (app.wall_now_ns() - app.wall_start_ns) / 1e9
        let text = f"ROS Time: {ros:.2f}   ROS Elapsed: {ros_el:.2f}   Wall Elapsed: {wall_el:.1f}   {app.fps():.0f} fps   gpu {app.stats.gpu_ms:.2f} ms"
        let rx = app.width - 90
        self._hits.push(_Hit(rx, app.height - _BAR + 2, 80, _BAR - 4, "reset"))
        let img = self._layer(
            self._time,
            f"{text}{app.width}",
            app.width,
            _BAR,
            |c| _paint_time(c, text, rx, app.width)
        )
        blit(f, img, 0, app.height - _BAR)
    }

    #: Handle a mouse event; true when it landed on a panel.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if kind != "down" {
            let was = self._captured
            if kind == "up" { self._captured = false }
            return was
        }
        for h in self._hits {
            if x >= h.x and x < h.x + h.w and y >= h.y and y < h.y + h.h {
                self._captured = true
                self.act(app, h.action)
                return true
            }
        }
        let inside_left = x < _PANEL_W and y >= _BAR and y < app.height - _BAR
        let on_bars = y < _BAR or y >= app.height - _BAR
        if inside_left or on_bars {
            self._captured = true
            return true
        }
        return false
    }

    #: Scroll; panels do not scroll yet, so the view zooms.
    pub fn wheel(self, app: any, dy: float) -> bool { return false }

    #: Run a panel action ("tool:Select", "toggle:0", "select:1", "add", "addkind:Grid", "remove",
    #: "prop:color", "frame:next", "reset").
    pub fn act(self, app: any, action: str) -> void {
        let colon = action.find(":")
        let verb = if colon >= 0 { action.slice(0, colon) } else { action }
        let arg = if colon >= 0 { action.slice(colon + 1, action.len()) } else { "" }
        self.editing = ""
        if verb == "tool" {
            app.tools.select(app, arg)
        } elif verb == "toggle" {
            let d = app.displays[int(arg)]
            d.set_enabled(not d.enabled)
        } elif verb == "select" {
            self.selected = int(arg)
            self.menu = false
        } elif verb == "add" {
            self.menu = not self.menu
        } elif verb == "addkind" {
            app.add_display(arg)
            self.selected = app.displays.len() - 1
            self.menu = false
        } elif verb == "remove" {
            if self.selected >= 0 and self.selected < app.displays.len() {
                app.remove_display(app.displays[self.selected].name)
                self.selected = min(self.selected, app.displays.len() - 1)
            }
        } elif verb == "prop" {
            let d = app.displays[self.selected]
            self.editing = arg
            self.buffer = _format(d.props[arg])
        } elif verb == "frame" {
            let names = sorted(app.ctx.tf.frame_names())
            if names.len() > 0 {
                let at = names.index(app.ctx.fixed_frame)
                app.set_fixed_frame(names[(at + 1) % names.len()])
            }
        } elif verb == "reset" {
            app.reset()
        }
    }

    #: Typed text goes into the property being edited.
    pub fn text(self, app: any, text: str) -> void {
        if self.editing.len() > 0 { self.buffer += text }
    }

    #: Editing keys; true when the panels used the key.
    pub fn key(self, app: any, k: Key?) -> bool {
        if self.editing.len() == 0 {
            return false
        }
        if k == Key.Return or k == Key.KeypadEnter {
            let d = app.displays[self.selected]
            let key = self.editing
            self.editing = ""
            try {
                d.set_prop(key, parse_value(self.buffer, d.props[key]))
            } catch e: ValueError {
                d.set_status("Property", ERROR, f"bad value for {key}: {self.buffer}")
            }
        } elif k == Key.Escape {
            self.editing = ""
        } elif k == Key.Backspace {
            if self.buffer.len() > 0 { self.buffer = self.buffer.slice(0, self.buffer.len() - 1) }
        }
        return true
    }
}

fn _paint_bar(c: Canvas, items: list[list[any]], ff: str, fx: int, fw: int, width: int) -> void {
    c.fill_rect(0, 0, width, _BAR, 0xE0202224)
    for it in items {
        let face = if it[3] { 0xFF3A6EA5 } else { 0xFF3A3C40 }
        c.fill_rect(it[0], 3, it[1], _BAR - 6, face)
        c.text(it[0] + 6, 7, it[2], 0xFFF0F0F0, _S)
    }
    c.fill_rect(fx, 3, fw, _BAR - 6, 0xFF2E4A2E)
    c.text(fx + 6, 7, ff, 0xFFF0F0F0, _S)
}

fn _paint_left(c: Canvas, rows: list[list[any]], h: int) -> void {
    c.fill_rect(0, 0, _PANEL_W, h, 0xD0202224)
    c.text(8, 8, "Displays", 0xFFB0B0B0, _S)
    let chars = (_PANEL_W - 60) // _CHAR
    for r in rows {
        let kind = r[0]
        let y = r[1]
        if kind == "display" {
            if r[6] { c.fill_rect(2, y, _PANEL_W - 4, _ROW, 0xFF34507A) }
            c.rect(8, y + 3, 16, 16, 0xFFB0B0B0)
            if r[4] { c.fill_rect(11, y + 6, 10, 10, 0xFF60B0FF) }
            c.fill_circle(36, y + 11, 5, _level_color(r[5]))
            c.text(48, y + 4, _clip(f"{r[2]} [{r[3]}]", chars), if r[4] {
                0xFFF0F0F0
            } else {
                0xFF909090
            }, _S)
        } elif kind == "buttons" {
            c.fill_rect(8, y, 80, _ROW, 0xFF3A3C40)
            c.text(20, y + 4, "Add", 0xFFF0F0F0, _S)
            c.fill_rect(96, y, 100, _ROW, 0xFF3A3C40)
            c.text(106, y + 4, "Remove", 0xFFF0F0F0, _S)
        } elif kind == "kind" {
            c.fill_rect(16, y, _PANEL_W - 32, _ROW - 2, 0xFF2C3E50)
            c.text(24, y + 3, r[2], 0xFFF0F0F0, _S)
        } elif kind == "title" {
            c.text(8, y + 4, _clip(r[2], chars + 4), 0xFFB0D0FF, _S)
        } elif kind == "prop" {
            if r[4] { c.fill_rect(4, y, _PANEL_W - 8, _ROW, 0xFF404858) }
            c.text(12, y + 4, _clip(f"{r[2]}: {r[3]}", chars + 3), 0xFFE0E0E0, _S)
        } elif kind == "status" {
            let line: str = r[2]
            let color = if line.starts_with("Error") {
                0xFFFF7070
            } elif line.starts_with("Warn") {
                0xFFFFD060
            } else {
                0xFF90D090
            }
            c.text(12, y + 4, _clip(line, chars + 3), color, _S)
        }
    }
}

fn _paint_lines(c: Canvas, title: str, lines: list[str], h: int) -> void {
    c.fill_rect(0, 0, _PANEL_W, h, 0xD0202224)
    c.text(8, 8, title, 0xFFB0B0B0, _S)
    var y = 8 + _ROW
    for line in lines {
        c.text(8, y, _clip(line, (_PANEL_W - 16) // _CHAR), 0xFFF0F0F0, _S)
        y += _ROW
    }
}

fn _paint_time(c: Canvas, text: str, rx: int, width: int) -> void {
    c.fill_rect(0, 0, width, _BAR, 0xE0202224)
    c.text(8, 7, text, 0xFFE0E0E0, _S)
    c.fill_rect(rx, 3, 80, _BAR - 6, 0xFF3A3C40)
    c.text(rx + 10, 7, "Reset", 0xFFF0F0F0, _S)
}
