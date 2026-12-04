#: Replays a tape written by `harness/failsafe/fsref` (PX4's failsafe state machine) through `jaipx4.failsafe`
#: and lists every step whose action, returned mode, nav_state, takeover, defer state or events differ.
from std.io import read_lines
from .failsafe import Failsafe, FailsafeFlags, FailsafeState

fn _params(words: list[str], start: int) -> dict[str, float] {
    var p: dict[str, float] = {}
    for i in start..words.len() {
        let kv = words[i].split("=")
        p[kv[0]] = float(kv[1])
    }
    return p
}

fn _bit(v: bool) -> str { return if v { "1" } else { "0" } }

#: Counts of the replay: steps compared, defer calls compared and the mismatching lines with what Jaithon got.
pub class TapeResult {
    pub var steps: int = 0
    pub var defers: int = 0
    pub var events: int = 0
    pub var mismatches: list[str]
    pub var actions: list[int]

    pub fn init(self) {
        self.mismatches = []
        self.actions = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
}

pub fn replay_tape(path: str) -> TapeResult {
    let lines = read_lines(path)
    let res = TapeResult()
    var fs = Failsafe()
    var flags = FailsafeFlags()
    var vehicle_type = 1
    var last_mode = 0
    var i = 0
    while i < lines.len() {
        let line = lines[i]
        i += 1
        if line == "" or line.starts_with("#") { continue }
        let w = line.split(" ")
        let tag = w[0]
        if tag == "S" {
            vehicle_type = int(w[1])
            fs = Failsafe(_params(w, 2))
            flags = FailsafeFlags(vehicle_type)
            last_mode = 0
        } elif tag == "Q" {
            fs.set_params(_params(w, 1))
        } elif tag == "M" {
            var m: list[int] = []
            for k in 1..16 { m.push(int(w[k], 16)) }
            flags.set_masks(m)
        } elif tag == "D" {
            let ok = fs.defer_failsafes(w[1] == "1", int(w[2]))
            res.defers += 1
            if w.len() > 3 and _bit(ok) != w[3] { res.mismatches.push(f"{line} -> {_bit(ok)}") }
        } elif tag == "U" {
            let bits = int(w[2])
            let state = FailsafeState(bits & 1 != 0, if w[3] == "=" {
                last_mode
            } else {
                int(w[3])
            }, vehicle_type)
            state.vtol_in_transition_mode = bits & 2 != 0
            state.mission_finished = bits & 4 != 0
            state.fw_mission_takeoff = bits & 8 != 0
            flags.set_bool_bits(int(w[4], 16))
            flags.battery_warning = int(w[5])
            let ret = fs.update_intention(int(w[1]), state, w[6] == "1", w[7] == "1", flags)
            last_mode = ret
            res.steps += 1
            res.actions[fs.selected_action()] += 1
            let got = f"{fs.selected_action()} {ret} {fs.nav_state()} {_bit(fs.user_takeover_active())} {_bit(fs.failsafe_deferred())} {_bit(fs.get_defer_failsafes())}"
            var want_events: list[str] = []
            while i < lines.len() and lines[i].starts_with("E ") {
                want_events.push(lines[i][2:])
                i += 1
            }
            res.events += want_events.len()
            if w.len() > 8 {
                let want = " ".join(w[8:])
                let got_events = fs.events()
                var same = want == got and want_events.len() == got_events.len()
                if same {
                    for k in 0..want_events.len() {
                        if want_events[k] != got_events[k] { same = false }
                    }
                }
                if not same { res.mismatches.push(f"{line} | got {got} {got_events}") }
            }
        }
    }
    return res
}
