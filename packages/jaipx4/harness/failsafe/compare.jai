#: Replays fsref tapes through jaipx4.failsafe: `./jaithon run packages/jaipx4/harness/failsafe/compare.jai <tape>...`
from std.os import argv
from jaipx4.failsafe import action_str
from jaipx4.failsafe_equiv import replay_tape

fn main() -> int {
    var bad = 0
    for path in argv() {
        if path.ends_with(".jai") { continue }
        let r = replay_tape(path)
        print(
            f"{path}: {r.steps} steps, {r.defers} defer calls, {r.events} events, {r.mismatches.len()} mismatches"
        )
        var hist = ""
        for a in 0..11 { hist = f"{hist} {action_str(a)}={r.actions[a]}" }
        print(f"  actions:{hist}")
        var shown = 0
        for m in r.mismatches {
            if shown < 10 { print(f"  {m}") }
            shown += 1
        }
        bad += r.mismatches.len()
    }
    return if bad > 0 { 1 } else { 0 }
}
