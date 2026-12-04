#: Compiled code over objects (`tier_objects/`) prints what the interpreter prints, inlined and
#: with direct calls; checks that fail rerun the call interpreted.
from std.test import assert_eq
from std.os import run, exe_path

let _MAIN = "tests/stdlib/tier_objects/main.jai"

fn _run(setting: str) -> tuple[str, str] {
    let r = run(["env", setting, exe_path(), "run", _MAIN])
    assert_eq(r.exit_code, 0, r.stderr)
    let lines = r.stdout.rstrip().split("\n")
    return ("\n".join(lines[:lines.len() - 1]), lines[lines.len() - 1])
}

fn test_compiled_objects_match_the_interpreter() -> void {
    let (want, none) = _run("JAITHON_TIER=0")
    assert_eq(none, "0 0")
    for setting in ["JAITHON_TIER=1", "JAITHON_TIER_INLINE=0"] {
        let (got, stats) = _run(setting)
        assert_eq(got, want, setting)
        let parts = stats.split(" ")
        assert_eq(int(parts[0]) > 10, true, f"{setting}: {stats}")
    }
}
