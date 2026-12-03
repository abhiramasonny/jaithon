#: Compiled calls across modules (`tier_xmod/`): the compiled program prints what the interpreter
#: prints, inlined and with direct calls, and the call into a module without tier marks is refused.
from std.test import assert_eq
from std.os import run, exe_path

let _MAIN = "tests/stdlib/tier_xmod/main.jai"

let _WANT = "23.5\n584.2035567001494\n0.5866569876670837\nnan\n0.0\n-inf\n3.0\n"
let _COMPILED_CALLS = "6\n"

fn _run(setting: str) -> str {
    let r = run(["env", setting, exe_path(), "run", _MAIN])
    assert_eq(r.exit_code, 0, r.stderr)
    return r.stdout
}

fn test_compiled_cross_module_calls_match_the_interpreter() -> void {
    assert_eq(_run("JAITHON_TIER=0"), _WANT + "0\n")
    assert_eq(_run("JAITHON_TIER=1"), _WANT + _COMPILED_CALLS)
    assert_eq(_run("JAITHON_TIER_INLINE=0"), _WANT + _COMPILED_CALLS)
}
