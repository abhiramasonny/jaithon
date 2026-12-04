#: move_group end to end over jaiROS, as a separate process: the Panda on mock hardware with the controller
#: manager in its own isolate, a table added through the scene interface, joint and pose goals planned and
#: executed through MoveGroup, and a Cartesian path planned through the service and run through ExecuteTrajectory.
import std.os as os
from std.io import Path
from jairos.testing import claim_test_domain
from std.test import assert_eq, assert_true

let DOMAIN: int = claim_test_domain()

fn _example() -> str {
    let here = Path(__prim__.function_source(_example)[0]).parent().parent()
    return here.join("examples", "move_group_panda", "move_group_panda.jai").to_str()
}

fn test_move_group_panda_runs_every_step() -> void {
    var e = os.environ()
    e["ROS_DOMAIN_ID"] = str(DOMAIN)
    e["ROS_LOG_DIR"] = f"{os.temp_dir()}/jaimove_move_group_{os.pid()}"
    let r = os.run([os.exe_path(), "run", _example()], environment: e)
    let out = r.stdout + r.stderr
    assert_eq(r.exit_code, 0, out)
    for step in ["table", "joint goal", "pose goal", "cartesian plan", "cartesian execute"] {
        assert_true(out.contains(f"[panda_client]: {step}: ok"), f"{step} did not succeed:\n{out}")
    }
}
