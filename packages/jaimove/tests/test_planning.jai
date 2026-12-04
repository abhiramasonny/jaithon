#: Planners on the MoveIt benchmark scenes (the Panda arm from "ready" to goals MoveIt also planned): every
#: returned path is checked densely for collisions, RRTConnect solves what MoveIt's RRTConnect solved, and PRM*,
#: CHOMP and STOMP return valid paths.
from std.io import Path, read_file
from std.json import parse
from jaimove import PlanningScene, RobotState, panda_model
from jaimove.planning import GroupSpace, RRTConnect, PRMstar, PathSimplifier, interpolate_path
from jaimove.optimize import CHOMP, STOMP
from jairos.msg.moveit_msgs import CollisionObject
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from std.test import assert_eq, assert_true

fn _bench() -> dict[str, any] {
    let here = Path(__prim__.function_source(_bench)[0]).parent()
    return parse(read_file(here.join("golden", "moveit_bench.json").to_str()))
}

fn _floats(v: list[any]) -> list[float] { return v.map(|x| float(x)) }

#: A scene holding the benchmark objects of `name`.
fn bench_scene(b: dict[str, any], name: str) -> PlanningScene {
    let scene = PlanningScene(panda_model())
    for o in b["scenes"][name]["objects"] {
        let c = CollisionObject()
        c.id = o["id"]
        c.header.frame_id = "panda_link0"
        c.pose = Pose(orientation: Quaternion(w: 1.0))
        let xyz = _floats(o["xyz"])
        c.primitives = [SolidPrimitive(type_: int(o["type"]), dimensions: _floats(o["dimensions"]))]
        c.primitive_poses = [
            Pose(
                position: Point(x: xyz[0], y: xyz[1], z: xyz[2]),
                orientation: Quaternion(w: 1.0)
            ),
        ]
        scene.apply_collision_object(c)
    }
    return scene
}

fn _dense_valid(space: GroupSpace, path: list[list[float]]) -> bool {
    for i in 1..path.len() {
        if not space.motion_valid(path[i - 1], path[i]) { return false }
    }
    return space.valid(path[0])
}

fn test_rrtconnect_solves_the_table_scene() -> void {
    let b = _bench()
    let scene = bench_scene(b, "table")
    let arm = scene.model.group("panda_arm")
    let space = GroupSpace(scene, arm)
    let ready = _floats(b["ready"])
    let simplifier = PathSimplifier(space)
    var solved = 0
    let goals: list[any] = b["scenes"]["table"]["goals"]
    for (i, g) in goals.enumerate() {
        let goal = _floats(g)
        let res = RRTConnect(space, seed: i + 1).solve(ready, goal, 5.0)
        if res.path == null { continue }
        solved += 1
        let raw = res.path ?? []
        let short = simplifier.simplify(raw, 1.0)
        assert_true(_dense_valid(space, short), f"goal {i}: simplified path collides")
        assert_true(space.path_length(short) <= space.path_length(raw) + 1e-9)
        let dense = interpolate_path(space, short)
        assert_eq(dense[0], ready)
        assert_eq(dense[dense.len() - 1], goal)
    }
    assert_eq(solved, goals.len())
}

fn test_prmstar_finds_a_valid_path() -> void {
    let b = _bench()
    let scene = bench_scene(b, "shelf")
    let space = GroupSpace(scene, scene.model.group("panda_arm"))
    let goal = _floats(b["scenes"]["shelf"]["goals"][0])
    let res = PRMstar(space, seed: 3).solve(_floats(b["ready"]), goal, 1.0)
    assert_true(res.path != null)
    assert_true(_dense_valid(space, res.path ?? []))
}

fn test_chomp_and_stomp_find_valid_paths_on_the_shelf() -> void {
    let b = _bench()
    let scene = bench_scene(b, "shelf")
    let space = GroupSpace(scene, scene.model.group("panda_arm"))
    let ready = _floats(b["ready"])
    let goal = _floats(b["scenes"]["shelf"]["goals"][1])
    let c = CHOMP(space).solve(ready, goal, 10.0)
    assert_true(c.path != null)
    assert_true(_dense_valid(space, c.path ?? []))
    let s = STOMP(space, seed: 2).solve(ready, goal, 10.0)
    assert_true(s.path != null)
    assert_true(_dense_valid(space, s.path ?? []))
}
