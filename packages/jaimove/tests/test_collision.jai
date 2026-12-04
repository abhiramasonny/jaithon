#: Collision checking against MoveIt 2 (FCL) on the Panda, all 600 golden states exact: self collision with the SRDF ACM at random
#: states, and the arm against boxes, a sphere and a cylinder, plus GJK on primitives by hand.
from std.io import Path, read_file
from std.json import parse
from std.time import monotonic_ns
from jaimove import RobotState, panda_model
from jaimove.collision import CollisionEnv, AllowedCollisionMatrix, Body, Shape, shape_from_primitive
from jaimove.collision.kernels import SPHERE, BOX, CYLINDER, CAPSULE, MESH, gjk_distance
from std.test import assert_eq, assert_true, assert_near

fn _golden() -> dict[str, any] {
    let here = Path(__prim__.function_source(_golden)[0]).parent()
    return parse(read_file(here.join("golden", "moveit_core.json").to_str()))
}

fn _pose(x: float, y: float, z: float) -> list[float] {
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z]
}

fn test_gjk_distances_by_hand() -> void {
    var s: list[float] = [0.0] * 160
    var w: list[float] = [0.0] * 6
    assert_near(
        gjk_distance(
            SPHERE,
            [0.5],
            0,
            _pose(0.0, 0.0, 0.0),
            0,
            SPHERE,
            [0.25],
            0,
            _pose(2.0, 0.0, 0.0),
            0,
            s,
            w
        ),
        1.25,
        1e-9
    )
    assert_near(
        gjk_distance(
            BOX,
            [0.5, 0.5, 0.5],
            0,
            _pose(0.0, 0.0, 0.0),
            0,
            BOX,
            [0.5, 0.5, 0.5],
            0,
            _pose(1.5, 1.5, 0.0),
            0,
            s,
            w
        ),
        0.5 * 2.0 ** 0.5,
        1e-9
    )
    assert_true(
        gjk_distance(BOX, [0.5, 0.5, 0.5], 0, _pose(0.0, 0.0, 0.0), 0, CYLINDER, [0.3, 0.5], 0, _pose(0.7, 0.0, 0.0), 0, s, w) <
            0.0
    )
    assert_near(
        gjk_distance(
            CAPSULE,
            [0.1, 0.5],
            0,
            _pose(0.0, 0.0, 0.0),
            0,
            SPHERE,
            [0.1],
            0,
            _pose(0.0, 0.0, 1.0),
            0,
            s,
            w
        ),
        0.3,
        1e-9
    )
}

fn _check_states(env: CollisionEnv, key: str) -> (int, int, float) {
    let model = env.model
    let arm = model.group("panda_arm")
    let acm = AllowedCollisionMatrix.from_model(model)
    let state = RobotState(model)
    var agree = 0
    var total = 0
    let t0 = monotonic_ns()
    for sample in _golden()[key] {
        state.set_group_positions(arm, sample["q"].map(|v| float(v)))
        state.set_variable("panda_finger_joint1", float(sample["finger"]))
        let got = env.check(state, acm).collision
        if got == (sample["colliding"] == true) { agree += 1 }
        total += 1
    }
    return (agree, total, float(monotonic_ns() - t0) / 1e6 / float(total))
}

fn test_self_collision_matches_moveit() -> void {
    let env = CollisionEnv(panda_model())
    let (agree, total, ms) = _check_states(env, "self_collision")
    assert_true(agree == total, f"{agree}/{total} agree with MoveIt, {ms:.3f} ms per check")
}

fn test_world_collision_matches_moveit() -> void {
    let env = CollisionEnv(panda_model())
    for o in _golden()["world_objects"] {
        let b = Body(o["id"])
        let xyz: list[any] = o["xyz"]
        b.add(
            shape_from_primitive(int(o["type"]), o["dimensions"].map(|v| float(v))) ?? (throw ValueError("shape")),
            _pose(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        )
        env.add_world(b)
    }
    let (agree, total, ms) = _check_states(env, "world_collision")
    assert_true(agree == total, f"{agree}/{total} agree with MoveIt, {ms:.3f} ms per check")
}

fn _as_meshes(env: CollisionEnv) -> void {
    for b in env.link_bodies {
        if b == null { continue }
        let body = b
        body.shapes = body.shapes.map(|s| Shape.mesh(s.verts, s.tris, convex_tolerance: -1.0))
        assert_true(body.shapes.all(|s| s.kind == MESH))
    }
}

fn test_mesh_bvh_self_matches_moveit() -> void {
    let env = CollisionEnv(panda_model())
    _as_meshes(env)
    let (agree, total, ms) = _check_states(env, "self_collision")
    assert_true(
        agree == total,
        f"{agree}/{total} agree with MoveIt on triangle meshes, {ms:.3f} ms per check"
    )
}

fn test_mesh_bvh_world_matches_moveit() -> void {
    let env = CollisionEnv(panda_model())
    _as_meshes(env)
    for o in _golden()["world_objects"] {
        let b = Body(o["id"])
        let xyz: list[any] = o["xyz"]
        b.add(
            shape_from_primitive(int(o["type"]), o["dimensions"].map(|v| float(v))) ?? (throw ValueError("shape")),
            _pose(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        )
        env.add_world(b)
    }
    let (agree, total, ms) = _check_states(env, "world_collision")
    assert_true(
        agree == total,
        f"{agree}/{total} agree with MoveIt on triangle meshes, {ms:.3f} ms per check"
    )
}

fn test_open_concave_mesh() -> void {
    let verts = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0]
    let tris = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]
    let bowl = Shape.mesh(verts, tris)
    assert_eq(bowl.kind, MESH)
    let env = CollisionEnv(panda_model())
    let ball = Shape(SPHERE, [0.2])
    assert_true(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, ball, _pose(0.0, 0.0, -0.5), 0, 0.0) >=
            0.0
    )
    assert_true(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, ball, _pose(0.0, 0.0, -0.75), 0, 0.0) <
            0.0
    )
    assert_near(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, ball, _pose(0.0, 0.0, -0.5), 0, 1.0),
        0.5 * 2.0 ** -0.5 - 0.2,
        1e-9
    )
    assert_true(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, bowl, _pose(0.5, 0.0, 0.0), 0, 0.0) < 0.0
    )
    assert_true(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, bowl, _pose(0.0, 0.0, 0.5), 0, 0.0) >= 0.0
    )
    assert_true(
        env.shape_distance(bowl, _pose(0.0, 0.0, 0.0), 0, bowl, _pose(3.0, 0.0, 0.0), 0, 0.0) >= 0.0
    )
}
