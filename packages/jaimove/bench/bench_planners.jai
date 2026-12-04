#: jaimove planners on MoveIt's benchmark scenes and queries (tests/golden/moveit_bench.json), side by side with
#: MoveIt's numbers: success rate, mean planning time and mean joint-space path length per scene and planner.
from std.io import Path, read_file
from std.json import parse
from std.time import monotonic_ns
from jaimove import PlanningScene, RobotState, RobotTrajectory, panda_model
from jaimove.planning import GroupSpace, RRTConnect, PRMstar, PathSimplifier, interpolate_path
from jaimove.optimize import CHOMP, STOMP
from jairos.msg.moveit_msgs import CollisionObject
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion

fn _floats(v: list[any]) -> list[float] { return v.map(|x| float(x)) }

fn _scene(objects: list[any]) -> PlanningScene {
    let scene = PlanningScene(panda_model())
    for o in objects {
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

fn _euclid(traj: RobotTrajectory) -> float { return traj.path_length() }

fn main() -> void {
    let here = Path(__prim__.function_source(main)[0]).parent().parent()
    let b = parse(read_file(here.join("tests", "golden", "moveit_bench.json").to_str()))
    let ready = _floats(b["ready"])
    let runs = int(b["runs"])
    print("scene   planner      moveit ok  time ms  length | jaimove ok  time ms  length")
    for name in ["empty", "table", "shelf"] {
        let sc = b["scenes"][name]
        let scene = _scene(sc["objects"])
        let arm = scene.model.group("panda_arm")
        let space = GroupSpace(scene, arm)
        for (pipeline, planner, budget, short_name) in [
            ("ompl", "RRTConnectkConfigDefault", 5.0, "RRTConnect"),
            ("ompl", "PRMstarkConfigDefault", 1.0, "PRM*"),
            ("chomp", "", 5.0, "CHOMP"),
            ("stomp", "", 5.0, "STOMP"),
        ] {
            var m_ok = 0
            var m_n = 0
            var m_t = 0.0
            var m_l = 0.0
            for r in sc["results"] {
                if r["pipeline"] != pipeline or r["planner"] != planner { continue }
                m_n += 1
                if r["success"] == true {
                    m_ok += 1
                    m_t += float(r["planning_time"])
                    m_l += float(r["path_length"])
                }
            }
            var ok = 0
            var n = 0
            var tt = 0.0
            var ll = 0.0
            let goals: list[any] = sc["goals"]
            for (gi, g) in goals.enumerate() {
                for run in 0..runs {
                    n += 1
                    let goal = _floats(g)
                    let seed = 1000 * gi + run + 1
                    let t0 = monotonic_ns()
                    let res = if short_name == "RRTConnect" {
                        RRTConnect(space, seed: seed).solve(ready, goal, budget)
                    } elif short_name == "PRM*" {
                        PRMstar(space, seed: seed).solve(ready, goal, budget)
                    } elif short_name == "CHOMP" {
                        CHOMP(space).solve(ready, goal, budget)
                    } else {
                        STOMP(space, seed: seed).solve(ready, goal, budget)
                    }
                    if res.path == null { continue }
                    let short = if pipeline == "ompl" {
                        PathSimplifier(space, seed: seed).simplify(res.path ?? [], 1.0)
                    } else {
                        res.path ?? []
                    }
                    let dense = interpolate_path(space, short)
                    let traj = RobotTrajectory(scene.model, arm)
                    for q in dense {
                        let s = RobotState(scene.model)
                        s.set_group_positions(arm, q)
                        traj.add_suffix(s, 0.0)
                    }
                    traj.apply_totg()
                    tt += float(monotonic_ns() - t0) / 1e9
                    ok += 1
                    ll += _euclid(traj)
                }
            }
            print(
                f"{name:<7} {short_name:<12} {m_ok:>3}/{m_n:<3} {1000.0 * m_t / float(max(m_ok, 1)):>8.1f} {m_l / float(max(m_ok, 1)):>7.3f} | {ok:>3}/{n:<3} {1000.0 * tt / float(max(ok, 1)):>8.1f} {ll / float(max(ok, 1)):>7.3f}"
            )
        }
    }
}

main()
