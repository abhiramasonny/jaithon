"""Writes tests/golden/moveit_bench.json: MoveIt 2 (Jazzy) planning benchmarks on the moveit_resources Panda.
Three scenes (empty, a cluttered table, a shelf with a narrow slot), ten collision-free goal queries each from
the "ready" pose, and per planner (OMPL RRTConnect and PRM*, CHOMP, STOMP) success, planning time and joint-space
path length over repeated runs. The same scenes and queries drive jaimove's benchmark.

Run with moveit_py from a pixi workspace that has ros-jazzy-moveit-py and the panda resources:
    pixi run python -I /path/to/make_moveit_bench.py
"""

import json
import math
import os
import pathlib
import random
import sys
import time

from geometry_msgs.msg import Pose
from moveit.core.robot_state import RobotState
from moveit.planning import PlanRequestParameters
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from moveit_setup import moveit_py  # noqa: E402

GROUP = "panda_arm"
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
RUNS = 3
PLANNERS = [
    ("ompl", "RRTConnectkConfigDefault", 5.0),
    ("ompl", "PRMstarkConfigDefault", 1.0),
    ("chomp", "", 5.0),
    ("stomp", "", 5.0),
]


def obj(name, kind, dims, xyz):
    return {"id": name, "type": kind, "dimensions": dims, "xyz": xyz}


SCENES = {
    "empty": [],
    "table": [
        obj("table", SolidPrimitive.BOX, [0.8, 1.2, 0.04], [0.55, 0.0, 0.2]),
        obj("pillar", SolidPrimitive.BOX, [0.1, 0.1, 0.8], [0.35, -0.35, 0.4]),
        obj("ball", SolidPrimitive.SPHERE, [0.12], [0.3, 0.3, 0.55]),
        obj("can", SolidPrimitive.CYLINDER, [0.3, 0.06], [-0.3, 0.3, 0.3]),
    ],
    "shelf": [
        obj("back", SolidPrimitive.BOX, [0.04, 1.0, 1.0], [0.75, 0.0, 0.5]),
        obj("left", SolidPrimitive.BOX, [0.35, 0.04, 1.0], [0.575, -0.5, 0.5]),
        obj("right", SolidPrimitive.BOX, [0.35, 0.04, 1.0], [0.575, 0.5, 0.5]),
        obj("bottom", SolidPrimitive.BOX, [0.35, 1.0, 0.04], [0.575, 0.0, 0.3]),
        obj("middle", SolidPrimitive.BOX, [0.35, 1.0, 0.04], [0.575, 0.0, 0.6]),
        obj("top", SolidPrimitive.BOX, [0.35, 1.0, 0.04], [0.575, 0.0, 1.0]),
    ],
}


def collision_object(o):
    c = CollisionObject()
    c.id = o["id"]
    c.header.frame_id = "panda_link0"
    p = SolidPrimitive()
    p.type = o["type"]
    p.dimensions = list(o["dimensions"])
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = o["xyz"]
    pose.orientation.w = 1.0
    c.primitives = [p]
    c.primitive_poses = [pose]
    c.operation = CollisionObject.ADD
    return c


def path_length(traj):
    pts = traj.get_robot_trajectory_msg().joint_trajectory.points
    return sum(math.dist(a.positions, b.positions) for a, b in zip(pts, pts[1:]))


def main():
    random.seed(5)
    moveit = moveit_py()
    model = moveit.get_robot_model()
    jmg = model.get_joint_model_group(GROUP)
    bounds = [
        (b.min_position, b.max_position)
        for jb in jmg.active_joint_model_bounds
        for b in jb
    ]
    psm = moveit.get_planning_scene_monitor()
    arm = moveit.get_planning_component(GROUP)
    out = {
        "group": GROUP,
        "ready": READY,
        "runs": RUNS,
        "planners": [[p, i, t] for p, i, t in PLANNERS],
        "scenes": {},
    }
    for scene_name, objects in SCENES.items():
        with psm.read_write() as scene:
            scene.remove_all_collision_objects()
            for o in objects:
                scene.apply_collision_object(collision_object(o))
            scene.current_state.set_joint_group_positions(GROUP, READY)
            scene.current_state.update()
            probe = RobotState(model)
            probe.set_to_default_values()
            goals = []
            while len(goals) < 10:
                q = [random.uniform(lo, hi) for lo, hi in bounds]
                probe.set_joint_group_positions(GROUP, q)
                probe.update()
                if not scene.is_state_colliding(
                    robot_state=probe, joint_model_group_name=GROUP, verbose=False
                ):
                    goals.append(q)
        start = RobotState(model)
        start.set_to_default_values()
        start.set_joint_group_positions(GROUP, READY)
        start.update()
        results = []
        for gi, q in enumerate(goals):
            goal = RobotState(model)
            goal.set_to_default_values()
            goal.set_joint_group_positions(GROUP, q)
            goal.update()
            for pipeline, planner_id, budget in PLANNERS:
                for run in range(RUNS):
                    params = PlanRequestParameters(moveit, "plan_request_params")
                    params.planning_pipeline = pipeline
                    params.planner_id = planner_id
                    params.planning_time = budget
                    params.planning_attempts = 1
                    arm.set_start_state(robot_state=start)
                    arm.set_goal_state(robot_state=goal)
                    t0 = time.perf_counter()
                    res = arm.plan(single_plan_parameters=params)
                    wall = time.perf_counter() - t0
                    ok = bool(res)
                    results.append(
                        {
                            "goal": gi,
                            "pipeline": pipeline,
                            "planner": planner_id,
                            "run": run,
                            "success": ok,
                            "planning_time": res.planning_time if ok else None,
                            "wall_time": wall,
                            "path_length": path_length(res.trajectory) if ok else None,
                            "waypoints": len(
                                res.trajectory.get_robot_trajectory_msg().joint_trajectory.points
                            )
                            if ok
                            else 0,
                        }
                    )
            print(scene_name, gi, flush=True)
        out["scenes"][scene_name] = {
            "objects": objects,
            "goals": goals,
            "results": results,
        }
    path = pathlib.Path(__file__).with_name("moveit_bench.json")
    path.write_text(json.dumps(out))
    print("wrote", path, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
