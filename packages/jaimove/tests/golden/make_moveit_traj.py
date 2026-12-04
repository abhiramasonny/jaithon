"""Writes tests/golden/moveit_traj.json from MoveIt 2 (Jazzy) on the moveit_resources Panda: TOTG time
parameterization and Ruckig smoothing of fixed joint-space paths for panda_arm, with the model bounds used (joint_limits.yaml applied through MoveItPy).

Run with moveit_py from a pixi workspace that has ros-jazzy-moveit-py and the panda resources:
    pixi run python -I /path/to/make_moveit_traj.py
"""

import json
import sys
import os
import pathlib
import random

from moveit.core.robot_state import RobotState
from moveit.core.robot_trajectory import RobotTrajectory
from moveit_msgs.msg import RobotTrajectory as RobotTrajectoryMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from moveit_setup import moveit_py  # noqa: E402

SHARE = os.environ["CONDA_PREFIX"] + "/share"
GROUP = "panda_arm"


def trajectory(model, names, waypoints):
    msg = RobotTrajectoryMsg()
    jt = JointTrajectory()
    jt.joint_names = names
    for q in waypoints:
        p = JointTrajectoryPoint()
        p.positions = list(q)
        jt.points.append(p)
    msg.joint_trajectory = jt
    start = RobotState(model)
    start.set_to_default_values()
    start.set_joint_group_positions(GROUP, list(waypoints[0]))
    start.update()
    traj = RobotTrajectory(model)
    traj.joint_model_group_name = GROUP
    traj.set_robot_trajectory_msg(start, msg)
    return traj


def dump(traj):
    out = traj.get_robot_trajectory_msg().joint_trajectory
    return [
        {
            "t": p.time_from_start.sec + p.time_from_start.nanosec * 1e-9,
            "q": [round(x, 10) for x in p.positions],
            "v": [round(x, 10) for x in p.velocities],
            "a": [round(x, 10) for x in p.accelerations],
        }
        for p in out.points
    ]


def main():
    random.seed(11)
    moveit = moveit_py()
    model = moveit.get_robot_model()
    jmg = model.get_joint_model_group(GROUP)
    names = list(jmg.active_joint_model_names)
    bounds = [
        [
            b.min_position,
            b.max_position,
            b.max_velocity,
            b.max_acceleration,
            b.acceleration_bounded,
        ]
        for jb in jmg.active_joint_model_bounds
        for b in jb
    ]
    lo = [b[0] for b in bounds]
    hi = [b[1] for b in bounds]

    def rand_q():
        return [random.uniform(l + 0.1, h - 0.1) for l, h in zip(lo, hi)]

    paths = [
        [
            [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            [0.5, -0.3, 0.2, -1.8, 0.1, 1.9, 0.3],
        ],
        [
            [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            [0.3, -0.5, 0.1, -2.0, 0.0, 1.7, 0.6],
            [0.8, -0.2, 0.4, -1.5, 0.3, 2.0, 0.2],
        ],
    ]
    for n in (4, 6):
        paths.append([rand_q() for _ in range(n)])
    cases = []
    for i, path in enumerate(paths):
        for vs, acs in ((1.0, 1.0), (0.5, 0.25)):
            totg = trajectory(model, names, path)
            ok = totg.apply_totg_time_parameterization(
                vs, acs, path_tolerance=0.1, resample_dt=0.1, min_angle_change=0.001
            )
            case = {
                "path": path,
                "velocity_scaling": vs,
                "acceleration_scaling": acs,
                "totg_ok": bool(ok),
                "totg": dump(totg) if ok else [],
            }
            ruck = trajectory(model, names, path)
            ruck.apply_totg_time_parameterization(
                vs, acs, path_tolerance=0.1, resample_dt=0.1, min_angle_change=0.001
            )
            rok = ruck.apply_ruckig_smoothing(
                vs, acs, mitigate_overshoot=False, overshoot_threshold=0.01
            )
            case["ruckig_ok"] = bool(rok)
            case["ruckig"] = dump(ruck) if rok else []
            cases.append(case)
    out = {"group": GROUP, "joints": names, "bounds": bounds, "cases": cases}
    path = pathlib.Path(__file__).with_name("moveit_traj.json")
    path.write_text(json.dumps(out))
    print("wrote", path, len(cases), "cases")
    moveit.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
