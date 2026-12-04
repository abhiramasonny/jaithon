"""Writes tests/golden/moveit_core.json from MoveIt 2 (Jazzy) on the moveit_resources Panda: the model's groups,
joints, links and bounds, link transforms and Jacobians at random states, and collision results (self, and
against world objects) at random states.

Run with moveit_py from a pixi workspace that has ros-jazzy-moveit-py and the panda resources:
    pixi run python -I /path/to/make_moveit_core.py
"""

import json
import os
import pathlib
import random

import numpy as np
from geometry_msgs.msg import Pose
from moveit.core.planning_scene import PlanningScene
from moveit.core.robot_model import RobotModel
from moveit.core.robot_state import RobotState
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

SHARE = os.environ["CONDA_PREFIX"] + "/share"


def box(name, size, xyz):
    o = CollisionObject()
    o.id = name
    o.header.frame_id = "panda_link0"
    p = SolidPrimitive()
    p.type = SolidPrimitive.BOX
    p.dimensions = list(size)
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = xyz
    pose.orientation.w = 1.0
    o.primitives = [p]
    o.primitive_poses = [pose]
    o.operation = CollisionObject.ADD
    return o


def shaped(name, kind, dims, xyz):
    o = box(name, [0.1, 0.1, 0.1], xyz)
    o.primitives[0].type = kind
    o.primitives[0].dimensions = list(dims)
    return o


def eef_name(g):
    try:
        return g.eef_name
    except RuntimeError:
        return ""


def main():
    rng = random.Random(11)
    model = RobotModel(
        urdf_xml_path=SHARE + "/moveit_resources_panda_description/urdf/panda.urdf",
        srdf_xml_path=SHARE + "/moveit_resources_panda_moveit_config/config/panda.srdf",
    )
    out = {
        "model_frame": model.model_frame,
        "root_joint": model.root_joint_name,
        "groups": {},
    }
    for name in model.joint_model_group_names:
        g = model.get_joint_model_group(name)
        out["groups"][name] = {
            "joints": list(g.joint_model_names),
            "active": list(g.active_joint_model_names),
            "links": list(g.link_model_names),
            "eef": eef_name(g),
            "bounds": [
                [b[0].min_position, b[0].max_position, b[0].max_velocity]
                for b in g.active_joint_model_bounds
            ],
        }
    arm = model.get_joint_model_group("panda_arm")
    bounds = [
        (b[0].min_position, b[0].max_position) for b in arm.active_joint_model_bounds
    ]
    links = [
        "panda_link0",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_link8",
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
    ]
    state = RobotState(model)
    fk = []
    for _ in range(40):
        q = [rng.uniform(lo, hi) for lo, hi in bounds]
        finger = rng.uniform(0.0, 0.04)
        state.set_joint_group_positions("panda_arm", np.array(q))
        state.set_joint_group_positions("hand", np.array([finger]))
        state.update()
        frames = {l: state.get_global_link_transform(l).tolist() for l in links}
        jac = state.get_jacobian("panda_arm", np.array([0.0, 0.0, 0.0])).tolist()
        fk.append({"q": q, "finger": finger, "frames": frames, "jacobian_link8": jac})
    out["fk"] = fk
    scene = PlanningScene(model)
    selfs = []
    for _ in range(300):
        q = [rng.uniform(lo, hi) for lo, hi in bounds]
        finger = rng.uniform(0.0, 0.04)
        s = RobotState(model)
        s.set_joint_group_positions("panda_arm", np.array(q))
        s.set_joint_group_positions("hand", np.array([finger]))
        s.update()
        selfs.append(
            {
                "q": q,
                "finger": finger,
                "colliding": bool(scene.is_state_colliding(s, "", False)),
            }
        )
    out["self_collision"] = selfs
    world = PlanningScene(model)
    objects = [
        box("table", [0.8, 1.2, 0.04], (0.55, 0.0, 0.2)),
        box("pillar", [0.1, 0.1, 0.8], (0.35, -0.35, 0.4)),
        shaped("ball", SolidPrimitive.SPHERE, [0.12], (0.3, 0.3, 0.55)),
        shaped("can", SolidPrimitive.CYLINDER, [0.3, 0.06], (-0.3, 0.3, 0.3)),
    ]
    for o in objects:
        world.apply_collision_object(o)
    worlds = []
    for _ in range(300):
        q = [rng.uniform(lo, hi) for lo, hi in bounds]
        finger = rng.uniform(0.0, 0.04)
        s = RobotState(model)
        s.set_joint_group_positions("panda_arm", np.array(q))
        s.set_joint_group_positions("hand", np.array([finger]))
        s.update()
        worlds.append(
            {
                "q": q,
                "finger": finger,
                "colliding": bool(world.is_state_colliding(s, "", False)),
            }
        )
    out["world_objects"] = [
        {
            "id": o.id,
            "type": int(o.primitives[0].type),
            "dimensions": list(o.primitives[0].dimensions),
            "xyz": [
                o.primitive_poses[0].position.x,
                o.primitive_poses[0].position.y,
                o.primitive_poses[0].position.z,
            ],
        }
        for o in objects
    ]
    out["world_collision"] = worlds
    path = pathlib.Path(__file__).with_name("moveit_core.json")
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(
        f"wrote {path}: {len(fk)} fk, {sum(c['colliding'] for c in selfs)}/{len(selfs)} self, "
        f"{sum(c['colliding'] for c in worlds)}/{len(worlds)} world colliding"
    )


if __name__ == "__main__":
    main()
