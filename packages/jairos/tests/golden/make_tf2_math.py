"""Writes tests/golden/tf2_math.json: RPY and quaternion conversions from PyKDL and geometry transforms from tf2_geometry_msgs.

cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_tf2_math.py
"""

import json
import math
import pathlib
import random

import PyKDL
import tf2_geometry_msgs  # noqa: F401
from geometry_msgs.msg import (
    PointStamped,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    Vector3Stamped,
)
from tf2_geometry_msgs import (
    do_transform_point,
    do_transform_pose,
    do_transform_pose_with_covariance_stamped,
    do_transform_vector3,
)

here = pathlib.Path(__file__).resolve().parent
rng = random.Random(7)


def rand_quat():
    v = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def make_transform():
    t = TransformStamped()
    t.header.frame_id = "target"
    t.child_frame_id = "source"
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = [
        rng.uniform(-3, 3) for _ in range(3)
    ]
    q = rand_quat()
    (
        t.transform.rotation.x,
        t.transform.rotation.y,
        t.transform.rotation.z,
        t.transform.rotation.w,
    ) = q
    return t


def tf_json(t):
    p, r = t.transform.translation, t.transform.rotation
    return {"p": [p.x, p.y, p.z], "q": [r.x, r.y, r.z, r.w]}


rpy = []
for _ in range(60):
    r, p, y = (
        rng.uniform(-math.pi, math.pi),
        rng.uniform(-1.5, 1.5),
        rng.uniform(-math.pi, math.pi),
    )
    rpy.append(
        {"rpy": [r, p, y], "q": list(PyKDL.Rotation.RPY(r, p, y).GetQuaternion())}
    )

from_quat = []
for _ in range(60):
    q = rand_quat()
    rot = PyKDL.Rotation.Quaternion(*q)
    r, p, y = rot.GetRPY()
    if abs(p) < 1.5:
        from_quat.append({"q": q, "rpy": [r, p, y]})

points, vectors, poses, covs = [], [], [], []
for _ in range(25):
    t = make_transform()
    pt = PointStamped()
    pt.point.x, pt.point.y, pt.point.z = [rng.uniform(-5, 5) for _ in range(3)]
    out = do_transform_point(pt, t)
    points.append(
        {
            "tf": tf_json(t),
            "in": [pt.point.x, pt.point.y, pt.point.z],
            "out": [out.point.x, out.point.y, out.point.z],
        }
    )
    vec = Vector3Stamped()
    vec.vector.x, vec.vector.y, vec.vector.z = [rng.uniform(-5, 5) for _ in range(3)]
    out = do_transform_vector3(vec, t)
    vectors.append(
        {
            "tf": tf_json(t),
            "in": [vec.vector.x, vec.vector.y, vec.vector.z],
            "out": [out.vector.x, out.vector.y, out.vector.z],
        }
    )
    ps = PoseStamped()
    ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = [
        rng.uniform(-5, 5) for _ in range(3)
    ]
    q = rand_quat()
    (
        ps.pose.orientation.x,
        ps.pose.orientation.y,
        ps.pose.orientation.z,
        ps.pose.orientation.w,
    ) = q
    out = do_transform_pose(ps.pose, t)
    poses.append(
        {
            "tf": tf_json(t),
            "in": {
                "p": [ps.pose.position.x, ps.pose.position.y, ps.pose.position.z],
                "q": q,
            },
            "out": {
                "p": [out.position.x, out.position.y, out.position.z],
                "q": [
                    out.orientation.x,
                    out.orientation.y,
                    out.orientation.z,
                    out.orientation.w,
                ],
            },
        }
    )
    pc = PoseWithCovarianceStamped()
    pc.pose.pose = ps.pose
    cov = [0.0] * 36
    a = [[rng.uniform(-1, 1) for _ in range(6)] for _ in range(6)]
    for i in range(6):
        for j in range(6):
            cov[i * 6 + j] = sum(a[i][k] * a[j][k] for k in range(6))
    pc.pose.covariance = cov
    out = do_transform_pose_with_covariance_stamped(pc, t)
    covs.append(
        {"tf": tf_json(t), "in": cov, "pose_q": q, "out": list(out.pose.covariance)}
    )

(here / "tf2_math.json").write_text(
    json.dumps(
        {
            "rpy": rpy,
            "from_quat": from_quat,
            "points": points,
            "vectors": vectors,
            "poses": poses,
            "covariances": covs,
        },
        separators=(",", ":"),
    )
)
