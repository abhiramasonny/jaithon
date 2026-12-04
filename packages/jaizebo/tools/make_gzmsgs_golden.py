"""gz-msgs codec goldens from the real gz.msgs10 Python bindings (run with Gazebo's Python, e.g. PX4's pixi env).

python -I make_gzmsgs_golden.py out.json
"""

import json
import math
import sys

from google.protobuf.descriptor import FieldDescriptor as FD
from gz.msgs10 import (
    boolean_pb2,
    discovery_pb2,
    double_v_pb2,
    image_pb2,
    imu_pb2,
    laserscan_pb2,
    odometry_pb2,
    pose_pb2,
    pose_v_pb2,
    scene_pb2,
    stringmsg_pb2,
    time_pb2,
    twist_pb2,
    world_control_pb2,
    world_stats_pb2,
    wrench_pb2,
    entity_factory_pb2,
    clock_pb2,
    model_pb2,
    navsat_pb2,
    fluid_pressure_pb2,
    magnetometer_pb2,
    altimeter_pb2,
    contacts_pb2,
    joint_trajectory_pb2,
    pointcloud_packed_pb2,
    actuators_pb2,
    float_v_pb2,
    int32_v_pb2,
    entity_pb2,
    light_pb2,
    uint64_v_pb2,
)


def plain(msg):
    out = {}
    for fd, value in msg.ListFields():
        if fd.type == FD.TYPE_MESSAGE:
            out[fd.name] = (
                [plain(v) for v in value]
                if fd.is_repeated
                else plain(value)
            )
        elif fd.type == FD.TYPE_ENUM:
            names = fd.enum_type.values_by_number
            conv = lambda v: names[v].name if v in names else v
            out[fd.name] = (
                [conv(v) for v in value]
                if fd.is_repeated
                else conv(value)
            )
        elif fd.type == FD.TYPE_BYTES:
            out[fd.name] = {"hex": value.hex()}
        elif fd.type in (FD.TYPE_DOUBLE, FD.TYPE_FLOAT):

            def fl(v):
                if math.isnan(v):
                    return {"float": "nan"}
                if math.isinf(v):
                    return {"float": "inf" if v > 0 else "-inf"}
                return {"float": repr(float(v))}

            out[fd.name] = (
                [fl(v) for v in value] if fd.is_repeated else fl(value)
            )
        else:
            wrap = lambda v: {"i64": str(v - 2**64)} if isinstance(v, int) and v >= 2**63 else v
            out[fd.name] = [wrap(v) for v in value] if fd.is_repeated else wrap(value)
    return out


def stamp(h, sec, nsec, frame=None):
    h.stamp.sec = sec
    h.stamp.nsec = nsec
    if frame:
        d = h.data.add()
        d.key = "frame_id"
        d.value.append(frame)


cases = []


def add(m):
    cases.append(
        {
            "type": m.DESCRIPTOR.full_name,
            "fields": plain(m),
            "hex": m.SerializeToString().hex(),
            "text": str(m),
        }
    )


t = time_pb2.Time(sec=12, nsec=345000000)
add(t)
add(time_pb2.Time(sec=-3, nsec=-1))
add(
    clock_pb2.Clock(
        sim=time_pb2.Time(sec=4, nsec=586000000), real=time_pb2.Time(sec=8, nsec=1)
    )
)
p = pose_pb2.Pose(name="vehicle_blue", id=9)
p.position.x, p.position.y, p.position.z = 0.1, -2.0, 0.325
p.orientation.w, p.orientation.z = 0.7071067811865476, 0.7071067811865475
stamp(p.header, 1, 2, "world")
add(p)
pv = pose_v_pb2.Pose_V()
for i in range(3):
    q = pv.pose.add()
    q.name = f"link{i}"
    q.id = i + 1
    q.position.x = i * 1.5
    q.orientation.w = 1.0
add(pv)
tw = twist_pb2.Twist()
tw.linear.x = 0.5
tw.angular.z = -0.25
add(tw)
od = odometry_pb2.Odometry()
stamp(od.header, 3, 4, "odom")
od.pose.position.x = 1e-9
od.pose.orientation.w = 1.0
od.twist.linear.x = 1.0 / 3.0
add(od)
im = imu_pb2.IMU(entity_name="imu_sensor")
im.orientation.w = 1.0
im.linear_acceleration.z = 9.8
im.angular_velocity.x = 1e300
im.orientation_covariance.data.extend([0.1, 0.0, 0.0])
add(im)
ls = laserscan_pb2.LaserScan(
    frame="lidar",
    count=5,
    angle_min=-0.5,
    angle_max=0.5,
    range_min=0.08,
    range_max=10.0,
)
ls.ranges.extend([1.0, float("inf"), 2.5, 0.0, -float("inf")])
ls.intensities.extend([0.0] * 5)
add(ls)
img = image_pb2.Image(
    width=2, height=2, step=6, pixel_format_type=image_pb2.__dict__.get("RGB_INT8", 3)
)
img.data = bytes(range(12))
add(img)
wc = world_control_pb2.WorldControl(pause=True, multi_step=10)
wc.reset.all = True
add(wc)
ws = world_stats_pb2.WorldStatistics(
    iterations=1234567890123, paused=False, real_time_factor=0.99
)
ws.sim_time.sec = 1
ws.step_size.nsec = 1000000
add(ws)
add(stringmsg_pb2.StringMsg(data='hello "gz"\n\té'))
add(boolean_pb2.Boolean(data=True))
add(boolean_pb2.Boolean(data=False))
dv = double_v_pb2.Double_V()
dv.data.extend([1.0, -0.0, 1e-310, 123456789.123456789])
add(dv)
fv = float_v_pb2.Float_V()
fv.data.extend([0.1, 3.4e38, 1e-45])
add(fv)
iv = int32_v_pb2.Int32_V()
iv.data.extend([0, -1, 2147483647, -2147483648])
add(iv)
uv = uint64_v_pb2.UInt64_V()
uv.data.extend([0, 18446744073709551615, 1])
add(uv)
wr = wrench_pb2.Wrench()
wr.force.x = 10.0
wr.torque.z = -2.5
add(wr)
d = discovery_pb2.Discovery(
    version=10, process_uuid="0f5e-uuid", type=discovery_pb2.Discovery.ADVERTISE
)
d.pub.topic = "/clock"
d.pub.address = "tcp://127.0.0.1:41234"
d.pub.process_uuid = "0f5e-uuid"
d.pub.node_uuid = "node-uuid"
d.pub.msg_pub.ctrl = "tcp://127.0.0.1:41235"
d.pub.msg_pub.msg_type = "gz.msgs.Clock"
d.pub.msg_pub.throttled = False
d.pub.msg_pub.msgs_per_sec = 18446744073709551615
d.pub.scope = discovery_pb2.Discovery.Publisher.ALL
d.flags.relay = False
add(d)
ef = entity_factory_pb2.EntityFactory(
    name="box", allow_renaming=True, sdf="<sdf version='1.6'/>"
)
ef.pose.position.z = 1.0
add(ef)
ns = navsat_pb2.NavSat(
    latitude_deg=47.397971, longitude_deg=8.546164, altitude=488.0, frame_id="gps"
)
add(ns)
fp = fluid_pressure_pb2.FluidPressure(pressure=101325.0, variance=0.0)
add(fp)
mg = magnetometer_pb2.Magnetometer()
mg.field_tesla.x = 5.5645e-06
add(mg)
al = altimeter_pb2.Altimeter(
    vertical_position=1.5, vertical_velocity=-0.1, vertical_reference=0.0
)
add(al)
ct = contacts_pb2.Contacts()
c = ct.contact.add()
c.collision1.name = "a::b::c"
c.collision1.id = 5
pos = c.position.add()
pos.z = 0.001
add(ct)
jt = joint_trajectory_pb2.JointTrajectory()
jt.joint_names.extend(["j1", "j2"])
pt = jt.points.add()
pt.positions.extend([0.5, -0.5])
pt.time_from_start.sec = 2
add(jt)
ac = actuators_pb2.Actuators()
ac.velocity.extend([100.0, 200.0, 300.0, 400.0])
add(ac)
en = entity_pb2.Entity(name="vehicle_blue", type=entity_pb2.Entity.MODEL, id=7)
add(en)
li = light_pb2.Light(
    name="sun", type=light_pb2.Light.DIRECTIONAL, cast_shadows=True, range=1000.0
)
li.diffuse.r, li.diffuse.g, li.diffuse.b, li.diffuse.a = 0.8, 0.8, 0.8, 1.0
add(li)
pc = pointcloud_packed_pb2.PointCloudPacked(
    height=1, width=2, is_dense=True, point_step=12, row_step=24
)
f = pc.field.add()
f.name, f.offset, f.datatype, f.count = (
    "x",
    0,
    pointcloud_packed_pb2.PointCloudPacked.Field.FLOAT32,
    1,
)
pc.data = bytes(24)
add(pc)
mo = model_pb2.Model(name="m", id=3, is_static=True)
lk = mo.link.add()
lk.name = "l"
add(mo)
sc = scene_pb2.Scene(name="diff_drive", shadows=True, grid=False)
sc.ambient.r = 1.0
add(sc)

with open(sys.argv[1], "w") as fh:
    json.dump(cases, fh, indent=1)
print(len(cases), "cases")
