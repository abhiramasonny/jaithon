#: jaiZebo robot sensors on small built worlds: camera depth and segmentation, lidar ranges, IMU at rest and in free
#: fall, force-torque of a hanging and a swinging pendulum, joint state, odometry, update rates, and sensors built
#: from MJCF, SDF and URDF `<gazebo>` descriptions; contact forces and force-torque balance a resting rover.
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_CYLINDER, GEOM_PLANE, GEOM_SPHERE, JNT_FREE, JNT_HINGE
from jaizebo.phys.mjcf import load_mjcf_string
from jaizebo.phys.sdf import load_sdf
from jaizebo.phys.urdf import load_urdf
from jaizebo.phys.world import World
from jaizebo.robot_sensors import RobotSensors, MJCF_CAMERA_TO_RENDER
from jaizebo.scene_sync import SceneSync, instance_body, render_geoms
from std.render import has_raytracing, is_available
from std.test import assert_eq, assert_near, assert_true
from std.io import write_file
import std.math as math
import std.os as os

let _INF: float = float("inf")

fn _room() -> World {
    let b = Builder("room")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let _mount = b.add_body("mount", 0, [0.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    let target = b.add_body("target", 0, [3.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    b.add_geom("target_box", target, GEOM_BOX, [0.5, 0.5, 0.5])
    let ball = b.add_body("ball", 0, [0.0, 3.0, 2.0], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("ball_free", ball, JNT_FREE)
    b.add_geom("ball_geom", ball, GEOM_SPHERE, [0.1])
    return World(b.build())
}

fn _pendulum() -> World {
    let b = Builder("pendulum")
    let bob = b.add_body("bob", 0, [0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0])
    let j = b.add_joint("swing", bob, JNT_HINGE)
    j.axis = [0.0, 1.0, 0.0]
    let g = b.add_geom("mass", bob, GEOM_SPHERE, [0.1])
    g.pos = [0.0, 0.0, -0.5]
    g.mass = 2.0
    return World(b.build())
}

fn test_render_geoms_prefers_visual_geoms() -> void {
    let w = _room()
    let drawn = render_geoms(w.model)
    assert_eq(drawn.len(), 3)
    assert_eq(instance_body(w.model.body_id("target") + 1), w.model.body_id("target"))
}

fn test_camera_depth_and_segmentation_of_a_box() -> void {
    if not is_available() { return }
    let w = _room()
    let rs = RobotSensors(w)
    let cam = rs.camera(
        "front",
        "mount",
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        64,
        48,
        1.0,
        true,
        true,
        true
    )
    let got = rs.update()
    assert_eq(got.len(), 1)
    let depth = cam.depth()
    let center = 24 * 64 + 32
    assert_near(depth[center], 2.5, 1e-4)
    let target = w.model.body_id("target")
    assert_eq(cam.instances()[center], target + 1)
    assert_eq(instance_body(cam.instances()[center]), target)
    assert_eq(cam.instances()[2], 0)
    assert_eq(cam.instances()[47 * 64 + 2], 1, "the floor belongs to the world body")
    let rgb = cam.rgb()
    assert_true(rgb[center] & 0xFF > 20)
}

fn test_lidar_ranges_to_box_and_floor() -> void {
    if not is_available() or not has_raytracing() { return }
    let w = _room()
    let rs = RobotSensors(w)
    let flat = rs.lidar("scan", "mount", [0.0, 0.0, 0.0], samples: 360)
    let tilted = rs.lidar(
        "cloud",
        "mount",
        [0.0, 0.0, 0.0],
        channels: 4,
        samples: 90,
        v_min: -0.5,
        v_max: -0.2
    )
    rs.update()
    let l = flat.lidar ?? (throw RuntimeError("no lidar"))
    let k0 = 180
    assert_near(l.azimuth(k0), 0.0, 1e-9)
    assert_near(l.ranges[k0], 2.5, 1e-3)
    let side = 270
    assert_eq(l.ranges[side], _INF, "a horizontal ray along +y misses everything")
    let c = tilted.lidar ?? (throw RuntimeError("no lidar"))
    assert_near(c.ranges[0], 0.5 / math.sin(0.5), 1e-3, "the lowest ring hits the floor")
    let pts = c.points ?? (throw RuntimeError("no points"))
    assert_near(pts[2], -0.5, 1e-3)
}

fn test_imu_at_rest_reads_plus_g_up() -> void {
    let w = _room()
    let rs = RobotSensors(w)
    let imu = rs.imu("imu", "mount", rate: 100.0)
    for _i in 0..20 {
        w.step()
        rs.update()
    }
    assert_true(imu.count >= 4)
    assert_near(imu.linear_acceleration[0], 0.0, 1e-9)
    assert_near(imu.linear_acceleration[2], 9.81, 1e-9)
    assert_near(imu.angular_velocity[2], 0.0, 1e-12)
}

fn test_imu_in_a_rotated_frame_and_in_free_fall() -> void {
    let w = _room()
    let rs = RobotSensors(w)
    let s = math.sqrt(0.5)
    let side = rs.imu("side", "mount", quat: [s, s, 0.0, 0.0])
    let falling = rs.imu("fall", "ball", rate: 0.0)
    for _i in 0..10 {
        w.step()
        rs.update()
    }
    assert_near(
        side.linear_acceleration[1],
        9.81,
        1e-9,
        "rolled 90 degrees about x, up is the sensor's y"
    )
    assert_near(
        falling.linear_acceleration[2],
        0.0,
        1e-6,
        "a body in free fall feels no specific force"
    )
}

fn test_imu_noise_is_seeded() -> void {
    let w = _room()
    let rs = RobotSensors(w)
    let a = rs.imu("a", "mount", rate: 0.0, accel_noise: 0.1, seed: 4)
    let b = rs.imu("b", "mount", rate: 0.0, accel_noise: 0.1, seed: 4)
    var sq = 0.0
    for _i in 0..200 {
        w.step()
        rs.update()
        assert_eq(a.linear_acceleration, b.linear_acceleration)
        sq += a.linear_acceleration[0] ** 2
    }
    assert_near((sq / a.count) ** 0.5, 0.1, 0.03)
}

fn test_force_torque_of_a_hanging_pendulum() -> void {
    let w = _pendulum()
    let rs = RobotSensors(w)
    let ft = rs.force_torque("ft", "swing", rate: 0.0)
    w.step()
    rs.update()
    assert_near(ft.force[2], 2.0 * 9.81, 1e-6)
    assert_near(ft.force[0], 0.0, 1e-9)
    assert_near(ft.torque[1], 0.0, 1e-9)
}

fn test_force_torque_of_a_free_hinge_has_no_axial_torque() -> void {
    let w = _pendulum()
    w.qpos[0] = 0.6
    let rs = RobotSensors(w)
    let ft = rs.force_torque("ft", 0, rate: 0.0)
    for _i in 0..50 {
        w.step()
        rs.update()
        assert_near(
            ft.torque[1],
            0.0,
            1e-6,
            "an unactuated hinge transmits no torque about its axis"
        )
    }
    let th = w.qpos[0]
    let om = w.qvel[0]
    let radial = 2.0 * (9.81 * math.cos(th) + 0.5 * om * om)
    assert_near(
        ft.force[2],
        radial,
        0.05 * radial,
        "tension balances gravity and the centripetal force"
    )
}

fn test_joint_state_and_odometry() -> void {
    let w = _pendulum()
    w.qpos[0] = 0.25
    let rs = RobotSensors(w)
    let js = rs.joint_state(rate: 0.0)
    w.step()
    rs.update()
    assert_eq(js.names, ["swing"])
    assert_near(js.position[0], w.qpos[0], 1e-12)
    assert_near(js.velocity[0], w.qvel[0], 1e-12)
    let room = _room()
    let rr = RobotSensors(room)
    let odom = rr.odometry("odom", "ball", rate: 0.0)
    for _i in 0..100 { room.step() }
    rr.update()
    assert_near(odom.position[2], room.qpos[2], 1e-12)
    assert_near(odom.linear[2], room.qvel[2], 1e-9)
    assert_true(odom.linear[2] < -1.0)
}

fn test_rates_follow_sim_time() -> void {
    let w = _room()
    let rs = RobotSensors(w)
    let fast = rs.imu("fast", "mount", rate: 250.0)
    let slow = rs.imu("slow", "mount", rate: 10.0)
    rs.update()
    for _i in 0..500 {
        w.step()
        rs.update()
    }
    assert_eq(fast.count, 251)
    assert_eq(slow.count, 11)
}

fn test_mjcf_camera_rotation_looks_down_minus_z() -> void {
    let q = MJCF_CAMERA_TO_RENDER
    let (w, x, y, z) = (q[0], q[1], q[2], q[3])
    let fx = 1.0 - 2.0 * (y * y + z * z)
    let fz = 2.0 * (x * z - w * y)
    assert_near(fx, 0.0, 1e-12)
    assert_near(fz, -1.0, 1e-12)
}

fn test_scene_sync_follows_the_world() -> void {
    if not is_available() { return }
    let w = _room()
    let sync = SceneSync(w)
    assert_eq(sync.nodes.len(), 3)
    for _i in 0..50 { w.step() }
    w.sync()
    sync.update()
    sync.free()
}

let _MJCF = "<mujoco><worldbody><geom type='plane' size='0 0 1'/><body name='box' pos='0 0 1'><freejoint/>" +
    "<geom type='box' size='0.1 0.1 0.1'/><site name='imu' pos='0 0 0.05'/>" +
    "<camera name='eye' pos='0.3 0 0' xyaxes='0 -1 0 0 0 1' resolution='40 30'/></body></worldbody>" +
    "<sensor><accelerometer site='imu'/><gyro site='imu'/></sensor></mujoco>"

fn test_sensors_from_mjcf_plugins() -> void {
    let w = World(load_mjcf_string(_MJCF).build())
    let rs = RobotSensors(w)
    assert_eq(rs.from_plugins(), 2)
    assert_eq(rs.sensors.map(|s| (s.kind, s.name)), [("camera", "eye"), ("imu", "imu")])
    let imu: any = rs.sensors[1]
    assert_eq(imu.pos, [0.0, 0.0, 0.05])
    let cam: any = rs.sensors[0]
    assert_eq((cam.intrinsics.width, cam.intrinsics.height), (40, 30))
    rs.update()
    assert_near(imu.linear_acceleration[2], 9.81, 1e-9)
}

let _SDF = "<sdf version='1.9'><model name='bot'><link name='base'><pose>0 0 0.5 0 0 0</pose>" +
    "<collision name='c'><geometry><box><size>0.2 0.2 0.2</size></box></geometry></collision>" +
    "<sensor name='laser' type='gpu_lidar'><pose>0.1 0 0.2 0 0 0</pose><update_rate>5</update_rate><topic>scan</topic>" +
    "<lidar><scan><horizontal><samples>90</samples><min_angle>-1</min_angle><max_angle>1</max_angle></horizontal></scan>" +
    "<range><min>0.2</min><max>12</max></range></lidar></sensor>" +
    "<sensor name='imu_sensor' type='imu'><update_rate>200</update_rate></sensor>" +
    "<sensor name='bumper' type='contact'/></link></model></sdf>"

let _URDF = "<robot name='r'><link name='base'><visual><geometry><box size='0.2 0.2 0.2'/></geometry></visual></link>" +
    "<gazebo reference='base'><sensor name='cam' type='depth_camera'><pose>0.1 0 0 0 0 1.5707963</pose>" +
    "<update_rate>15</update_rate><camera><horizontal_fov>1.2</horizontal_fov><image><width>64</width><height>48</height>" +
    "</image></camera></sensor></gazebo></robot>"

fn _tmp(name: str, text: str) -> str {
    let path = f"{os.temp_dir()}/jaizebo-sensors-{name}"
    write_file(path, text)
    return path
}

fn test_sensors_from_sdf() -> void {
    let w = World(load_sdf(_tmp("bot.sdf", _SDF)).build())
    let rs = RobotSensors(w)
    assert_eq(rs.from_plugins(), 3)
    let laser: any = rs.get("laser") ?? (throw ValueError("no laser"))
    assert_eq(
        (laser.kind, laser.channels, laser.samples, laser.rate, laser.topic),
        ("lidar", 1, 90, 5.0, "scan")
    )
    assert_near(laser.pos[2], 0.2, 1e-12)
    let l = laser.lidar
    if l is not null {
        assert_near(l.h_min, -1.0, 1e-12)
        assert_near(l.range_max, 12.0, 1e-12)
    }
    let imu: any = rs.get("imu_sensor") ?? (throw ValueError("no imu"))
    assert_eq(imu.rate, 200.0)
    assert_eq((rs.get("bumper") ?? (throw ValueError("no bumper"))).kind, "contact")
}

fn test_sensors_from_urdf_gazebo_tags() -> void {
    let w = World(load_urdf(_tmp("r.urdf", _URDF)).build())
    let rs = RobotSensors(w)
    assert_eq(rs.from_plugins(), 1)
    let cam: any = rs.sensors[0]
    assert_eq(
        (cam.name, cam.want_depth, cam.want_rgb, cam.rate, cam.intrinsics.width),
        ("cam", true, false, 15.0, 64)
    )
    assert_near(cam.intrinsics.hfov(), 1.2, 1e-9)
    assert_near(cam.quat[0], math.cos(0.7853981), 1e-6)
    assert_near(cam.quat[3], math.sin(0.7853981), 1e-6)
}

fn _rover() -> World {
    let b = Builder("rover")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let chassis = b.add_body("chassis", 0, [0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("base", chassis, JNT_FREE)
    b.add_geom("hull", chassis, GEOM_BOX, [0.2, 0.15, 0.05]).mass = 4.0
    let caster = b.add_geom("caster", chassis, GEOM_SPHERE, [0.05])
    caster.pos = [-0.15, 0.0, -0.05]
    caster.mass = 0.1
    let s = math.sqrt(0.5)
    for (side, y) in [("left", 0.2), ("right", -0.2)] {
        let w = b.add_body(f"{side}_wheel", chassis, [0.05, y, 0.0], [1.0, 0.0, 0.0, 0.0])
        let j = b.add_joint(f"{side}_wheel_joint", w, JNT_HINGE)
        j.axis = [0.0, 1.0, 0.0]
        let g = b.add_geom(f"{side}_tire", w, GEOM_CYLINDER, [0.1, 0.02])
        g.quat = [s, s, 0.0, 0.0]
        g.mass = 0.5
    }
    return World(b.build())
}

fn test_contact_sensor_carries_a_resting_box() -> void {
    let b = Builder("rest")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let body = b.add_body("box", 0, [0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("free", body, JNT_FREE)
    b.add_geom("cube", body, GEOM_BOX, [0.1, 0.1, 0.1]).mass = 2.0
    let w = World(b.build())
    let rs = RobotSensors(w)
    let touch = rs.contact("touch", "box", rate: 0.0)
    for _i in 0..500 { w.step() }
    rs.update()
    assert_true(touch.contacts.len() >= 4)
    assert_near(
        touch.total_force[2],
        2.0 * 9.81,
        0.01 * 2.0 * 9.81,
        "the floor carries the box's weight"
    )
    for c in touch.contacts {
        assert_true(c.normal[2] > 0.99, "normals point into the box")
        assert_eq(c.other_body, 0)
    }
}

fn test_contacts_and_force_torque_balance_a_resting_rover() -> void {
    let w = _rover()
    let rs = RobotSensors(w)
    let chassis = rs.contact("chassis", "chassis", rate: 0.0)
    let left = rs.contact("left", "left_wheel", rate: 0.0)
    let right = rs.contact("right", "right_wheel", rate: 0.0)
    let axle = rs.force_torque("axle", "left_wheel_joint", rate: 0.0)
    for _i in 0..1000 { w.step() }
    rs.update()
    let weight = 5.1 * 9.81
    assert_near(
        chassis.total_force[2] + left.total_force[2] + right.total_force[2],
        weight,
        0.01 * weight
    )
    assert_near(
        axle.force[2],
        0.5 * 9.81 - left.total_force[2],
        0.02 * weight,
        "the axle carries what the tire does not"
    )
}

fn test_sampling_dynamics_sensors_leaves_the_trajectory_unchanged() -> void {
    let a = _rover()
    let b = _rover()
    let rs = RobotSensors(a)
    rs.contact("touch", "chassis", rate: 0.0)
    rs.force_torque("axle", "left_wheel_joint", rate: 0.0)
    rs.imu("imu", "chassis", rate: 0.0)
    for _i in 0..300 {
        a.qfrc_applied[6] = 0.3
        b.qfrc_applied[6] = 0.3
        a.step()
        rs.update()
        b.step()
    }
    assert_eq(a.qpos, b.qpos)
    assert_eq(a.qvel, b.qvel)
}

fn test_sensors_restart_after_a_reset() -> void {
    let w = _room()
    let rs = RobotSensors(w)
    let imu = rs.imu("imu", "mount", rate: 10.0)
    for _i in 0..100 {
        w.step()
        rs.update()
    }
    let before = imu.count
    w.reset()
    for _i in 0..60 {
        w.step()
        rs.update()
    }
    assert_eq(imu.count, before + 2, "samples resume at the reset time and 0.1 s later")
}

fn test_loader_visuals_hide_collision_geoms() -> void {
    let sdf = "<sdf version='1.9'><model name='m'><link name='l'>" +
        "<collision name='c'><geometry><box><size>0.2 0.2 0.2</size></box></geometry></collision>" +
        "<visual name='v'><geometry><sphere><radius>0.1</radius></sphere></geometry></visual>" +
        "</link></model></sdf>"
    let m = load_sdf(_tmp("vis.sdf", sdf)).build()
    let drawn = render_geoms(m)
    assert_eq(drawn.len(), 1)
    assert_eq(m.geom_type[drawn[0]], GEOM_SPHERE)
}
