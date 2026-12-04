#: joint_trajectory_controller: spline sampling against hand values, tracking a mock arm through the
#: follow_joint_trajectory action, path and goal tolerances, rejected goals, preemption and cancel.
import jairos as ros
from jairos import ActionClient
from jairos.control import STRICT, SampledTrajectory
from jairos.control.testing import ControlRig, arm_urdf
from jairos.control.kernels import spline
from jairos.msg.control_msgs import FollowJointTrajectory, JointTolerance
from jairos.msg.trajectory_msgs import JointTrajectory, JointTrajectoryPoint
from jairos.msg.builtin_interfaces import Duration as DurationMsg
from std.test import assert_eq, assert_true, assert_false, assert_near

fn _pt(
    positions: list[float],
    secs: float,
    velocities: list[float] = [],
    accelerations: list[float] = []
) -> JointTrajectoryPoint {
    let ns = int(secs * 1e9)
    return JointTrajectoryPoint(
        positions: positions,
        velocities: velocities,
        accelerations: accelerations,
        time_from_start: DurationMsg(ns // 1_000_000_000, ns % 1_000_000_000)
    )
}

fn _goal(points: list[JointTrajectoryPoint], joints: list[str] = ["joint1", "joint2"]) -> any {
    let g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = joints
    g.trajectory.points = points
    return g
}

fn test_spline_segments_match_hand_values() -> void {
    var out: list[float] = [0.0, 0.0, 0.0]
    spline(out, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1, false, false, 0.5, 2.0)
    assert_near(out[0], 0.25)
    assert_near(out[1], 0.5)
    spline(out, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1, true, false, 0.5, 1.0)
    assert_near(out[0], 0.5)
    assert_near(out[1], 1.5)
    assert_near(out[2], 0.0)
    spline(out, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1, true, true, 0.5, 1.0)
    assert_near(out[0], 0.5)
    assert_near(out[1], 1.875)
    spline(out, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1, true, true, 0.25, 1.0)
    assert_near(out[0], 0.103515625)
    spline(out, [0.0, 1.0, 0.0], [2.0, 1.0, 0.0], 1, true, false, 0.75, 2.0)
    assert_near(out[0], 0.75)
    assert_near(out[1], 1.0)
    spline(out, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1, true, true, 3.0, 1.0)
    assert_near(out[0], 1.0)
    assert_near(out[1], 1.0)
    let t = SampledTrajectory(
        1,
        [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [1_000_000_000, 2_000_000_000],
        false,
        false,
        10_000_000_000
    )
    t.set_point_before(10_000_000_000, [0.0, 0.0, 0.0])
    var s: list[float] = [0.0, 0.0, 0.0]
    assert_true(t.sample(10_500_000_000, s, true))
    assert_near(s[0], 0.5)
    assert_true(t.sample(11_500_000_000, s, true))
    assert_near(s[0], 2.0)
    assert_false(t.after_last)
    assert_true(t.sample(12_500_000_000, s, true))
    assert_true(t.after_last)
    assert_near(s[0], 3.0)
    assert_false(t.sample(9_000_000_000, s, true))
}

fn _arm(params: dict[str, any] = {}, hardware: dict[str, str] = {}) -> ControlRig {
    let rig = ControlRig(
        arm_urdf(
            2,
            command: ["position"],
            state: ["position", "velocity"],
            hardware: hardware,
            initial: [0.0, 0.5]
        )
    )
    var p: dict[str, any] = {
        "joints": ["joint1", "joint2"],
        "command_interfaces": ["position"],
        "state_interfaces": ["position", "velocity"],
    }
    for (k, v) in params.items() { p[k] = v }
    rig.load("arm", "joint_trajectory_controller/JointTrajectoryController", p)
    assert_true(rig.cm.switch_controller(["arm"], [], STRICT)[0])
    return rig
}

fn _send(rig: ControlRig, client: ActionClient, goal: any, feedback: any = null) -> any {
    let f = client.send_goal_async(goal, feedback_callback: feedback)
    rig.settle(40)
    assert_true(f.done(), "goal response")
    return f.result()
}

fn test_tracks_trajectory_and_succeeds() -> void {
    let rig = _arm()
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    var feedback: list[any] = []
    let h = _send(rig, client, _goal([_pt([0.5, 0.0], 1.0), _pt([1.0, -0.5], 2.0)]), fn(m: any) -> void {
        feedback.push(m)
    })
    assert_true(h.accepted)
    let res = h.get_result_async()
    rig.run(50)
    assert_near(rig.state("joint1/position"), 0.25, 0.011)
    assert_near(rig.state("joint2/position"), 0.25, 0.011)
    rig.run(100)
    assert_near(rig.state("joint1/position"), 0.75, 0.011)
    assert_false(res.done())
    rig.run(60)
    rig.settle(40)
    assert_true(res.done())
    assert_eq(res.result().status, 4)
    assert_eq(res.result().result.error_code, FollowJointTrajectory.Result.SUCCESSFUL)
    assert_eq(res.result().result.error_string, "Goal successfully reached!")
    assert_near(rig.state("joint1/position"), 1.0)
    assert_near(rig.state("joint2/position"), -0.5)
    assert_true(feedback.len() >= 30, f"{feedback.len()} feedback messages")
    assert_eq(feedback[0].feedback.joint_names, ["joint1", "joint2"])
    rig.run(20)
    assert_near(rig.state("joint1/position"), 1.0)
    rig.close()
}

fn test_quintic_trajectory_with_velocities() -> void {
    let rig = _arm()
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    let h = _send(
        rig,
        client,
        _goal(
            [
                _pt([0.0, 0.5], 0.5, [0.0, 0.0], [0.0, 0.0]),
                _pt([1.0, 0.5], 1.5, [0.0, 0.0], [0.0, 0.0]),
            ]
        )
    )
    let res = h.get_result_async()
    rig.run(100)
    assert_near(rig.state("joint1/position"), 0.5, 0.06)
    rig.run(60)
    rig.settle(40)
    assert_eq(res.result().result.error_code, 0)
    assert_near(rig.state("joint1/position"), 1.0)
    rig.close()
}

fn test_path_tolerance_violation_aborts() -> void {
    let rig = _arm(
        {"constraints.joint1.trajectory": 0.05},
        {"position_state_following_offset": "0.2"}
    )
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    let res = _send(rig, client, _goal([_pt([0.5, 0.0], 1.0)])).get_result_async()
    rig.run(10)
    rig.settle(40)
    assert_true(res.done())
    assert_eq(res.result().status, 6)
    assert_eq(res.result().result.error_code, FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED)
    assert_true(rig.cm.get_controller("arm").is_holding())
    rig.close()
}

fn test_goal_time_tolerance_violation_aborts() -> void {
    let rig = _arm(
        {"constraints.joint1.goal": 0.01, "constraints.goal_time": 0.1},
        {"position_state_following_offset": "0.05"}
    )
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    let res = _send(rig, client, _goal([_pt([0.5, 0.0], 0.5)])).get_result_async()
    rig.run(55)
    rig.settle(40)
    assert_false(res.done())
    rig.run(12)
    rig.settle(40)
    assert_true(res.done())
    assert_eq(res.result().result.error_code, FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED)
    assert_true(
        res.result().result.error_string.starts_with(
            "Aborted due to goal_time_tolerance exceeding by"
        )
    )
    rig.close()
}

fn test_goal_tolerances_from_the_goal_override_defaults() -> void {
    let rig = _arm(
        {"constraints.joint1.goal": 0.01, "constraints.goal_time": 0.1},
        {"position_state_following_offset": "0.05"}
    )
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    let g = _goal([_pt([0.5, 0.0], 0.5)])
    g.goal_tolerance = [JointTolerance("joint1", 0.1, 0.0, 0.0)]
    let res = _send(rig, client, g).get_result_async()
    rig.run(60)
    rig.settle(40)
    assert_eq(res.result().result.error_code, 0)
    rig.close()
}

fn test_invalid_goals_are_rejected() -> void {
    let rig = _arm()
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    assert_false(_send(rig, client, _goal([_pt([0.5], 1.0)], ["joint1"])).accepted)
    assert_false(_send(rig, client, _goal([_pt([0.5, 0.0], 1.0)], ["joint1", "elbow"])).accepted)
    assert_false(_send(rig, client, _goal([_pt([0.5, 0.0], 1.0), _pt([0.6, 0.0], 1.0)])).accepted)
    assert_false(_send(rig, client, _goal([_pt([0.5, 0.0], 1.0, [0.1, 0.0])])).accepted)
    assert_false(_send(rig, client, _goal([])).accepted)
    assert_false(_send(rig, client, _goal([_pt([0.5, 0.0, 1.0], 1.0)])).accepted)
    rig.close()
}

fn test_partial_goal_preemption_and_cancel() -> void {
    let rig = _arm({"allow_partial_joints_goal": true})
    let client = ActionClient(rig.probe, FollowJointTrajectory, "/arm/follow_joint_trajectory")
    let first = _send(rig, client, _goal([_pt([1.0], 1.0)], ["joint1"]))
    let first_res = first.get_result_async()
    rig.run(20)
    let second = _send(rig, client, _goal([_pt([-0.3, 0.2], 1.0)], ["joint2", "joint1"]))
    rig.run(1)
    rig.settle(40)
    assert_true(first_res.done())
    assert_eq(first_res.result().status, 6)
    assert_eq(first_res.result().result.error_code, FollowJointTrajectory.Result.INVALID_GOAL)
    assert_eq(
        first_res.result().result.error_string,
        "Current goal preempted by new incoming action."
    )
    rig.run(30)
    let second_res = second.get_result_async()
    second.cancel_goal_async()
    rig.settle(40)
    rig.run(2)
    rig.settle(40)
    assert_true(second_res.done())
    assert_eq(second_res.result().status, 5)
    let held = rig.state("joint1/position")
    rig.run(20)
    assert_near(rig.state("joint1/position"), held)
    rig.close()
}

fn test_topic_trajectory_and_deactivation() -> void {
    let rig = _arm()
    let p = rig.probe.publisher(JointTrajectory, "/arm/joint_trajectory")
    let t = JointTrajectory()
    t.joint_names = ["joint2", "joint1"]
    t.points = [_pt([0.0, -1.0], 1.0)]
    p.publish(t)
    rig.settle()
    rig.run(110)
    assert_near(rig.state("joint1/position"), -1.0)
    assert_near(rig.state("joint2/position"), 0.0)
    assert_true(rig.cm.switch_controller([], ["arm"], STRICT)[0])
    rig.close()
}
