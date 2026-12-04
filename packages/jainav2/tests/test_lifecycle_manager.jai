#: lifecycle_manager: autostart brings managed nodes up in order with bonds, manage_nodes pauses, resumes,
#: resets and shuts down, is_active reports, and a dead bond resets the managed nodes.
from jairos import Context, Node, SingleThreadedExecutor, Future
from jairos.testing import claim_test_domain
from jairos.msg.std_srvs import Trigger
from jairos.msg.geometry_msgs import TransformStamped
from jainav2.msg.nav2_msgs import ManageLifecycleNodes
from jainav2.map_server.nodes import MapServer, MapSaver
from jainav2.lifecycle_manager.lifecycle_manager import LifecycleManager, NodeState
from std.test import assert_eq, assert_true

let DOMAIN: int = claim_test_domain()

fn _spin_for(ex: SingleThreadedExecutor, node: Node, seconds: float) -> void {
    let f = Future()
    let t = node.create_wall_timer(seconds, || if not f.done() { f.set_result(true) })
    ex.spin_until_future_complete(f, seconds + 30.0)
    node.destroy_timer(t)
}

fn _until(ex: SingleThreadedExecutor, cond: any, limit: float = 30.0) -> void {
    var waited = 0.0
    while not cond() and waited < limit {
        ex.spin_once(0.05)
        waited += 0.05
    }
    assert_true(cond(), "condition not reached")
}

fn test_lifecycle_manager_startup_pause_resume_shutdown() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let ms = MapServer(
        context: ctx,
        parameter_overrides: {"yaml_filename": "packages/jainav2/share/nav2_bringup/maps/tb3_sandbox.yaml"}
    )
    let sv = MapSaver(context: ctx)
    let lm = LifecycleManager(
        "lifecycle_manager_map",
        context: ctx,
        parameter_overrides: {"node_names": ["map_server", "map_saver"], "autostart": true}
    )
    let probe = Node("probe", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    for n in [ms, sv, lm, probe] { ex.add_node(n) }
    _until(ex, || lm.is_active())
    assert_eq(ms.get_current_state().id, 3)
    assert_eq(sv.get_current_state().id, 3)
    assert_true(lm.bond_map["map_server"].is_formed())
    let active = probe.client(Trigger, "lifecycle_manager_map/is_active")
    let r = active.call_async(Trigger.Request())
    ex.spin_until_future_complete(r, 30.0)
    assert_true(r.result().success)
    let manage = probe.client(ManageLifecycleNodes, "lifecycle_manager_map/manage_nodes")
    let p = manage.call_async(
        ManageLifecycleNodes.Request(command: ManageLifecycleNodes.Request.PAUSE)
    )
    ex.spin_until_future_complete(p, 30.0)
    assert_true(p.result().success)
    assert_eq(ms.get_current_state().id, 2)
    assert_true(lm.managed_nodes_state == NodeState.INACTIVE)
    let q = manage.call_async(
        ManageLifecycleNodes.Request(command: ManageLifecycleNodes.Request.RESUME)
    )
    ex.spin_until_future_complete(q, 30.0)
    assert_true(q.result().success)
    assert_eq(sv.get_current_state().id, 3)
    let s = manage.call_async(
        ManageLifecycleNodes.Request(command: ManageLifecycleNodes.Request.SHUTDOWN)
    )
    ex.spin_until_future_complete(s, 30.0)
    assert_true(s.result().success)
    assert_eq(ms.get_current_state().id, 4)
    assert_eq(sv.get_current_state().id, 4)
    ctx.shutdown()
}

fn test_dead_bond_resets_managed_nodes() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let ms = MapServer(
        context: ctx,
        parameter_overrides: {"yaml_filename": "packages/jainav2/share/nav2_bringup/maps/tb3_sandbox.yaml"}
    )
    let lm = LifecycleManager(
        "lifecycle_manager_bond",
        context: ctx,
        parameter_overrides: {
            "node_names": ["map_server"],
            "autostart": true,
            "bond_timeout": 2.0,
            "attempt_respawn_reconnection": false,
        }
    )
    let ex = SingleThreadedExecutor(ctx)
    for n in [ms, lm] { ex.add_node(n) }
    _until(ex, || lm.is_active())
    lm.bond_map["map_server"].disable_heartbeat_timeout = false
    ms.destroy_bond()
    _until(ex, || lm.managed_nodes_state == NodeState.UNCONFIGURED, 30.0)
    assert_eq(ms.get_current_state().id, 1)
    ctx.shutdown()
}
