#: bondcpp's Bond: two processes publish bond/Status heartbeats on a shared topic and each notices when the other
#: is gone. The BondSM state machine (WaitingForSister, Alive, AwaitSisterDeath, Dead) and its timers as upstream.
from jairos import Node, QoS, Timer, Clock, ClockType
from jairos.action import new_goal_uuid
from jainav2.msg.bond import Status, Constants

pub enum BondState { WaitingForSister, Alive, AwaitSisterDeath, Dead }

fn _uuid_text() -> str {
    let b: list[int] = __prim__.bytes_to_list(new_goal_uuid().uuid)
    let h = b.map(|v| f"{v:02x}")
    let s = "".join(h)
    return f"{s[0:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:32]}"
}

pub class Bond {
    pub let node: Node
    pub let topic: str
    pub let id: str
    pub let instance_id: str
    pub var state: BondState
    pub var sister_instance_id: str
    pub var started: bool
    pub var connect_timeout: float
    pub var disconnect_timeout: float
    pub var heartbeat_timeout: float
    pub var heartbeat_period: float
    pub var dead_publish_period: float
    pub var disable_heartbeat_timeout: bool
    pub var on_broken: any
    pub var on_formed: any
    var _sister_died_first: bool
    var _pending: list[any]
    var _pub: any
    var _sub: any
    var _connect: Timer?
    var _disconnect: Timer?
    var _heartbeat: Timer?
    var _publishing: Timer?
    var _deadpublishing: Timer?

    #: A bond named `id` on `topic` for `node`; `on_broken`/`on_formed` run from the executor.
    pub fn init(
        self,
        topic: str,
        id: str,
        node: Node,
        on_broken: any = null,
        on_formed: any = null
    ) {
        self.node = node
        self.topic = topic
        self.id = id
        self.instance_id = _uuid_text()
        self.state = BondState.WaitingForSister
        self.sister_instance_id = ""
        self.started = false
        self.connect_timeout = Constants.DEFAULT_CONNECT_TIMEOUT
        self.disconnect_timeout = Constants.DEFAULT_DISCONNECT_TIMEOUT
        self.heartbeat_timeout = Constants.DEFAULT_HEARTBEAT_TIMEOUT
        self.heartbeat_period = Constants.DEFAULT_HEARTBEAT_PERIOD
        self.dead_publish_period = Constants.DEAD_PUBLISH_PERIOD
        self.on_broken = on_broken
        self.on_formed = on_formed
        self._sister_died_first = false
        self._pending = []
        self._sub = null
        self._connect = null
        self._disconnect = null
        self._heartbeat = null
        self._publishing = null
        self._deadpublishing = null
        let p = Constants.DISABLE_HEARTBEAT_TIMEOUT_PARAM
        if not node.has_parameter(p) { node.declare_parameter(p, false) }
        self.disable_heartbeat_timeout = node.get_parameter(p).value
        self._pub = node.publisher(Status, topic, qos: QoS(5))
    }

    fn _settable(self) -> bool {
        if self.started {
            self.node.get_logger().error("Cannot set timeouts after calling start()")
            return false
        }
        return true
    }

    pub fn set_connect_timeout(self, d: float) -> void {
        if self._settable() { self.connect_timeout = d }
    }

    pub fn set_disconnect_timeout(self, d: float) -> void {
        if self._settable() { self.disconnect_timeout = d }
    }

    pub fn set_heartbeat_timeout(self, d: float) -> void {
        if self._settable() { self.heartbeat_timeout = d }
    }

    pub fn set_heartbeat_period(self, d: float) -> void {
        if self._settable() { self.heartbeat_period = d }
    }

    pub fn set_dead_publish_period(self, d: float) -> void {
        if self._settable() { self.dead_publish_period = d }
    }

    fn _wall(self, period: float, cb: any) -> Timer {
        return self.node.create_wall_timer(period, cb)
    }

    fn _cancel(self, t: Timer?) -> void {
        if t is not null { t.cancel() }
    }

    #: Subscribe, start publishing heartbeats and the connect/disconnect timers.
    pub fn start(self) -> void {
        if not self.started {
            self._sub = self.node.subscribe(
                Status,
                self.topic,
                |m| self.on_status(m),
                qos: QoS(100)
            )
        } else {
            self.node.get_logger().warn("start() already started skipping subscription recreation")
        }
        self._connect = self._wall(self.connect_timeout, || self.on_connect_timeout())
        self._publishing = self._wall(self.heartbeat_period, || self.do_publishing())
        self.started = true
    }

    pub fn on_connect_timeout(self) -> void {
        self._cancel(self._connect)
        if not self.started { return }
        if self.state == BondState.WaitingForSister { self._death() }
        self.flush()
    }

    pub fn on_heartbeat_timeout(self) -> void {
        if not self.started or self.disable_heartbeat_timeout { return }
        if self.state == BondState.Alive { self._death() }
        self.flush()
    }

    pub fn on_disconnect_timeout(self) -> void {
        self._cancel(self._disconnect)
        if not self.started { return }
        if self.state == BondState.AwaitSisterDeath { self._death() }
        self.flush()
    }

    fn _connected(self) -> void {
        self._cancel(self._connect)
        if self.on_formed is not null { self._pending.push(self.on_formed) }
    }

    fn _death(self) -> void {
        self._cancel(self._heartbeat)
        self._cancel(self._disconnect)
        if self.on_broken is not null { self._pending.push(self.on_broken) }
        self.state = BondState.Dead
    }

    fn _heartbeat_reset(self) -> void {
        let hb = self._heartbeat
        if hb is not null {
            hb.reset()
            return
        }
        self._heartbeat = self._wall(self.heartbeat_timeout, || self.on_heartbeat_timeout())
    }

    pub fn on_status(self, msg: Status) -> void {
        if not self.started { return }
        if msg.id == self.id and msg.instance_id != self.instance_id {
            if self.sister_instance_id == "" { self.sister_instance_id = msg.instance_id }
            if msg.active {
                if self.state == BondState.WaitingForSister {
                    self._connected()
                    self.state = BondState.Alive
                } elif self.state == BondState.Alive {
                    self._heartbeat_reset()
                }
            } else {
                if self.state == BondState.WaitingForSister {
                    self._connected()
                    self._death()
                } elif self.state == BondState.Alive {
                    self._sister_died_first = true
                    self._death()
                } elif self.state == BondState.AwaitSisterDeath {
                    self._death()
                }
                if self._sister_died_first { self.publish_status(false) }
            }
        }
        self.flush()
    }

    pub fn do_publishing(self) -> void {
        if self.state == BondState.WaitingForSister or self.state == BondState.Alive {
            self.publish_status(true)
        } elif self.state == BondState.AwaitSisterDeath {
            self.publish_status(false)
        } else {
            self._cancel(self._publishing)
            self._cancel(self._deadpublishing)
        }
    }

    pub fn publish_status(self, active: bool) -> void {
        if self._pub.get_subscription_count() < 1 { return }
        let m = Status()
        m.header.stamp = Clock(ClockType.STEADY_TIME, self.node.context.domain.time).now().to_msg()
        m.id = self.id
        m.instance_id = self.instance_id
        m.active = active
        m.heartbeat_timeout = self.heartbeat_timeout
        m.heartbeat_period = self.heartbeat_period
        self._pub.publish(m)
    }

    #: Break the bond: Alive goes to AwaitSisterDeath (publishing inactive), WaitingForSister to Dead.
    pub fn break_bond(self) -> void {
        if self.state != BondState.Dead {
            if self.state == BondState.WaitingForSister {
                self._death()
            } elif self.state == BondState.Alive {
                self._cancel(self._heartbeat)
                self._disconnect = self._wall(
                    self.disconnect_timeout,
                    || self.on_disconnect_timeout()
                )
                self._deadpublishing = self._wall(self.dead_publish_period, || self.do_publishing())
                self.state = BondState.AwaitSisterDeath
            }
            self.publish_status(false)
        }
        self.flush()
    }

    pub fn flush(self) -> void {
        let cbs = self._pending
        self._pending = []
        for cb in cbs { cb() }
    }

    pub fn is_broken(self) -> bool { return self.state == BondState.Dead }

    pub fn is_formed(self) -> bool { return self.state != BondState.WaitingForSister }

    #: Stop every timer and the subscription (rclcpp's destructor after `breakBond`).
    pub fn destroy(self) -> void {
        if self.started { self.break_bond() }
        self._cancel(self._publishing)
        self._cancel(self._deadpublishing)
        self._cancel(self._connect)
        self._cancel(self._heartbeat)
        self._cancel(self._disconnect)
    }
}
