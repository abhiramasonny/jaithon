#: Wheeled-vehicle systems ported from gz-sim: DiffDrive (twist to wheel velocities, wheel odometry on
#: `/model/<m>/odometry` and `/model/<m>/tf`).
from std.xml import Element
from jairos.tf2.math import Quaternion, Transform, Vector3
from .ecs import Ecm, UpdateInfo, NULL_ENTITY
from .system import System
from .sdf_world import child_text, child_float
from .gzmsgs import GzMsg
from .gzbus import GzNode, Publisher
from .gzconv import set_time, set_quat
from .gzmath import SpeedLimiter, DiffDriveOdometry, first_valid_topic
from .sys_physics import request_velocity_servo

#: Every element named `tag` under `el`, as text.
pub fn texts(el: Element?, tag: str) -> list[str] {
    if el is null { return [] }
    return el.find_all(tag).map(|c| c.text.strip())
}

#: True if `el` has a child `tag`.
pub fn has_child(el: Element?, tag: str) -> bool {
    if el is null { return false }
    return el.find(tag) is not null
}

#: Joints named `names` among the children of model `m` (missing ones skipped).
pub fn joints_by_name(ecm: Ecm, m: int, names: list[str]) -> list[int] {
    let out: list[int] = []
    for n in names {
        let j = ecm.child_by_name(m, n, ["Joint"])
        if j != NULL_ENTITY { out.push(j) }
    }
    return out
}

#: The canonical link of model `m`, or `NULL_ENTITY`.
pub fn canonical_link(ecm: Ecm, m: int) -> int {
    for l in ecm.children_with(m, "Link") {
        if ecm.has(l, "CanonicalLink") { return l }
    }
    return NULL_ENTITY
}

fn _limiter(lim: SpeedLimiter, el: Element?, kind: str) -> void {
    for (field, generic, specific) in [
        ("min_velocity", "min_velocity", f"min_{kind}_velocity"),
        ("max_velocity", "max_velocity", f"max_{kind}_velocity"),
        ("min_acceleration", "min_acceleration", f"min_{kind}_acceleration"),
        ("max_acceleration", "max_acceleration", f"max_{kind}_acceleration"),
        ("min_jerk", "min_jerk", f"min_{kind}_jerk"),
        ("max_jerk", "max_jerk", f"max_{kind}_jerk"),
    ] {
        for tag in [generic, specific] {
            if has_child(el, tag) {
                let v = child_float(el, tag, 0.0)
                if field == "min_velocity" { lim.min_velocity = v }
                if field == "max_velocity" { lim.max_velocity = v }
                if field == "min_acceleration" { lim.min_acceleration = v }
                if field == "max_acceleration" { lim.max_acceleration = v }
                if field == "min_jerk" { lim.min_jerk = v }
                if field == "max_jerk" { lim.max_jerk = v }
            }
        }
    }
}

#: gz-sim's DiffDrive.
pub class DiffDrive extends System {
    pub var model: int
    pub var left_names: list[str]
    pub var right_names: list[str]
    pub var left: list[int]
    pub var right: list[int]
    pub var separation: float
    pub var radius: float
    pub var odom: DiffDriveOdometry
    pub var lin: SpeedLimiter
    pub var ang: SpeedLimiter
    pub var target_lin: float
    pub var target_ang: float
    pub var enabled: bool
    pub var left_speed: float
    pub var right_speed: float
    var _period_ns: int
    var _last_pub: int
    var _last0: (float, float)
    var _last1: (float, float)
    var _odom_pub: Publisher?
    var _tf_pub: Publisher?
    var _frame: str
    var _child_frame: str
    var _canon: int

    pub fn init(self) {
        super()
        self.model = NULL_ENTITY
        self.left_names = []
        self.right_names = []
        self.left = []
        self.right = []
        self.separation = 1.0
        self.radius = 0.2
        self.odom = DiffDriveOdometry()
        self.lin = SpeedLimiter()
        self.ang = SpeedLimiter()
        self.target_lin = 0.0
        self.target_ang = 0.0
        self.enabled = true
        self.left_speed = 0.0
        self.right_speed = 0.0
        self._period_ns = 20000000
        self._last_pub = 0
        self._last0 = (0.0, 0.0)
        self._last1 = (0.0, 0.0)
        self._odom_pub = null
        self._tf_pub = null
        self._frame = ""
        self._child_frame = ""
        self._canon = NULL_ENTITY
    }

    pub fn phases(self) -> list[str] { return ["pre", "post"] }

    pub fn configure(self, entity: int, sdf: Element?, ecm: Ecm, server: any) -> void {
        self.model = entity
        if not ecm.has(entity, "Model") { return }
        self._canon = canonical_link(ecm, entity)
        self.left_names = texts(sdf, "left_joint")
        self.right_names = texts(sdf, "right_joint")
        self.separation = child_float(sdf, "wheel_separation", self.separation)
        self.radius = child_float(sdf, "wheel_radius", self.radius)
        _limiter(self.lin, sdf, "linear")
        _limiter(self.ang, sdf, "angular")
        let freq = child_float(sdf, "odom_publish_frequency", 50.0)
        if freq > 0.0 { self._period_ns = int(1e9 / freq) }
        self.odom.set_wheel_params(self.separation, self.radius, self.radius)
        let name: str = ecm.get(entity, "Name") ?? ""
        let node: GzNode = server.node
        let base = GzNode(node.bus)
        let topics: list[str] = []
        if has_child(sdf, "topic") { topics.push(child_text(sdf, "topic")) }
        topics.push("/model/" + name + "/cmd_vel")
        let _s = base.subscribe(first_valid_topic(topics), |m| self._on_cmd(m), "gz.msgs.Twist")
        let _e = base.subscribe(
            first_valid_topic(["/model/" + name + "/enable"]),
            |m| self._on_enable(m),
            "gz.msgs.Boolean"
        )
        let odom_topics: list[str] = []
        if has_child(sdf, "odom_topic") { odom_topics.push(child_text(sdf, "odom_topic")) }
        odom_topics.push("/model/" + name + "/odometry")
        self._odom_pub = base.advertise(first_valid_topic(odom_topics), "gz.msgs.Odometry")
        let tf = if has_child(sdf, "tf_topic") {
            child_text(sdf, "tf_topic")
        } else {
            "/model/" + name + "/tf"
        }
        self._tf_pub = base.advertise(tf, "gz.msgs.Pose_V")
        self._frame = child_text(sdf, "frame_id", "")
        self._child_frame = child_text(sdf, "child_frame_id", "")
        for j in joints_by_name(ecm, entity, self.left_names + self.right_names) {
            request_velocity_servo(ecm, j)
        }
    }

    fn _on_cmd(self, m: GzMsg) -> void {
        if not self.enabled { return }
        self.target_lin = m.get("linear").get("x")
        self.target_ang = m.get("angular").get("z")
    }

    fn _on_enable(self, m: GzMsg) -> void {
        self.enabled = m.get("data") == true
        if not self.enabled {
            self.target_lin = 0.0
            self.target_ang = 0.0
        }
    }

    pub fn pre_update(self, info: UpdateInfo, ecm: Ecm) -> void {
        if self.left.len() == 0 or self.right.len() == 0 {
            self.left = joints_by_name(ecm, self.model, self.left_names)
            self.right = joints_by_name(ecm, self.model, self.right_names)
        }
        if self.left.len() == 0 or self.right.len() == 0 { return }
        if info.paused { return }
        for j in self.left {
            if ecm.exists(j) { ecm.set(j, "JointVelocityCmd", [self.left_speed]) }
        }
        for j in self.right {
            if ecm.exists(j) { ecm.set(j, "JointVelocityCmd", [self.right_speed]) }
        }
        if not ecm.has(self.left[0], "JointPosition") {
            ecm.set(self.left[0], "JointPosition", [0.0])
        }
        if not ecm.has(self.right[0], "JointPosition") {
            ecm.set(self.right[0], "JointPosition", [0.0])
        }
    }

    pub fn post_update(self, info: UpdateInfo, ecm: Ecm) -> void {
        if info.paused { return }
        var lv = self.target_lin
        var av = self.target_ang
        lv = self.lin.limit(lv, self._last0[0], self._last1[0], info.dt)
        av = self.ang.limit(av, self._last0[1], self._last1[1], info.dt)
        self._last1 = self._last0
        self._last0 = (lv, av)
        self.right_speed = (lv + av * self.separation / 2.0) / self.radius
        self.left_speed = (lv - av * self.separation / 2.0) / self.radius
        self._update_odometry(info, ecm)
    }

    fn _update_odometry(self, info: UpdateInfo, ecm: Ecm) -> void {
        if not self.odom.initialized {
            self.odom.start(info.sim_time)
            return
        }
        if self.left.len() == 0 or self.right.len() == 0 { return }
        let lp: list[float] = ecm.get(self.left[0], "JointPosition") ?? []
        let rp: list[float] = ecm.get(self.right[0], "JointPosition") ?? []
        if lp.len() == 0 or rp.len() == 0 { return }
        let _u = self.odom.update(lp[0], rp[0], info.sim_time)
        let diff = info.sim_ns - self._last_pub
        if diff > 0 and diff < self._period_ns { return }
        self._last_pub = info.sim_ns
        let name: str = ecm.get(self.model, "Name") ?? ""
        let msg = GzMsg("gz.msgs.Odometry")
        let pose = msg.msg("pose")
        let _x = pose.msg("position").set("x", self.odom.x)
        let _y = pose.msg("position").set("y", self.odom.y)
        let _q = set_quat(pose.msg("orientation"), Quaternion.from_rpy(0.0, 0.0, self.odom.heading))
        let _l = msg.msg("twist").msg("linear").set("x", self.odom.linear_vel)
        let _a = msg.msg("twist").msg("angular").set("z", self.odom.angular_vel)
        let h = msg.msg("header")
        let _t = set_time(h.msg("stamp"), info.sim_time)
        let f = h.add("data")
        let _k = f.set("key", "frame_id")
        let _v = f.add("value", if self._frame == "" { name + "/odom" } else { self._frame })
        if self._child_frame != "" or self._canon != NULL_ENTITY {
            let c = h.add("data")
            let _ck = c.set("key", "child_frame_id")
            let link: str = ecm.get(self._canon, "Name") ?? ""
            let _cv = c.add("value", if self._child_frame == "" {
                name + "/" + link
            } else {
                self._child_frame
            })
        }
        let tf = GzMsg("gz.msgs.Pose_V")
        let tp = tf.add("pose")
        let _th = tp.set("header", h)
        let _tpp = tp.set("position", pose.get("position"))
        let _tpo = tp.set("orientation", pose.get("orientation"))
        if self._odom_pub is not null {
            let _o = (self._odom_pub ?? (throw RuntimeError("unreachable"))).publish(msg)
        }
        if self._tf_pub is not null {
            let _o = (self._tf_pub ?? (throw RuntimeError("unreachable"))).publish(tf)
        }
    }
}
