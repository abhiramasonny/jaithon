#: tf2_ros for jaiROS: a `TransformListener` feeding a `BufferCore` from `/tf` and `/tf_static`, and the
#: `TransformBroadcaster` and `StaticTransformBroadcaster` that publish to them.
from jairos.msg.geometry_msgs import TransformStamped
from jairos.msg.tf2_msgs import TFMessage
from jairos.node import Node
from jairos.qos import Durability, QoS
from .buffer import BufferCore

#: tf2_ros's QoS for `/tf`: reliable, depth 100.
pub fn tf_qos() -> QoS { return QoS(100) }

#: tf2_ros's QoS for `/tf_static`: reliable, transient local, depth 1 (late joiners get the latched
#: message).
pub fn tf_static_qos() -> QoS { return QoS(1, durability: Durability.TRANSIENT_LOCAL) }

#: Subscribes `node` to `/tf` and `/tf_static` and stores every transform in `buffer`.
#:
#: ```
#: let buffer = BufferCore()
#: let listener = TransformListener(buffer, node)
#: ```
pub class TransformListener {
    pub let buffer: BufferCore
    pub var received: int
    pub var rejected: int

    #: Listen on `node`, filling `buffer`.
    pub fn init(self, buffer: BufferCore, node: Node) {
        self.buffer = buffer
        self.received = 0
        self.rejected = 0
        node.subscribe(TFMessage, "/tf", self.on_tf, qos: tf_qos())
        node.subscribe(
            TFMessage,
            "/tf_static",
            self.on_tf_static,
            qos: QoS(100, durability: Durability.TRANSIENT_LOCAL)
        )
    }

    #: Callback for `/tf`.
    pub fn on_tf(self, msg: TFMessage) -> void { self._take(msg, false) }

    #: Callback for `/tf_static`.
    pub fn on_tf_static(self, msg: TFMessage) -> void { self._take(msg, true) }

    fn _take(self, msg: TFMessage, is_static: bool) -> void {
        self.received += 1
        let ok = self.buffer.set_transforms(msg.transforms, if is_static {
            "tf_static"
        } else {
            "tf"
        }, is_static)
        self.rejected += msg.transforms.len() - ok
    }
}

#: Publishes transforms on `/tf`.
pub class TransformBroadcaster {
    let _pub: any

    #: A broadcaster on `node`.
    pub fn init(self, node: Node) { self._pub = node.publisher(TFMessage, "/tf", qos: tf_qos()) }

    #: Send one transform or a list of them.
    pub fn send_transform(self, transforms: any) -> void {
        if transforms is list {
            self._pub.publish(TFMessage(transforms))
        } else {
            self._pub.publish(TFMessage([transforms]))
        }
    }
}

#: Publishes transforms on `/tf_static`, latched; like tf2_ros it keeps every child frame it was given
#: and republishes the whole set, so late joiners get all of them.
pub class StaticTransformBroadcaster {
    pub var transforms: dict[str, TransformStamped]
    let _pub: any

    #: A static broadcaster on `node`.
    pub fn init(self, node: Node) {
        self.transforms = {}
        self._pub = node.publisher(TFMessage, "/tf_static", qos: tf_static_qos())
    }

    #: Add or replace transforms (one or a list) and republish the set.
    pub fn send_transform(self, transforms: any) -> void {
        let items: list[TransformStamped] = if transforms is list {
            transforms
        } else {
            [transforms]
        }
        for t in items { self.transforms[t.child_frame_id] = t }
        self._pub.publish(TFMessage([t for t in self.transforms.values()]))
    }
}
