#: jaiROS interfaces: ROS 2 message, service and action types as Jaithon classes.
#:
#: The IDL compiler (`jairos.idl`) reads `.msg`, `.srv`, `.action` and `.idl` files and writes the
#: modules under `jairos.msg`, one per ROS 2 package. Each message class has typed fields with the
#: ROS defaults, constants, a keyword constructor, `==`, a repr, `to_cdr`/`from_cdr` (byte-identical
#: to ROS 2 Jazzy's CDR) and `to_native`/`from_native` (the compact native encoding), and carries its
#: `TYPE_NAME` and RIHS01 `TYPE_HASH`.
#:
#: ```
#: from jairos.msg.geometry_msgs import Twist, Vector3
#: let wire = Twist(Vector3(1.0, 0.0, 0.0), Vector3()).to_cdr()
#: Twist.from_cdr(wire).linear.x     # 1.0
#: ```
from .registry import register, lookup, names
from .typedesc import DescField, DescType, FullDescription, describe, type_hash
from .typesupport import ServiceType, ActionType
from .idl.model import IdlError, InterfaceSet
from .idl.msg import parse_msg, parse_srv, parse_action, load_interfaces
from .idl.idl import parse_idl

export { register, lookup, names }
export { DescField, DescType, FullDescription, describe, type_hash }
export { ServiceType, ActionType }
export { IdlError, InterfaceSet }
export { parse_msg, parse_srv, parse_action, load_interfaces, parse_idl }

#: Serialize `message` as `"cdr"` or `"native"`.
pub fn serialize(message: any, encoding: str = "cdr") -> bytes {
    if encoding == "cdr" { return message.to_cdr() }
    if encoding == "native" { return message.to_native() }
    throw ValueError(f"unknown encoding {encoding}; use \"cdr\" or \"native\"")
}

#: Read a `cls` message from `data` written in `encoding`.
pub fn deserialize(cls: any, data: bytes, encoding: str = "cdr") -> any {
    if encoding == "cdr" { return cls.from_cdr(data) }
    if encoding == "native" { return cls.from_native(data) }
    throw ValueError(f"unknown encoding {encoding}; use \"cdr\" or \"native\"")
}

#: The package version, which `jaithon.package.json` also carries.
pub let VERSION = "0.1.0"
