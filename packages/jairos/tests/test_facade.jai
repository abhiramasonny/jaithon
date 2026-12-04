#: The public `jairos` module: serialize and deserialize, the registry, runtime type hashes and
#: descriptions, and the service and action descriptors.
import jairos
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.example_interfaces import AddTwoInts, Fibonacci
from jairos.msg.std_msgs import String
from jairos.msg import PACKAGES
from std.test import assert_eq, assert_true, assert_throws

fn test_serialize_and_deserialize_in_both_encodings() -> void {
    let twist = Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.5, 0.0, -1.0))
    for encoding in ["cdr", "native"] {
        let wire = jairos.serialize(twist, encoding)
        assert_eq(jairos.deserialize(Twist, wire, encoding), twist)
    }
    assert_eq(jairos.serialize(twist).len(), 52)
    assert_eq(jairos.serialize(twist, "native").len(), 48)
    assert_throws(ValueError, || jairos.serialize(twist, "json"))
}

fn test_runtime_hashes_match_the_embedded_ones() -> void {
    for name in jairos.names() {
        assert_eq(jairos.type_hash(name), jairos.lookup(name).TYPE_HASH, name)
    }
    assert_true(jairos.names().len() >= 352 and PACKAGES.len() == 28)
}

fn test_service_and_action_descriptors() -> void {
    let request = AddTwoInts.Request(a: 2, b: 3)
    assert_eq(AddTwoInts.Response.from_cdr(AddTwoInts.Response(sum: 5).to_cdr()).sum, 5)
    assert_eq(request.a + request.b, 5)
    assert_eq(AddTwoInts.TYPE_NAME, "example_interfaces/srv/AddTwoInts")
    assert_eq(
        Fibonacci.SendGoal.Request.TYPE_NAME,
        "example_interfaces/action/Fibonacci_SendGoal_Request"
    )
    assert_eq(Fibonacci.Goal(order: 4).order, 4)
}

fn test_constants_defaults_and_keyword_fields() -> void {
    assert_eq(String().data, "")
    let marker = jairos.lookup("visualization_msgs/msg/Marker")
    assert_eq(marker.ARROW, 0)
    assert_eq(marker().scale.x, 0.0)
    assert_eq(marker().type_, 0)
    assert_eq(jairos.lookup("geometry_msgs/msg/Quaternion")().w, 1.0)
}

fn test_describe_lists_referenced_types_sorted() -> void {
    let d = jairos.describe("geometry_msgs/msg/PoseStamped")
    assert_eq(
        d.referenced.map(|t| t.name),
        [
            "builtin_interfaces/msg/Time",
            "geometry_msgs/msg/Point",
            "geometry_msgs/msg/Pose",
            "geometry_msgs/msg/Quaternion",
            "std_msgs/msg/Header",
        ]
    )
}
