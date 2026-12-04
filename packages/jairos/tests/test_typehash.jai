#: RIHS01 type hashes against the ones ROS 2 Jazzy's rosidl_generator_type_description wrote for the
#: same interfaces (tests/golden/hashes.json, one entry per type in the vendored packages).
from jairos.idl.msg import load_interfaces
from jairos.idl.desc import hashes, individual_descriptions, full_description
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true

let _GOLDEN = "packages/jairos/tests/golden/hashes.json"
let _INTERFACES = "packages/jairos/interfaces"

fn test_sha256_known_answers() -> void {
    assert_eq(__prim__.bytes_sha256("").hex(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert_eq(__prim__.bytes_sha256("abc").hex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    let long = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    assert_eq(__prim__.bytes_sha256(long).hex(), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
}

let _NOT_IN_ENV = ["control_msgs/", "controller_manager_msgs/"]

fn test_every_vendored_type_hash_matches_ros() -> void {
    let golden: dict[str, str] = parse(read_file(_GOLDEN))
    var ours: dict[str, str] = {}
    for (name, h) in hashes(load_interfaces(_INTERFACES)).items() {
        if not _NOT_IN_ENV.any(|p| name.starts_with(p)) { ours[name] = h }
    }
    assert_eq(ours.len(), golden.len())
    for name in sorted(golden.keys()) {
        assert_true(ours.has(name), f"missing {name}")
        assert_eq(ours[name], golden[name])
    }
}

fn test_canonical_json_form() -> void {
    let individual = individual_descriptions(load_interfaces(_INTERFACES))
    let text = full_description(individual, "builtin_interfaces/msg/Time").hash_json()
    assert_eq(
        text,
        "{\"type_description\": {\"type_name\": \"builtin_interfaces/msg/Time\", \"fields\": [{\"name\": \"sec\", \"type\": {\"type_id\": 6, \"capacity\": 0, \"string_capacity\": 0, \"nested_type_name\": \"\"}}, {\"name\": \"nanosec\", \"type\": {\"type_id\": 7, \"capacity\": 0, \"string_capacity\": 0, \"nested_type_name\": \"\"}}]}, \"referenced_type_descriptions\": []}"
    )
}
