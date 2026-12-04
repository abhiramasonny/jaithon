#: MAVLink framing against frames packed by pymavlink 2.4.50 (common dialect), byte for byte.
import jaizebo.mavlink as mav
from jaizebo.mavlink import Message
from std.test import assert_eq, assert_near, assert_true

fn _hex(text: str) -> bytes { return __prim__.bytes_from_hex(text) }

let HEARTBEAT_GCS = "fd0900000701010000000000000006080000032851"
let SENSOR = "fd3e00000801016b0000a00f000000000000cdcccc3dcdcc4cbecdcc1cc16f12833a6f12033ba69b44bbcdcc4c3e0ad7233cf628dc3e00507d44000000000000000000007041ff1b1147"
let GPS = "fd24000009010171000040e20100000000003e5b401c850a1805237307005a00b200ffff0c00fbff0300ffff030ae5ae"
let STATE = "fd4000000a0101730000401f000000000000f404353f0000000000000000f404353f0ad7233c0ad7a3bc8fc2f53c3e5b401c850a1805237307000100feff0300000000000a00ecffe8039be3"
let ACTUATORS = "fd5100000b01015d0000e02e00000000000001000000000000000000003f0000803e0000403f0000803f000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000813e34"
let ARM = "fd2000000c01014c00000000803f00000000000000000000000000000000000000000000000090010101c097"
let ATTITUDE_TARGET = "fd27000003ffbe520000393000009e067f3fb07eb23d000000000000000000000000000000000000000048e13a3f01010755c8"
let VELOCITY_TARGET = "fd35000004ffbe540000393000000000000000000000000000000000a04000000000000000000000000000000000000000000000003f00000000c70d0101012232"

fn test_crc_check_value() -> void {
    assert_eq(mav.crc_x25(bytes("123456789")), 0x6F91)
}

fn test_heartbeat_matches_pymavlink() -> void {
    assert_eq(mav.encode(mav.HEARTBEAT, [0, 6, 8, 0, 0, 3], 7).hex(), HEARTBEAT_GCS)
}

fn test_hil_sensor_matches_pymavlink() -> void {
    let values: list[any] = [
        4000,
        0.1,
        -0.2,
        -9.8,
        0.001,
        0.002,
        -0.003,
        0.2,
        0.01,
        0.43,
        1013.25,
        0.0,
        0.0,
        15.0,
        0x1BFF,
        0,
    ]
    assert_eq(mav.encode(mav.HIL_SENSOR, values, 8).hex(), SENSOR)
}

fn test_hil_gps_matches_pymavlink() -> void {
    let values: list[any] = [
        123456,
        473979710,
        85461637,
        488227,
        90,
        178,
        65535,
        12,
        -5,
        3,
        65535,
        3,
        10,
        0,
        0,
    ]
    assert_eq(mav.encode(mav.HIL_GPS, values, 9).hex(), GPS)
}

fn test_hil_state_quaternion_matches_pymavlink() -> void {
    let q: list[any] = [0.7071068, 0.0, 0.0, 0.7071068]
    let values: list[any] = [
        8000,
        q,
        0.01,
        -0.02,
        0.03,
        473979710,
        85461637,
        488227,
        1,
        -2,
        3,
        0,
        0,
        10,
        -20,
        1000,
    ]
    assert_eq(mav.encode(mav.HIL_STATE_QUATERNION, values, 10).hex(), STATE)
}

fn test_command_long_matches_pymavlink() -> void {
    let values: list[any] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400, 1, 1, 0]
    assert_eq(mav.encode(mav.COMMAND_LONG, values, 12).hex(), ARM)
}

fn test_set_attitude_target_matches_pymavlink() -> void {
    let q: list[float] = [0.9961947, 0.0871557, 0.0, 0.0]
    let values: list[any] = [12345, q, 0.0, 0.0, 0.0, 0.73, 1, 1, 7]
    assert_eq(mav.encode(mav.SET_ATTITUDE_TARGET, values, 3, 255, 190).hex(), ATTITUDE_TARGET)
}

fn test_set_position_target_local_ned_matches_pymavlink() -> void {
    let values: list[any] = [
        12345,
        0.0,
        0.0,
        0.0,
        5.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        0b0000110111000111,
        1,
        1,
        1,
    ]
    assert_eq(
        mav.encode(mav.SET_POSITION_TARGET_LOCAL_NED, values, 4, 255, 190).hex(),
        VELOCITY_TARGET
    )
}

fn test_parser_decodes_a_split_stream() -> void {
    let stream = _hex(ACTUATORS).concat(_hex(HEARTBEAT_GCS)).concat(_hex(SENSOR))
    let p = mav.Parser()
    var got: list[Message] = []
    for chunk in [stream.slice(0, 5), stream.slice(5, 90), stream.slice(90, stream.len())] {
        for m in p.feed(chunk) { got.push(m) }
    }
    assert_eq(got.len(), 3)
    assert_eq(got[0].msgid, mav.HIL_ACTUATOR_CONTROLS)
    assert_eq(got[0].get("time_usec"), 12000)
    assert_eq(got[0].get("mode"), 129)
    assert_eq(got[0].get("flags"), 1)
    let controls: list[float] = got[0].get("controls")
    assert_eq(controls[0:4], [0.5, 0.25, 0.75, 1.0])
    assert_eq(got[1].get("type"), 6)
    assert_eq(got[2].seq, 8)
    assert_eq(got[2].get("fields_updated"), 0x1BFF)
    assert_eq(got[2].get("id"), 0)
    assert_near(got[2].get("zacc"), -9.8, 1e-6)
}

fn test_parser_drops_a_corrupt_frame_and_resyncs() -> void {
    var bad = _hex(ARM)
    bad = bad.slice(0, 20).concat(bytes([bad[20] ^ 0x55])).concat(bad.slice(21, bad.len()))
    let p = mav.Parser()
    let got = p.feed(bad.concat(_hex(HEARTBEAT_GCS)))
    assert_eq(got.len(), 1)
    assert_eq(got[0].msgid, mav.HEARTBEAT)
    assert_true(p.bad_crc >= 1)
}

fn test_round_trip_of_every_spec() -> void {
    let msgs = [
        mav.HIL_ACTUATOR_CONTROLS,
        mav.COMMAND_ACK,
        mav.MISSION_ITEM_INT,
        mav.GLOBAL_POSITION_INT,
    ]
    let p = mav.Parser()
    for id in msgs {
        let spec = mav.SPECS[id]
        let zero = mav.unpack_payload(id, bytes([0] * spec.size))
        let values: list[any] = [zero[name] for name in spec.fields]
        let got = p.feed(mav.encode(id, values, 3, 2, 3))
        assert_eq(got.len(), 1)
        assert_eq(got[0].msgid, id)
        assert_eq(got[0].sysid, 2)
        assert_eq(got[0].compid, 3)
        assert_eq(got[0].values, zero)
    }
}
