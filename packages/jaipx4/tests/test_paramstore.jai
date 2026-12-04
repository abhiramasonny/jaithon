#: The parameter store against PX4: the SITL x500 set (1006 used parameters, alphabetical used index), int32 and
#: float32 storage, change tracking, and PX4's `param_hash_check` (CRC-32 over name and value bytes).
from std.test import assert_eq, assert_true, assert_false, assert_throws
from std.linalg import round32
from jaipx4.paramstore import ParamStore, crc32part

fn test_sitl_x500_set_and_values() -> void {
    let p = ParamStore()
    assert_eq(p.count(), 1006)
    assert_eq(p.get("MPC_THR_HOVER"), round32(0.6))
    assert_eq(p.get_int("SYS_AUTOSTART"), 4001)
    assert_eq(p.get_int("NAV_DLL_ACT"), 2)
    assert_eq(p.get("MIS_TAKEOFF_ALT"), 2.5)
    assert_eq(p.get_int("IMU_INTEG_RATE"), 250)
    assert_eq(p.get_int("CA_ROTOR_COUNT"), 4)
    assert_eq(p.get("CA_ROTOR2_KM"), round32(-0.05))
    assert_eq(p.get_int("COM_FLTMODE_BOOT"), 4)
}

fn test_indices_are_alphabetical() -> void {
    let p = ParamStore()
    for i in 1..p.count() { assert_true(p.names[i - 1] < p.names[i], p.names[i]) }
    assert_eq(p.find(p.names[17]), 17)
    assert_eq(p.find("NOT_A_PARAM"), -1)
}

fn test_set_rounds_and_tracks_changes() -> void {
    let p = ParamStore()
    let v0 = p.version
    assert_false(p.set("MPC_XY_CRUISE", 5.0))
    assert_eq(p.version, v0)
    assert_true(p.set("MPC_XY_CRUISE", 0.1))
    assert_eq(p.get("MPC_XY_CRUISE"), round32(0.1))
    assert_eq(p.version, v0 + 1)
    assert_true(p.set("NAV_DLL_ACT", 1.7))
    assert_eq(p.get("NAV_DLL_ACT"), 1.0)
    assert_throws(KeyError, || p.set("NO_SUCH", 1.0))
    p.reset_all()
    assert_eq(p.get("MPC_XY_CRUISE"), 5.0)
    assert_eq(p.get_int("NAV_DLL_ACT"), 2)
}

fn test_crc32_matches_the_standard_check_value() -> void {
    let data = "123456789".to_bytes().to_list()
    assert_eq(crc32part(data, 0xFFFFFFFF) ^ 0xFFFFFFFF, 0xCBF43926)
}

fn test_hash_skips_volatile_and_follows_values() -> void {
    let p = ParamStore()
    let h0 = p.hash()
    let _a = p.set("COM_FLIGHT_UUID", 7.0)
    assert_eq(p.hash(), h0)
    let _b = p.set("MPC_XY_CRUISE", 6.0)
    assert_true(p.hash() != h0)
    let _c = p.set("MPC_XY_CRUISE", 5.0)
    assert_eq(p.hash(), h0)
}
