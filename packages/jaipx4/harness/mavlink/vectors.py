# Writes tests/fixtures/mavlink_vectors.txt: MAVLink v2 frames pymavlink encodes for messages JaiPX4 sends and
# receives, as `NAME hex field=value ...` lines, so the Jaithon codec can be checked against them without Python.
# Run: MAVLINK20=1 uv run --with pymavlink python vectors.py <out.txt>
import os
import sys

os.environ["MAVLINK20"] = "1"
from pymavlink.dialects.v20 import development as m  # noqa: E402

CASES = [
    (
        "HEARTBEAT",
        dict(
            type=2,
            autopilot=12,
            base_mode=157,
            custom_mode=4 << 16 | 4 << 24,
            system_status=4,
            mavlink_version=3,
        ),
    ),
    (
        "SYS_STATUS",
        dict(
            onboard_control_sensors_present=0x1234,
            onboard_control_sensors_enabled=0x34,
            onboard_control_sensors_health=0x30,
            load=250,
            voltage_battery=16200,
            current_battery=-1,
            battery_remaining=97,
            drop_rate_comm=0,
            errors_comm=0,
            errors_count1=0,
            errors_count2=0,
            errors_count3=0,
            errors_count4=0,
        ),
    ),
    (
        "ATTITUDE",
        dict(
            time_boot_ms=123456,
            roll=0.1,
            pitch=-0.2,
            yaw=3.0,
            rollspeed=0.01,
            pitchspeed=0.0,
            yawspeed=-0.5,
        ),
    ),
    (
        "GLOBAL_POSITION_INT",
        dict(
            time_boot_ms=5000,
            lat=473979710,
            lon=85461637,
            alt=493000,
            relative_alt=5000,
            vx=-12,
            vy=300,
            vz=0,
            hdg=9000,
        ),
    ),
    (
        "PARAM_VALUE",
        dict(
            param_id=b"MPC_XY_CRUISE",
            param_value=5.0,
            param_type=9,
            param_count=1006,
            param_index=671,
        ),
    ),
    (
        "PARAM_SET",
        dict(
            target_system=1,
            target_component=1,
            param_id=b"NAV_DLL_ACT",
            param_value=0.0,
            param_type=6,
        ),
    ),
    (
        "MISSION_ITEM_INT",
        dict(
            target_system=1,
            target_component=1,
            seq=3,
            frame=6,
            command=16,
            current=0,
            autocontinue=1,
            param1=0.0,
            param2=1.0,
            param3=0.0,
            param4=float("nan"),
            x=473980610,
            y=85461637,
            z=5.0,
            mission_type=0,
        ),
    ),
    (
        "MISSION_COUNT",
        dict(target_system=1, target_component=1, count=5, mission_type=0),
    ),
    (
        "MISSION_ACK",
        dict(
            target_system=255, target_component=190, type=0, mission_type=0
        ),
    ),
    (
        "COMMAND_LONG",
        dict(
            target_system=1,
            target_component=1,
            command=400,
            confirmation=0,
            param1=1.0,
            param2=0.0,
            param3=0.0,
            param4=0.0,
            param5=0.0,
            param6=0.0,
            param7=0.0,
        ),
    ),
    (
        "COMMAND_ACK",
        dict(
            command=400,
            result=0,
            progress=0,
            result_param2=0,
            target_system=255,
            target_component=190,
        ),
    ),
    ("STATUSTEXT", dict(severity=6, text=b"Executing Mission", id=0, chunk_seq=0)),
    (
        "AUTOPILOT_VERSION",
        dict(
            capabilities=0xE4EF,
            flight_sw_version=0x010F0000,
            middleware_sw_version=0,
            os_sw_version=0,
            board_version=0,
            flight_custom_version=b"\x00" * 8,
            middleware_custom_version=b"\x00" * 8,
            os_custom_version=b"\x00" * 8,
            vendor_id=0,
            product_id=0,
            uid=1,
            uid2=b"\x00" * 18,
        ),
    ),
    ("EXTENDED_SYS_STATE", dict(vtol_state=0, landed_state=2)),
    (
        "HOME_POSITION",
        dict(
            latitude=473979710,
            longitude=85461637,
            altitude=488050,
            x=0.0,
            y=0.0,
            z=0.0,
            q=[1.0, 0.0, 0.0, 0.0],
            approach_x=0.0,
            approach_y=0.0,
            approach_z=0.0,
            time_usec=12345678,
        ),
    ),
    (
        "SET_POSITION_TARGET_LOCAL_NED",
        dict(
            time_boot_ms=1,
            target_system=1,
            target_component=1,
            coordinate_frame=1,
            type_mask=0xFF8,
            x=5.0,
            y=0.0,
            z=-5.0,
            vx=0.0,
            vy=0.0,
            vz=0.0,
            afx=0.0,
            afy=0.0,
            afz=0.0,
            yaw=0.0,
            yaw_rate=0.0,
        ),
    ),
]


def main():
    mav = m.MAVLink(None, srcSystem=1, srcComponent=1)
    lines = []
    for seq, (name, fields) in enumerate(CASES):
        mav.seq = seq
        cls = getattr(m, "MAVLink_" + name.lower() + "_message")
        msg = cls(**fields)
        frame = msg.pack(mav)
        mav.seq = seq
        parts = [name, str(seq), frame.hex()]
        lines.append(" ".join(parts))
    with open(sys.argv[1], "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} vectors")


main()
