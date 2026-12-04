#: PX4's navigator mission item (navigation.h `mission_item_s`), its NAV_CMD and frame constants, and the MAVLink
#: mission manager's MISSION_ITEM_INT parsing and CRC-32 mission ids (mavlink_mission.cpp).
import std.math as math
import .ieee as ie
from .navgeo import radians, wrap_2pi
from .paramstore import crc32part
from .topics import MissionItem

pub const NAV_CMD_IDLE: int = 0
pub const NAV_CMD_WAYPOINT: int = 16
pub const NAV_CMD_LOITER_UNLIMITED: int = 17
pub const NAV_CMD_LOITER_TIME_LIMIT: int = 19
pub const NAV_CMD_RETURN_TO_LAUNCH: int = 20
pub const NAV_CMD_LAND: int = 21
pub const NAV_CMD_TAKEOFF: int = 22
pub const NAV_CMD_LOITER_TO_ALT: int = 31
pub const NAV_CMD_ROI: int = 80
pub const NAV_CMD_VTOL_TAKEOFF: int = 84
pub const NAV_CMD_VTOL_LAND: int = 85
pub const NAV_CMD_DELAY: int = 93
pub const NAV_CMD_CONDITION_DELAY: int = 112
pub const NAV_CMD_DO_SET_MODE: int = 176
pub const NAV_CMD_DO_JUMP: int = 177
pub const NAV_CMD_DO_CHANGE_SPEED: int = 178
pub const NAV_CMD_DO_SET_HOME: int = 179
pub const NAV_CMD_DO_SET_ACTUATOR: int = 187
pub const NAV_CMD_DO_LAND_START: int = 189
pub const NAV_CMD_DO_GO_AROUND: int = 191
pub const NAV_CMD_DO_REPOSITION: int = 192
pub const NAV_CMD_DO_SET_ROI_LOCATION: int = 195
pub const NAV_CMD_DO_SET_ROI_WPNEXT_OFFSET: int = 196
pub const NAV_CMD_DO_SET_ROI_NONE: int = 197
pub const NAV_CMD_DO_CONTROL_VIDEO: int = 200
pub const NAV_CMD_DO_SET_ROI: int = 201
pub const NAV_CMD_DO_DIGICAM_CONTROL: int = 203
pub const NAV_CMD_DO_MOUNT_CONFIGURE: int = 204
pub const NAV_CMD_DO_MOUNT_CONTROL: int = 205
pub const NAV_CMD_DO_SET_CAM_TRIGG_DIST: int = 206
pub const NAV_CMD_DO_GRIPPER: int = 211
pub const NAV_CMD_DO_AUTOTUNE_ENABLE: int = 212
pub const NAV_CMD_DO_SET_CAM_TRIGG_INTERVAL: int = 214
pub const NAV_CMD_DO_CHANGE_ALTITUDE: int = 186
pub const NAV_CMD_OBLIQUE_SURVEY: int = 260
pub const NAV_CMD_MISSION_START: int = 300
pub const NAV_CMD_COMPONENT_ARM_DISARM: int = 400
pub const NAV_CMD_SET_CAMERA_MODE: int = 530
pub const NAV_CMD_SET_CAMERA_ZOOM: int = 531
pub const NAV_CMD_SET_CAMERA_FOCUS: int = 532
pub const NAV_CMD_SET_CAMERA_SOURCE: int = 534
pub const NAV_CMD_DO_SET_MISSION_CURRENT: int = 224
pub const NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW: int = 1000
pub const NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE: int = 1001
pub const NAV_CMD_IMAGE_START_CAPTURE: int = 2000
pub const NAV_CMD_IMAGE_STOP_CAPTURE: int = 2001
pub const NAV_CMD_DO_TRIGGER_CONTROL: int = 2003
pub const NAV_CMD_VIDEO_START_CAPTURE: int = 2500
pub const NAV_CMD_VIDEO_STOP_CAPTURE: int = 2501
pub const NAV_CMD_DO_VTOL_TRANSITION: int = 3000
pub const NAV_CMD_CONDITION_GATE: int = 4501
pub const NAV_CMD_FENCE_RETURN_POINT: int = 5000
pub const NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION: int = 5001
pub const NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION: int = 5002
pub const NAV_CMD_FENCE_CIRCLE_INCLUSION: int = 5003
pub const NAV_CMD_FENCE_CIRCLE_EXCLUSION: int = 5004
pub const NAV_CMD_RALLY_POINT: int = 5100
pub const NAV_CMD_DO_WINCH: int = 42600
pub const NAV_CMD_INVALID: int = 65535

pub const NAV_FRAME_GLOBAL: int = 0
pub const NAV_FRAME_LOCAL_NED: int = 1
pub const NAV_FRAME_MISSION: int = 2
pub const NAV_FRAME_GLOBAL_RELATIVE_ALT: int = 3
pub const NAV_FRAME_GLOBAL_INT: int = 5
pub const NAV_FRAME_GLOBAL_RELATIVE_ALT_INT: int = 6

pub const ORIGIN_MAVLINK: int = 0
pub const ORIGIN_ONBOARD: int = 1

#: MAV_MISSION_RESULT codes `set_mission` returns.
pub const MAV_MISSION_ACCEPTED: int = 0
pub const MAV_MISSION_ERROR: int = 1
pub const MAV_MISSION_UNSUPPORTED_FRAME: int = 2
pub const MAV_MISSION_UNSUPPORTED: int = 3
pub const MAV_MISSION_INVALID_PARAM1: int = 6
pub const MAV_MISSION_INVALID_PARAM2: int = 7

const MAV_ROI_NONE: int = 0
const MAV_ROI_WPNEXT: int = 1
const MAV_ROI_WPINDEX: int = 2
const MAV_ROI_LOCATION: int = 3
const INT32_MAX: int = 2147483647
const INT32_MIN: int = -2147483648

#: `mission_item_s`. The C union aliases are kept: `time_inside` is params[0] (also `circle_radius` and
#: `land_abort_min_alt`), `acceptance_radius` params[1], `loiter_radius` params[2], `yaw` params[3], `p4`/`p5`
#: params[4..5], `altitude` params[6]; `do_jump_current_count` is also `vertex_count` and `land_precision`.
pub class NavItem {
    pub var lat: float
    pub var lon: float
    pub var time_inside: float
    pub var acceptance_radius: float
    pub var loiter_radius: float
    pub var yaw: float
    pub var p4: float
    pub var p5: float
    pub var altitude: float
    pub var nav_cmd: int
    pub var do_jump_mission_index: int
    pub var do_jump_repeat_count: int
    pub var do_jump_current_count: int
    pub var frame: int
    pub var origin: int
    pub var loiter_exit_xtrack: bool
    pub var force_heading: bool
    pub var altitude_is_relative: bool
    pub var autocontinue: bool
    pub var vtol_back_transition: bool

    pub fn init(self) {
        self.lat = 0.0
        self.lon = 0.0
        self.time_inside = 0.0
        self.acceptance_radius = 0.0
        self.loiter_radius = 0.0
        self.yaw = 0.0
        self.p4 = 0.0
        self.p5 = 0.0
        self.altitude = 0.0
        self.nav_cmd = 0
        self.do_jump_mission_index = 0
        self.do_jump_repeat_count = 0
        self.do_jump_current_count = 0
        self.frame = 0
        self.origin = 0
        self.loiter_exit_xtrack = false
        self.force_heading = false
        self.altitude_is_relative = false
        self.autocontinue = false
        self.vtol_back_transition = false
    }

    #: `params[i]`.
    pub fn param(self, i: int) -> float {
        if i == 0 { return self.time_inside }
        if i == 1 { return self.acceptance_radius }
        if i == 2 { return self.loiter_radius }
        if i == 3 { return self.yaw }
        if i == 4 { return self.p4 }
        if i == 5 { return self.p5 }
        return self.altitude
    }

    #: `params[i] = v`.
    pub fn set_param(self, i: int, v: float) -> void {
        if i == 0 {
            self.time_inside = v
        } elif i == 1 {
            self.acceptance_radius = v
        } elif i == 2 {
            self.loiter_radius = v
        } elif i == 3 {
            self.yaw = v
        } elif i == 4 {
            self.p4 = v
        } elif i == 5 {
            self.p5 = v
        } else {
            self.altitude = v
        }
    }

    pub fn copy(self) -> NavItem {
        let m = NavItem()
        m.lat = self.lat
        m.lon = self.lon
        m.time_inside = self.time_inside
        m.acceptance_radius = self.acceptance_radius
        m.loiter_radius = self.loiter_radius
        m.yaw = self.yaw
        m.p4 = self.p4
        m.p5 = self.p5
        m.altitude = self.altitude
        m.nav_cmd = self.nav_cmd
        m.do_jump_mission_index = self.do_jump_mission_index
        m.do_jump_repeat_count = self.do_jump_repeat_count
        m.do_jump_current_count = self.do_jump_current_count
        m.frame = self.frame
        m.origin = self.origin
        m.loiter_exit_xtrack = self.loiter_exit_xtrack
        m.force_heading = self.force_heading
        m.altitude_is_relative = self.altitude_is_relative
        m.autocontinue = self.autocontinue
        m.vtol_back_transition = self.vtol_back_transition
        return m
    }
}

#: mission_item_utils.h `mission_item_contains_position`.
pub fn item_contains_position(item: NavItem) -> bool {
    let c = item.nav_cmd
    return c == NAV_CMD_WAYPOINT or
        c == NAV_CMD_LOITER_UNLIMITED or
        c == NAV_CMD_LOITER_TIME_LIMIT or
        c == NAV_CMD_LAND or
        c == NAV_CMD_TAKEOFF or
        c == NAV_CMD_LOITER_TO_ALT or
        c == NAV_CMD_VTOL_TAKEOFF or
        c == NAV_CMD_VTOL_LAND
}

fn _is_global(frame: int) -> bool {
    return frame == NAV_FRAME_GLOBAL or
        frame == NAV_FRAME_GLOBAL_RELATIVE_ALT or
        frame == NAV_FRAME_GLOBAL_INT or
        frame == NAV_FRAME_GLOBAL_RELATIVE_ALT_INT
}

fn _int_param_is_unset(v: int) -> bool { return v == INT32_MAX or v == INT32_MIN }

fn _yaw_deg(p4: float) -> float { return wrap_2pi(radians(p4)) }

fn _u16(v: float) -> int {
    if not ie.finite(v) or ie.lt(v, 0.0) { return 0 }
    return int(v) & 0xFFFF
}

let _PLAIN_MISSION_COMMANDS: list[int] = [
    NAV_CMD_DO_CHANGE_SPEED,
    NAV_CMD_DO_SET_HOME,
    NAV_CMD_DO_LAND_START,
    NAV_CMD_DO_TRIGGER_CONTROL,
    NAV_CMD_DO_DIGICAM_CONTROL,
    NAV_CMD_DO_MOUNT_CONFIGURE,
    NAV_CMD_DO_MOUNT_CONTROL,
    NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
    NAV_CMD_SET_CAMERA_FOCUS,
    NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
    NAV_CMD_IMAGE_START_CAPTURE,
    NAV_CMD_IMAGE_STOP_CAPTURE,
    NAV_CMD_VIDEO_START_CAPTURE,
    NAV_CMD_VIDEO_STOP_CAPTURE,
    NAV_CMD_DO_CONTROL_VIDEO,
    NAV_CMD_DO_SET_CAM_TRIGG_DIST,
    NAV_CMD_OBLIQUE_SURVEY,
    NAV_CMD_DO_SET_CAM_TRIGG_INTERVAL,
    NAV_CMD_SET_CAMERA_MODE,
    NAV_CMD_SET_CAMERA_SOURCE,
    NAV_CMD_DO_VTOL_TRANSITION,
    NAV_CMD_DELAY,
    NAV_CMD_RETURN_TO_LAUNCH,
    NAV_CMD_DO_SET_ROI_WPNEXT_OFFSET,
    NAV_CMD_DO_SET_ROI_NONE,
    NAV_CMD_DO_AUTOTUNE_ENABLE,
    NAV_CMD_COMPONENT_ARM_DISARM,
]

#: MavlinkMissionManager::parse_mavlink_mission_item: `(MAV_MISSION result, item)`. The per-command parameter
#: range table (mavlink_command_params.hpp) is not applied.
pub fn parse_mission_item(m: MissionItem) -> tuple[int, NavItem] {
    let item = NavItem()
    let c = m.command
    if _is_global(m.frame) {
        item.lat = float(m.x) * 1e-7
        item.lon = float(m.y) * 1e-7
        item.altitude = m.z
        item.altitude_is_relative = m.frame == NAV_FRAME_GLOBAL_RELATIVE_ALT or
            m.frame == NAV_FRAME_GLOBAL_RELATIVE_ALT_INT
        if c == NAV_CMD_WAYPOINT {
            item.nav_cmd = NAV_CMD_WAYPOINT
            item.time_inside = m.param1
            item.acceptance_radius = m.param2
            item.yaw = _yaw_deg(m.param4)
        } elif c == NAV_CMD_LOITER_UNLIMITED {
            item.nav_cmd = c
            item.loiter_radius = m.param3
            item.yaw = _yaw_deg(m.param4)
        } elif c == NAV_CMD_LOITER_TIME_LIMIT {
            item.nav_cmd = c
            item.time_inside = m.param1
            item.force_heading = ie.gt(m.param2, 0.0)
            item.loiter_radius = m.param3
            item.loiter_exit_xtrack = ie.gt(m.param4, 0.0)
            item.yaw = math.NAN
        } elif c == NAV_CMD_LAND {
            item.nav_cmd = c
            item.time_inside = m.param1
            item.yaw = _yaw_deg(m.param4)
            item.do_jump_current_count = _u16(m.param2)
        } elif c == NAV_CMD_TAKEOFF {
            item.nav_cmd = c
            item.yaw = _yaw_deg(m.param4)
        } elif c == NAV_CMD_LOITER_TO_ALT {
            item.nav_cmd = c
            item.force_heading = ie.gt(m.param1, 0.0)
            item.loiter_radius = m.param2
            item.loiter_exit_xtrack = ie.gt(m.param4, 0.0)
            item.yaw = math.NAN
        } elif c == NAV_CMD_ROI or c == NAV_CMD_DO_SET_ROI {
            let mode = if ie.finite(m.param1) { int(m.param1) } else { -1 }
            if mode == MAV_ROI_LOCATION {
                item.nav_cmd = NAV_CMD_DO_SET_ROI
                item.time_inside = float(MAV_ROI_LOCATION)
                item.altitude = m.z
            } elif mode == MAV_ROI_NONE {
                item.nav_cmd = NAV_CMD_DO_SET_ROI
                item.time_inside = float(MAV_ROI_NONE)
            } else {
                return (MAV_MISSION_INVALID_PARAM1, item)
            }
        } elif c == NAV_CMD_DO_SET_ROI_LOCATION {
            item.nav_cmd = c
            item.altitude = m.z
        } elif c == NAV_CMD_VTOL_TAKEOFF or c == NAV_CMD_VTOL_LAND {
            item.nav_cmd = c
            item.yaw = _yaw_deg(m.param4)
        } elif c == NAV_CMD_CONDITION_GATE or
            c == NAV_CMD_FENCE_RETURN_POINT or
            c == NAV_CMD_RALLY_POINT {
            item.nav_cmd = c
        } elif c == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION or
            c == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION {
            item.nav_cmd = c
            item.do_jump_current_count = _u16(m.param1 + 0.5)
        } elif c == NAV_CMD_FENCE_CIRCLE_INCLUSION or c == NAV_CMD_FENCE_CIRCLE_EXCLUSION {
            item.nav_cmd = c
            item.time_inside = m.param1
        } elif c == NAV_CMD_COMPONENT_ARM_DISARM {
            item.nav_cmd = c
            item.time_inside = float(_u16(m.param1))
        } elif c == NAV_CMD_DO_AUTOTUNE_ENABLE {
            item.nav_cmd = c
            item.time_inside = float(_u16(m.param1))
            item.acceptance_radius = float(_u16(m.param2))
        } else {
            item.nav_cmd = NAV_CMD_INVALID
            return (MAV_MISSION_UNSUPPORTED, item)
        }
        item.frame = m.frame
    } elif m.frame == NAV_FRAME_MISSION {
        item.time_inside = m.param1
        item.acceptance_radius = m.param2
        item.loiter_radius = m.param3
        item.yaw = m.param4
        item.p4 = float(m.x)
        item.p5 = float(m.y)
        item.altitude = m.z
        if c == NAV_CMD_DO_JUMP {
            if not (ie.ge(m.param1, 0.0) and ie.lt(m.param1, float(m.seq))) {
                return (MAV_MISSION_INVALID_PARAM1, item)
            }
            if not (ie.ge(m.param2, 0.0) and ie.le(m.param2, 65535.0)) {
                return (MAV_MISSION_INVALID_PARAM2, item)
            }
            item.nav_cmd = NAV_CMD_DO_JUMP
            item.do_jump_mission_index = int(m.param1)
            item.do_jump_current_count = 0
            item.do_jump_repeat_count = int(m.param2)
        } elif c == NAV_CMD_ROI or c == NAV_CMD_DO_SET_ROI {
            let mode = if ie.finite(m.param1) { int(m.param1) } else { -1 }
            if mode == MAV_ROI_NONE or mode == MAV_ROI_WPNEXT or mode == MAV_ROI_WPINDEX {
                item.nav_cmd = NAV_CMD_DO_SET_ROI
            } else {
                return (MAV_MISSION_INVALID_PARAM1, item)
            }
        } elif c == NAV_CMD_DO_WINCH or c == NAV_CMD_DO_GRIPPER or c in _PLAIN_MISSION_COMMANDS {
            item.nav_cmd = c
        } elif c == NAV_CMD_DO_SET_ACTUATOR {
            item.nav_cmd = c
            item.p4 = if _int_param_is_unset(m.x) { math.NAN } else { float(m.x) / 1e7 }
            item.p5 = if _int_param_is_unset(m.y) { math.NAN } else { float(m.y) / 1e7 }
        } elif c == NAV_CMD_CONDITION_DELAY {
            item.nav_cmd = NAV_CMD_DELAY
        } else {
            item.nav_cmd = NAV_CMD_INVALID
            return (MAV_MISSION_UNSUPPORTED, item)
        }
        item.frame = NAV_FRAME_MISSION
    } else {
        return (MAV_MISSION_UNSUPPORTED_FRAME, item)
    }
    item.autocontinue = m.autocontinue != 0
    item.origin = ORIGIN_MAVLINK
    return (MAV_MISSION_ACCEPTED, item)
}

fn _pack(fmt: str, v: list[any]) -> list[int] { return __prim__.bytes_pack(0, fmt, v).to_list() }

#: MavlinkMissionManager::crc32_for_mission_item: the packed frame, command, autocontinue, params 1-4, the bits of
#: x and y, and z, continuing `crc`.
pub fn crc32_for_mission_item(m: MissionItem, crc: int) -> int {
    var b: list[int] = _pack("B", [m.frame & 0xFF])
    b.extend(_pack("H", [m.command & 0xFFFF]))
    b.extend(_pack("B", [m.autocontinue & 0xFF]))
    b.extend(_pack("ffff", [m.param1, m.param2, m.param3, m.param4]))
    b.extend(_pack("ii", [m.x, m.y]))
    b.extend(_pack("f", [m.z]))
    return crc32part(b, crc)
}
