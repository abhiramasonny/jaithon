#: Conversions between jaiZebo values and gz-msgs: times, headers, vectors, quaternions and poses (gz `msgs::Convert`).
from jairos.tf2.math import Transform, Vector3, Quaternion
from .gzmsgs import GzMsg

#: Seconds and nanoseconds of `t` seconds, as gz `math::durationToSecNsec` (nanoseconds rounded).
pub fn sec_nsec(t: float) -> (int, int) {
    let ns = int(t * 1e9 + (if t >= 0.0 { 0.5 } else { -0.5 }))
    var sec = ns // 1000000000
    var nsec = ns - sec * 1000000000
    if nsec < 0 {
        sec -= 1
        nsec += 1000000000
    }
    return (sec, nsec)
}

#: Fill gz.msgs.Time `m` with `t` seconds.
pub fn set_time(m: GzMsg, t: float) -> GzMsg {
    let (s, n) = sec_nsec(t)
    let _a = m.set("sec", s)
    let _b = m.set("nsec", n)
    return m
}

#: Seconds held by a gz.msgs.Time.
pub fn time_of(m: GzMsg) -> float { return float(m.get("sec")) + float(m.get("nsec")) * 1e-9 }

#: Stamp header `h` with sim time `t` and, when given, a `frame_id` data entry.
pub fn stamp(h: GzMsg, t: float, frame: str = "") -> GzMsg {
    let _s = set_time(h.msg("stamp"), t)
    if frame != "" {
        let d = h.add("data")
        let _k = d.set("key", "frame_id")
        let _v = d.add("value", frame)
    }
    return h
}

#: Fill gz.msgs.Vector3d `m` from three floats.
pub fn set_vec(m: GzMsg, v: list[float]) -> GzMsg {
    let _x = m.set("x", v[0])
    let _y = m.set("y", v[1])
    let _z = m.set("z", v[2])
    return m
}

#: `[x, y, z]` of a gz.msgs.Vector3d.
pub fn vec_of(m: GzMsg) -> list[float] { return [m.get("x"), m.get("y"), m.get("z")] }

#: Fill gz.msgs.Quaternion `m` from `q`.
pub fn set_quat(m: GzMsg, q: Quaternion) -> GzMsg {
    let _x = m.set("x", q.x)
    let _y = m.set("y", q.y)
    let _z = m.set("z", q.z)
    let _w = m.set("w", q.w)
    return m
}

#: The quaternion in gz.msgs.Quaternion `m`; an all-zero message reads as identity.
pub fn quat_of(m: GzMsg) -> Quaternion {
    let q = Quaternion(m.get("x"), m.get("y"), m.get("z"), m.get("w"))
    if q.x == 0.0 and q.y == 0.0 and q.z == 0.0 and q.w == 0.0 { return Quaternion() }
    return q
}

#: Fill gz.msgs.Pose `m` from transform `t` (position and orientation always present, as gz's `msgs::Set`).
pub fn set_pose(m: GzMsg, t: Transform) -> GzMsg {
    let _p = set_vec(m.msg("position"), [t.origin.x, t.origin.y, t.origin.z])
    let _q = set_quat(m.msg("orientation"), t.rotation)
    return m
}

#: The transform held by a gz.msgs.Pose.
pub fn pose_of(m: GzMsg) -> Transform {
    let p = vec_of(m.get("position"))
    return Transform(Vector3(p[0], p[1], p[2]), quat_of(m.get("orientation")))
}
