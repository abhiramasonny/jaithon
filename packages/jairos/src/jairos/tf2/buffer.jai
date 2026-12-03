#: tf2 BufferCore: the frame tree, per-frame time caches, lookups and queries, with Jazzy's semantics and messages.
#: Times are integer nanoseconds; 0 means "latest available" as `tf2::TimePointZero` does.
from std.math import sqrt, fabs
from std.str import StringBuilder
from jairos.msg.geometry_msgs import TransformStamped, Transform as TransformMsg, Vector3 as Vector3Msg, Quaternion as QuaternionMsg
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time
from .errors import TransformException, LookupException, ConnectivityException, ExtrapolationException, InvalidArgumentException
from .kernels import sample_at, find_closest, latest_common_time, walk
from .math import Transform, Quaternion, Vector3

#: The default cache duration, 10 seconds.
pub const DEFAULT_CACHE_NS: int = 10000000000

const _SLAB: int = 8
const _NS: int = 1000000000

#: The nanoseconds a `builtin_interfaces/Time` holds.
pub fn stamp_ns(t: Time) -> int { return t.sec * _NS + t.nanosec }

#: A `builtin_interfaces/Time` for `ns` nanoseconds.
pub fn make_stamp(ns: int) -> Time { return Time(ns // _NS, ns % _NS) }

fn _seconds(ns: int) -> float { return float(ns) / 1000000000.0 }

fn _f6(ns: int) -> str { return f"{_seconds(ns):.6f}" }

fn _index_of(items: list[str], item: str) -> int {
    for i in 0..items.len() {
        if items[i] == item { return i }
    }
    return -1
}

fn _strip_slash(name: str) -> str {
    if name.starts_with("/") { return name.slice(1, name.len()) }
    return name
}

fn _extrapolation_text(kind: int, a: int, b: int) -> str {
    if kind == 2 {
        return f"Lookup would require extrapolation at time {_f6(a)}, but only time {_f6(b)} is in the buffer"
    }
    if kind == 3 {
        return f"Lookup would require extrapolation into the past.  Requested time {_f6(a)} but the earliest data is at time {_f6(b)}"
    }
    if kind == 4 {
        return f"Lookup would require extrapolation into the future.  Requested time {_f6(a)} but the latest data is at time {_f6(b)}"
    }
    return ""
}

#: The frame tree and the time-indexed transforms between its frames.
#:
#: ```
#: let buffer = BufferCore()
#: buffer.set_transform(TransformStamped(Header(Time(1, 0), "map"), "odom"), "me")
#: buffer.lookup_transform("map", "odom", 1000000000).header.frame_id     # "map"
#: ```
pub class BufferCore {
    var max_ns: int
    var ids: dict[str, int]
    var names: list[str]
    var fm: list[int]
    var si: list[int]
    var dt: list[float]
    var used: int
    var authority: dict[int, str]
    var acc: list[float]
    var out: list[float]
    var tmp: list[float]
    var res: list[int]
    var path: list[int]
    #: Why the last `set_transform` rejected its input, in tf2's wording; "" if it accepted.
    pub var last_rejection: str

    #: Frames keep `cache_ns` nanoseconds of history (default 10 s).
    pub fn init(self, cache_ns: int = 10000000000) {
        self.max_ns = cache_ns
        self.ids = {}
        self.names = ["NO_PARENT"]
        self.fm = [0, 0, 0, 0, 0, 0]
        self.si = []
        self.dt = []
        self.used = 0
        self.authority = {}
        self.acc = [0.0] * 14
        self.out = [0.0] * 7
        self.tmp = [0.0] * 7
        self.res = [0] * 8
        self.path = [0] * 2000
        self.last_rejection = ""
    }

    #: The cache duration in nanoseconds.
    pub fn cache_ns(self) -> int { return self.max_ns }

    fn _frame_id(self, name: str) -> int {
        if self.ids.has(name) { return self.ids[name] }
        let id = self.names.len()
        self.ids[name] = id
        self.names.push(name)
        for _ in 0..6 { self.fm.push(0) }
        return id
    }

    fn _alloc(self, f: int, is_static: bool) -> void {
        let cap = if is_static { 1 } else { _SLAB }
        self._reserve(f, cap)
        self.fm[f * 6 + 4] = if is_static { 1 } else { 0 }
    }

    fn _reserve(self, f: int, cap: int) -> void {
        let o = f * 6
        let old_base = self.fm[o]
        let old_head = self.fm[o + 1]
        let n = self.fm[o + 2]
        let base = self.used
        for _ in 0..cap * 2 { self.si.push(0) }
        for _ in 0..cap * 7 { self.dt.push(0.0) }
        for k in 0..n {
            let src = old_base + old_head + k
            let dst = base + k
            self.si[2 * dst] = self.si[2 * src]
            self.si[2 * dst + 1] = self.si[2 * src + 1]
            for j in 0..7 { self.dt[dst * 7 + j] = self.dt[src * 7 + j] }
        }
        self.used += cap
        self.fm[o] = base
        self.fm[o + 1] = 0
        self.fm[o + 3] = cap
    }

    fn _shift_down(self, f: int) -> void {
        let o = f * 6
        let head = self.fm[o + 1]
        let n = self.fm[o + 2]
        let base = self.fm[o]
        for k in 0..n {
            let src = base + head + k
            let dst = base + k
            self.si[2 * dst] = self.si[2 * src]
            self.si[2 * dst + 1] = self.si[2 * src + 1]
            for j in 0..7 { self.dt[dst * 7 + j] = self.dt[src * 7 + j] }
        }
        self.fm[o + 1] = 0
    }

    #: Whether `frame` is known to the buffer.
    pub fn frame_exists(self, frame: str) -> bool { return self.ids.has(_strip_slash(frame)) }

    #: Every frame name the buffer knows, in the order it first saw them.
    pub fn frame_names(self) -> list[str] { return self.names.slice(1, self.names.len()) }

    #: Forget every sample; frames and their parents stay known.
    pub fn clear(self) -> void {
        for f in 1..self.names.len() { self.fm[f * 6 + 2] = 0 }
    }

    #: Add `transform` (child at `header.frame_id`'s parent) from `authority`. Static transforms hold for all time. Returns false and sets `last_rejection` when tf2 would ignore it.
    pub fn set_transform(
        self,
        transform: TransformStamped,
        authority: str = "default_authority",
        is_static: bool = false
    ) -> bool {
        self.last_rejection = ""
        let child = _strip_slash(transform.child_frame_id)
        let parent = _strip_slash(transform.header.frame_id)
        if child == parent {
            self.last_rejection = f"TF_SELF_TRANSFORM: Ignoring transform from authority \"{authority}\" with frame_id and  child_frame_id \"{child}\" because they are the same"
            return false
        }
        if child == "" {
            self.last_rejection = f"TF_NO_CHILD_FRAME_ID: Ignoring transform from authority \"{authority}\" because child_frame_id not set "
            return false
        }
        if parent == "" {
            self.last_rejection = f"TF_NO_FRAME_ID: Ignoring transform with child_frame_id \"{child}\"  from authority \"{authority}\" because frame_id not set"
            return false
        }
        let tr = transform.transform.translation
        let q = transform.transform.rotation
        let n = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        let nan = 1e308 * 10.0 - 1e308 * 10.0
        let degenerate = n == 0.0 or n != n or n == 1e308 * 10.0
        let qx = if degenerate { nan } else { q.x / n }
        let qy = if degenerate { nan } else { q.y / n }
        let qz = if degenerate { nan } else { q.z / n }
        let qw = if degenerate { nan } else { q.w / n }
        let values = [tr.x, tr.y, tr.z, qx, qy, qz, qw]
        for v in values {
            if v != v {
                self.last_rejection = f"TF_NAN_INPUT: Ignoring transform for child_frame_id \"{child}\" from authority \"{authority}\" because of a nan value in the transform"
                return false
            }
        }
        let t = stamp_ns(transform.header.stamp)
        let f = self._frame_id(child)
        let p = self._frame_id(parent)
        if self.fm[f * 6 + 3] == 0 { self._alloc(f, is_static) }
        if self._insert(f, p, t, values) {
            self.authority[f] = authority
            return true
        }
        self.last_rejection = f"TF_OLD_DATA ignoring data from the past for frame {child} at time {_f6(t)} according to authority {authority}"
        return false
    }

    fn _insert(self, f: int, parent: int, t: int, values: list[float]) -> bool {
        let o = f * 6
        if self.fm[o + 4] == 1 {
            let at = self.fm[o]
            self.si[2 * at] = t
            self.si[2 * at + 1] = parent
            for j in 0..7 { self.dt[at * 7 + j] = values[j] }
            self.fm[o + 1] = 0
            self.fm[o + 2] = 1
            return true
        }
        var n = self.fm[o + 2]
        if n > 0 {
            let latest = self.si[2 * (self.fm[o] + self.fm[o + 1] + n - 1)]
            if latest > t + self.max_ns { return false }
            while n > 0 and self.si[2 * (self.fm[o] + self.fm[o + 1])] + self.max_ns < latest {
                self.fm[o + 1] += 1
                n -= 1
            }
            self.fm[o + 2] = n
        }
        if self.fm[o + 1] + n >= self.fm[o + 3] {
            if self.fm[o + 1] > 0 and self.fm[o + 1] * 2 >= self.fm[o + 3] {
                self._shift_down(f)
            } else {
                self._reserve(f, self.fm[o + 3] * 2)
            }
        }
        let base = self.fm[o] + self.fm[o + 1]
        var pos = n
        while pos > 0 and self.si[2 * (base + pos - 1)] > t { pos -= 1 }
        var k = n
        while k > pos {
            let dst = base + k
            let src = dst - 1
            self.si[2 * dst] = self.si[2 * src]
            self.si[2 * dst + 1] = self.si[2 * src + 1]
            for j in 0..7 { self.dt[dst * 7 + j] = self.dt[src * 7 + j] }
            k -= 1
        }
        let at = base + pos
        self.si[2 * at] = t
        self.si[2 * at + 1] = parent
        for j in 0..7 { self.dt[at * 7 + j] = values[j] }
        self.fm[o + 2] = n + 1
        return true
    }

    #: Add every transform of `transforms`; returns how many were accepted.
    pub fn set_transforms(
        self,
        transforms: list[TransformStamped],
        authority: str = "default_authority",
        is_static: bool = false
    ) -> int {
        var accepted = 0
        for t in transforms {
            if self.set_transform(t, authority, is_static) { accepted += 1 }
        }
        return accepted
    }

    fn _invalid(self, call: str, arg: str, frame: str, lookup: bool) -> TransformException? {
        if frame == "" {
            if lookup {
                return InvalidArgumentException(
                    f"Invalid argument \"{frame}\" passed to {call} argument {arg} - in tf2 frame_ids cannot be empty"
                )
            }
            return InvalidArgumentException(
                f"Invalid frame ID \"{frame}\" passed to {call} argument {arg} - in tf2 frame_ids cannot be empty"
            )
        }
        if frame.starts_with("/") {
            if lookup {
                return InvalidArgumentException(
                    f"Invalid argument \"{frame}\" passed to {call} argument {arg} - in tf2 frame_ids cannot start with a '/'"
                )
            }
            return InvalidArgumentException(
                f"Invalid frame ID \"{frame}\" passed to {call} argument {arg} - in tf2 frame_ids cannot start with a '/'"
            )
        }
        if not self.ids.has(frame) {
            if lookup {
                return LookupException(
                    f"\"{frame}\" passed to {call} argument {arg} does not exist. "
                )
            }
            return LookupException(
                f"Invalid frame ID \"{frame}\" passed to {call} argument {arg} - frame does not exist"
            )
        }
        return null
    }

    fn _connectivity(self, target: str, source: str) -> str {
        return f"Could not find a connection between '{target}' and '{source}' because they are not part of the same tree.Tf has two or more unconnected trees."
    }

    fn _fail(self, status: int, target: str, source: str) -> TransformException {
        if status == 2 {
            return ExtrapolationException(
                f"{_extrapolation_text(self.res[2], self.res[3], self.res[4])}, when looking up transform from frame [{source}] to frame [{target}]"
            )
        }
        if status == 3 {
            return LookupException(
                "Maximum depth of the tf tree exceeded, possible loop in the tree"
            )
        }
        return ConnectivityException(self._connectivity(target, source))
    }

    fn _resolve(self, target: str, source: str, time: int) -> TransformException? {
        let tid = self.ids[target]
        let sid = self.ids[source]
        var at = time
        if at == 0 {
            let status = latest_common_time(
                self.si,
                self.fm,
                self.names.len(),
                tid,
                sid,
                self.path,
                self.res
            )
            if status != 0 { return self._fail(status, target, source) }
            at = self.res[0]
        }
        self.res[7] = at
        let status = walk(
            self.si,
            self.dt,
            self.fm,
            self.names.len(),
            tid,
            sid,
            at,
            self.acc,
            self.out,
            self.res,
            self.tmp
        )
        if status != 0 { return self._fail(status, target, source) }
        return null
    }

    fn _lookup_core(
        self,
        target: str,
        source: str,
        time: int,
        lookup: bool
    ) -> tuple[int, list[float]] {
        if target == source { return (time, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) }
        let call = if lookup { "lookupTransform" } else { "canTransform" }
        let bad_target = self._invalid(call, "target_frame", target, lookup)
        if bad_target is not null { throw bad_target ?? LookupException("") }
        let bad_source = self._invalid(call, "source_frame", source, lookup)
        if bad_source is not null { throw bad_source ?? LookupException("") }
        let failure = self._resolve(target, source, time)
        if failure is not null { throw failure ?? LookupException("") }
        return (self.res[7], self.out.slice(0, 7))
    }

    fn _stamped(self, target: str, source: str, time: int, v: list[float]) -> TransformStamped {
        return TransformStamped(
            Header(make_stamp(time), target),
            source,
            TransformMsg(Vector3Msg(v[0], v[1], v[2]), QuaternionMsg(v[3], v[4], v[5], v[6]))
        )
    }

    #: The transform that takes a point in `source` to `target` at `time` (0 for the latest common time), as tf2's `lookupTransform`.
    #: Raises `LookupException`, `ConnectivityException`, `ExtrapolationException` or `InvalidArgumentException`.
    pub fn lookup_transform(self, target: str, source: str, time: int = 0) -> TransformStamped {
        let (at, v) = self._lookup_core(target, source, time, true)
        return self._stamped(target, source, at, v)
    }

    fn _as_transform(self, v: list[float]) -> Transform {
        return Transform(Vector3(v[0], v[1], v[2]), Quaternion(v[3], v[4], v[5], v[6]))
    }

    fn _full(
        self,
        target: str,
        target_time: int,
        source: str,
        source_time: int,
        fixed: str,
        lookup: bool
    ) -> list[float] {
        let call = if lookup { "lookupTransform" } else { "canTransform" }
        let bad_target = self._invalid(call, "target_frame", target, lookup)
        if bad_target is not null { throw bad_target ?? LookupException("") }
        let bad_source = self._invalid(call, "source_frame", source, lookup)
        if bad_source is not null { throw bad_source ?? LookupException("") }
        let bad_fixed = self._invalid(call, "fixed_frame", fixed, lookup)
        if bad_fixed is not null { throw bad_fixed ?? LookupException("") }
        let (_, first) = self._lookup_core(fixed, source, source_time, lookup)
        let (_, second) = self._lookup_core(target, fixed, target_time, lookup)
        let combined = self._as_transform(second) * self._as_transform(first)
        return [
            combined.origin.x,
            combined.origin.y,
            combined.origin.z,
            combined.rotation.x,
            combined.rotation.y,
            combined.rotation.z,
            combined.rotation.w,
        ]
    }

    #: The advanced lookup: `source` at `source_time` and `target` at `target_time`, joined through `fixed`, which does not move between the two times.
    pub fn lookup_transform_full(
        self,
        target: str,
        target_time: int,
        source: str,
        source_time: int,
        fixed: str
    ) -> TransformStamped {
        let v = self._full(target, target_time, source, source_time, fixed, true)
        return self._stamped(target, source, target_time, v)
    }

    #: Whether `lookup_transform(target, source, time)` would succeed.
    pub fn can_transform(self, target: str, source: str, time: int = 0) -> bool {
        return self.can_transform_reason(target, source, time)[0]
    }

    #: `(ok, reason)`: whether the lookup would succeed and, if not, tf2's explanation.
    pub fn can_transform_reason(self, target: str, source: str, time: int = 0) -> tuple[bool, str] {
        try {
            self._lookup_core(target, source, time, false)
        } catch e: TransformException {
            return (false, e.message)
        }
        return (true, "")
    }

    #: Whether the advanced lookup would succeed.
    pub fn can_transform_full(
        self,
        target: str,
        target_time: int,
        source: str,
        source_time: int,
        fixed: str
    ) -> bool {
        return self.can_transform_full_reason(target, target_time, source, source_time, fixed)[0]
    }

    #: `(ok, reason)` for the advanced lookup.
    pub fn can_transform_full_reason(
        self,
        target: str,
        target_time: int,
        source: str,
        source_time: int,
        fixed: str
    ) -> tuple[bool, str] {
        try {
            self._full(target, target_time, source, source_time, fixed, false)
        } catch e: TransformException {
            return (false, e.message)
        }
        return (true, "")
    }

    #: The latest time (ns) at which `target` and `source` are connected by data in the buffer, 0 when only static frames link them.
    pub fn get_latest_common_time(self, target: str, source: str) -> int {
        if target == source { return 0 }
        for frame in [target, source] {
            if frame == "" {
                throw InvalidArgumentException(
                    "Invalid argument \"\" passed to get_latest_common_time - in tf2 frame_ids cannot be empty"
                )
            }
            if frame.starts_with("/") {
                throw InvalidArgumentException(
                    f"Invalid argument \"{frame}\" passed to get_latest_common_time - in tf2 frame_ids cannot start with a '/'"
                )
            }
            if not self.ids.has(frame) {
                throw LookupException(
                    f"\"{frame}\" passed to get_latest_common_time does not exist. "
                )
            }
        }
        let status = latest_common_time(
            self.si,
            self.fm,
            self.names.len(),
            self.ids[target],
            self.ids[source],
            self.path,
            self.res
        )
        if status != 0 { throw self._fail(status, target, source) }
        return self.res[0]
    }

    fn _parent_id(self, f: int, time: int) -> int {
        if f >= self.names.len() or self.fm[f * 6 + 3] == 0 { return 0 }
        let n = find_closest(self.si, self.fm, f, time, self.res)
        if n == 0 { return 0 }
        return self.si[2 * self.res[0] + 1]
    }

    #: The parent of `frame` at `time` (0 for the latest), or null for a root or when the time is out of range.
    pub fn parent_of(self, frame: str, time: int = 0) -> str? {
        if not self.ids.has(frame) { return null }
        let p = self._parent_id(self.ids[frame], time)
        if p == 0 { return null }
        return self.names[p]
    }

    #: The frames from `frame` up to its root at `time`, `frame` first.
    pub fn ancestors(self, frame: str, time: int = 0) -> list[str] {
        var out: list[str] = []
        if not self.ids.has(frame) { return out }
        var f = self.ids[frame]
        while f != 0 and out.len() < 1000 {
            out.push(self.names[f])
            f = self._parent_id(f, time)
        }
        return out
    }

    #: The frames a transform from `source` to `target` passes through, `target` first, joined at the lowest common ancestor.
    pub fn chain_between(self, target: str, source: str, time: int = 0) -> list[str] {
        let up_target = self.ancestors(target, time)
        let up_source = self.ancestors(source, time)
        var meet = -1
        var at_source = -1
        for i in 0..up_target.len() {
            let j = _index_of(up_source, up_target[i])
            if j >= 0 {
                meet = i
                at_source = j
                break
            }
        }
        if meet < 0 { throw ConnectivityException(self._connectivity(target, source)) }
        var out = up_target.slice(0, meet + 1)
        var j = at_source - 1
        while j >= 0 {
            out.push(up_source[j])
            j -= 1
        }
        return out
    }

    #: The frames of the advanced lookup, `target` to `source` through `fixed`, as tf2's `chain`.
    pub fn chain(
        self,
        target: str,
        target_time: int,
        source: str,
        source_time: int,
        fixed: str
    ) -> list[str] {
        let first = self.chain_between(target, fixed, target_time)
        let second = self.chain_between(fixed, source, source_time)
        return first + second.slice(1, second.len())
    }

    fn _stats(self, f: int) -> tuple[int, int, int, int] {
        let o = f * 6
        let first = self.fm[o] + self.fm[o + 1]
        let last = first + self.fm[o + 2] - 1
        if self.fm[o + 4] == 1 { return (1, 0, 0, self.si[2 * last + 1]) }
        return (self.fm[o + 2], self.si[2 * first], self.si[2 * last], self.si[2 * last + 1])
    }

    fn _rate(self, f: int) -> float {
        let (n, oldest, latest, _) = self._stats(f)
        let span = _seconds(latest - oldest)
        return float(n) / (if span > 0.0001 { span } else { 0.0001 })
    }

    fn _frames_with_caches(self) -> list[int] {
        var out: list[int] = []
        for f in 1..self.names.len() {
            if self.fm[f * 6 + 3] > 0 and self.fm[f * 6 + 2] > 0 { out.push(f) }
        }
        return out
    }

    #: Every cached frame with its parent, broadcaster, rate and time span, in tf2's YAML layout. `now_ns` above 0 adds `transform_delay`.
    pub fn all_frames_as_yaml(self, now_ns: int = 0) -> str {
        let out = StringBuilder()
        for f in self._frames_with_caches() {
            let (n, oldest, latest, parent) = self._stats(f)
            let who = self.authority.get(f, "no recorded authority")
            out.push(f"{self.names[f]}: \n")
            out.push(f"  parent: '{self.names[parent]}'\n")
            out.push(f"  broadcaster: '{who}'\n")
            out.push(f"  rate: {self._rate(f):.3f}\n")
            out.push(f"  most_recent_transform: {_f6(latest)}\n")
            if now_ns > 0 { out.push(f"  transform_delay: {_f6(now_ns - latest)}\n") }
            out.push(f"  oldest_transform: {_f6(oldest)}\n")
            out.push(f"  buffer_length: {_seconds(latest - oldest):.3f}\n")
        }
        return out.build()
    }

    #: One line per cached frame: `Frame X exists with parent Y.`
    pub fn all_frames_as_string(self) -> str {
        let out = StringBuilder()
        for f in self._frames_with_caches() {
            let (_, _, _, parent) = self._stats(f)
            out.push(f"Frame {self.names[f]} exists with parent {self.names[parent]}.\n")
        }
        return out.build()
    }

    #: The tree as a Graphviz digraph, labelled like `view_frames`; `now_ns` stamps the legend and the age of each transform.
    pub fn all_frames_as_dot(self, now_ns: int = 0) -> str {
        let out = StringBuilder()
        out.push("digraph G {\n")
        var roots: list[str] = []
        for f in self._frames_with_caches() {
            let (_, oldest, latest, parent) = self._stats(f)
            let who = self.authority.get(f, "no recorded authority")
            out.push(
                f"\"{self.names[parent]}\" -> \"{self.names[f]}\"[label=\"Broadcaster: {who}\\nAverage rate: {self._rate(f):.3f} Hz\\nMost recent transform: {_seconds(latest):.3f} "
            )
            if now_ns > 0 { out.push(f"( {_seconds(now_ns - latest):.3f} sec old)") }
            out.push(f"\\nBuffer length: {_seconds(latest - oldest):.3f} sec\\n\"];\n")
            if (self.fm[parent * 6 + 3] == 0 or self.fm[parent * 6 + 2] == 0) and
                not roots.contains(self.names[parent]) {
                roots.push(self.names[parent])
            }
        }
        for root in roots {
            out.push("edge [style=invis];\n")
            out.push(
                f" subgraph cluster_legend {{ style=bold; color=black; label =\"view_frames Result\";\n\"Recorded at time: {_seconds(now_ns):.3f}\"[ shape=plaintext ] ;\n }}->\"{root}\";\n"
            )
        }
        out.push("}")
        return out.build()
    }

    #: The direct child to parent links at `time`, as `(parent, child)` pairs.
    pub fn edges(self, time: int = 0) -> list[tuple[str, str]] {
        var out: list[tuple[str, str]] = []
        for f in self._frames_with_caches() {
            let p = self._parent_id(f, time)
            if p != 0 { out.push((self.names[p], self.names[f])) }
        }
        return out
    }

    fn __repr__(self) -> str {
        return f"BufferCore({self.names.len() - 1} frames, cache {self.max_ns} ns)"
    }
}
