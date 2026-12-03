#: The playback clock against a fake wall time: pacing at a rate, start offset, looping, pause, step, seek, `/clock` and
#: cut-off by duration.
from std.io import Path
from std.os import temp_dir
from std.test import assert_eq, assert_true, assert_throws
from jairos.bag import BagWriter, BagReader, Player, PlayEvent
from jairos.msg.std_msgs import String

let _T0 = 5000000000
let _SEC = 1000000000

fn _bag() -> BagReader {
    let dir = Path(temp_dir()).join("jairos-test-player")
    if dir.exists() { dir.remove(recursive: true) }
    dir.parent().mkdir(parents: true, exist_ok: true)
    let w = BagWriter(dir.to_str())
    w.create_topic("/a", "std_msgs/msg/String")
    w.create_topic("/b", "std_msgs/msg/String")
    for i in 0..10 {
        w.write_message("/a", _T0 + i * _SEC, String(f"a{i}"))
        if i % 2 == 0 { w.write_message("/b", _T0 + i * _SEC + _SEC // 2, String(f"b{i}")) }
    }
    w.close()
    return BagReader(dir.to_str())
}

fn _names(events: list[PlayEvent]) -> list[str] {
    return events.map(|e| e.message.decode().data)
}

fn test_messages_are_released_on_schedule() -> void {
    let p = Player(_bag())
    p.start(1000)
    assert_eq(_names(p.poll(1000)), ["a0"])
    assert_eq(p.poll(1000 + _SEC // 2 - 1), [])
    assert_eq(_names(p.poll(1000 + _SEC // 2)), ["b0"])
    assert_eq(_names(p.poll(1000 + 2 * _SEC)), ["a1", "a2"])
    assert_eq(p.next_wall(), 1000 + 2 * _SEC + _SEC // 2)
    assert_true(not p.is_done())
}

fn test_rate_scales_time() -> void {
    let p = Player(_bag(), rate: 2.0)
    p.start(0)
    assert_eq(_names(p.poll(_SEC)), ["a0", "b0", "a1", "a2"])
    assert_eq(p.bag_time(_SEC), _T0 + 2 * _SEC)
    assert_throws(ValueError, || Player(_bag(), rate: 0.0))
}

fn test_start_offset_and_topic_filter() -> void {
    let p = Player(_bag(), topics: ["/b"], start_offset: 3 * _SEC)
    p.start(0)
    let events = p.poll(100 * _SEC)
    assert_eq(_names(events), ["b4", "b6", "b8"])
    assert_eq(events[0].bag_time, _T0 + 4 * _SEC + _SEC // 2)
    assert_true(p.is_done())
    assert_eq(p.next_wall(), null)
}

fn test_duration_and_until_cut_playback_short() -> void {
    let p = Player(_bag(), duration: 2 * _SEC)
    p.start(0)
    assert_eq(_names(p.poll(100 * _SEC)), ["a0", "b0", "a1", "a2"])
    let q = Player(_bag(), until: _T0 + _SEC)
    q.start(0)
    assert_eq(_names(q.poll(100 * _SEC)), ["a0", "b0", "a1"])
}

fn test_loop_restarts_at_the_beginning() -> void {
    let p = Player(_bag(), topics: ["/b"], repeat: true)
    p.start(0)
    let first = _names(p.poll(5 * _SEC))
    assert_eq(first, ["b0", "b2", "b4"])
    let wrapped = _names(p.poll(14 * _SEC))
    assert_eq(wrapped, ["b6", "b8", "b0", "b2", "b4"])
    assert_true(p.loops() >= 1 and not p.is_done())
}

fn test_pause_resume_and_toggle() -> void {
    let p = Player(_bag(), topics: ["/a"])
    p.start(0)
    assert_eq(_names(p.poll(_SEC + 1)), ["a0", "a1"])
    p.pause(_SEC + 1)
    assert_true(p.is_paused())
    assert_eq(p.poll(50 * _SEC), [])
    assert_eq(p.next_wall(), null)
    assert_eq(p.bag_time(60 * _SEC), _T0 + _SEC + 1)
    p.resume(100 * _SEC)
    assert_eq(p.poll(100 * _SEC), [])
    assert_eq(_names(p.poll(100 * _SEC + _SEC - 2)), [])
    assert_eq(_names(p.poll(100 * _SEC + _SEC - 1)), ["a2"])
    p.toggle(101 * _SEC)
    assert_true(p.is_paused())
    p.toggle(102 * _SEC)
    assert_true(not p.is_paused())
}

fn test_start_paused_waits_for_resume() -> void {
    let p = Player(_bag(), start_paused: true)
    p.start(0)
    assert_eq(p.poll(10 * _SEC), [])
    p.resume(10 * _SEC)
    assert_eq(_names(p.poll(10 * _SEC)), ["a0"])
}

fn test_set_rate_does_not_jump_bag_time() -> void {
    let p = Player(_bag(), topics: ["/a"])
    p.start(0)
    assert_eq(p.bag_time(_SEC), _T0 + _SEC)
    p.set_rate(4.0, _SEC)
    assert_eq(p.bag_time(_SEC), _T0 + _SEC)
    assert_eq(p.bag_time(_SEC + _SEC // 4), _T0 + 2 * _SEC)
    assert_eq(p.get_rate(), 4.0)
    assert_eq(_names(p.poll(_SEC + _SEC // 4)), ["a0", "a1", "a2"])
}

fn test_step_plays_one_message_regardless_of_the_clock() -> void {
    let p = Player(_bag(), topics: ["/a"], start_paused: true)
    p.start(0)
    assert_eq(p.step(0).message.decode().data, "a0")
    assert_eq(p.step(0).message.decode().data, "a1")
    assert_eq(p.bag_time(0), _T0 + _SEC)
    p.resume(5)
    assert_eq(_names(p.poll(5 + _SEC)), ["a2"])
}

fn test_step_past_the_end_returns_null() -> void {
    let p = Player(_bag(), topics: ["/b"])
    p.start(0)
    for i in 0..5 { assert_true(p.step(0) is not null) }
    assert_eq(p.step(0), null)
    assert_true(p.is_done())
}

fn test_seek_moves_playback() -> void {
    let p = Player(_bag(), topics: ["/a"])
    p.start(0)
    p.poll(_SEC)
    p.seek(_T0 + 7 * _SEC, 10 * _SEC)
    assert_eq(_names(p.poll(10 * _SEC)), ["a7"])
    assert_eq(_names(p.poll(12 * _SEC)), ["a8", "a9"])
    p.seek(0, 20 * _SEC)
    assert_eq(_names(p.poll(20 * _SEC)), ["a0"])
    p.seek(_T0 + 1000 * _SEC, 30 * _SEC)
    assert_eq(_names(p.poll(30 * _SEC)), ["a9"])
}

fn test_clock_events_interleave_with_messages() -> void {
    let p = Player(_bag(), topics: ["/a"], clock_hz: 2.0, rate: 1.0)
    p.start(0)
    let events = p.poll(_SEC)
    var kinds: list[str] = []
    var times: list[int] = []
    for e in events {
        kinds.push(e.kind)
        times.push(e.bag_time)
    }
    assert_eq(kinds, ["clock", "message", "clock", "clock", "message"])
    assert_eq(times, [_T0, _T0, _T0 + _SEC // 2, _T0 + _SEC, _T0 + _SEC])
}

fn test_clock_message_splits_seconds() -> void {
    let e = PlayEvent("clock", 12 * _SEC + 345)
    let c = e.clock_message()
    assert_eq(c.clock.sec, 12)
    assert_eq(c.clock.nanosec, 345)
}

fn test_run_drives_a_fake_clock_to_the_end() -> void {
    let p = Player(_bag(), topics: ["/b"])
    var wall = 0
    var seen: list[str] = []
    var slept = 0
    p.run(|e| seen.push(e.message.decode().data), || wall, fn(ns: int) -> void {
        slept += ns
        wall += ns
    })
    assert_eq(seen, ["b0", "b2", "b4", "b6", "b8"])
    assert_eq(slept, 8 * _SEC + _SEC // 2)
}
