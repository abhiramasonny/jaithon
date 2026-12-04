#: `std.time`'s nanosecond clocks and `Rate`. Timing bounds are loose enough
#: to hold on a loaded machine; the drift check is on the total, which a
#: fixed-deadline schedule keeps exact however late individual ticks wake.
from std.time import Rate, monotonic_ns, realtime_ns, sleep_until_ns
from std.test import assert_eq, assert_gt, assert_true, assert_throws

fn test_monotonic_never_goes_backwards() -> void {
    var previous = monotonic_ns()
    for _i in 0..100000 {
        let now = monotonic_ns()
        assert_true(now >= previous)
        previous = now
    }
}

fn test_monotonic_advances_with_a_sleep() -> void {
    let start = monotonic_ns()
    let late = sleep_until_ns(start + 5000000)
    let elapsed = monotonic_ns() - start
    assert_true(elapsed >= 5000000)
    assert_true(late >= 0)
    assert_true(elapsed >= 5000000 + late, f"woke {late}ns late but only {elapsed}ns passed")
}

fn test_realtime_is_near_the_unix_epoch_clock() -> void {
    let now = realtime_ns()
    assert_gt(now, 1700000000 * 1000000000)
}

fn test_sleep_until_a_past_deadline_returns_at_once() -> void {
    let past = monotonic_ns() - 1000000
    let late = sleep_until_ns(past)
    assert_true(late >= 1000000)
    assert_true(late < 500000000)
}

fn test_sleep_until_lands_close_to_the_deadline() -> void {
    var worst = 0
    for _i in 0..20 {
        let target = monotonic_ns() + 1000000
        let late = sleep_until_ns(target)
        if late > worst { worst = late }
    }
    assert_true(worst < 50000000, f"worst lateness was {worst}ns")
}

fn test_rate_one_kilohertz_over_a_hundred_ticks_does_not_drift() -> void {
    let rate = Rate(1000.0)
    assert_eq(rate.period_ns(), 1000000)
    let start = monotonic_ns()
    var last_late = 0
    for _i in 0..100 { last_late = rate.sleep() }
    let elapsed = monotonic_ns() - start
    assert_true(elapsed >= 99500000, f"finished early after {elapsed}ns")
    if rate.missed() == 0 {
        let on_schedule = elapsed - last_late
        assert_true(on_schedule <= 100500000, f"deadlines drifted: {on_schedule}ns for 100 ticks")
        assert_true(on_schedule >= 99000000, f"deadlines ran early: {on_schedule}ns for 100 ticks")
    }
}

fn test_rate_sleep_reports_lateness_and_resyncs_after_an_overrun() -> void {
    let rate = Rate(200.0)
    let _first = rate.sleep()
    sleep_until_ns(monotonic_ns() + 30000000)
    let late = rate.sleep()
    assert_true(late > 20000000)
    assert_eq(rate.missed(), 1)
    let start = monotonic_ns()
    let _next = rate.sleep()
    assert_true(monotonic_ns() - start >= 4000000)
    rate.reset()
    assert_eq(rate.missed(), 0)
}

fn test_rate_rejects_a_non_positive_frequency() -> void {
    assert_throws(ValueError, || Rate(0.0))
    assert_throws(ValueError, || Rate(-5.0))
}
