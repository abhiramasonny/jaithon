from test_net import test_talker_to_listener_on_another_host, test_large_messages_are_fragmented_and_reassembled
from test_net import test_late_joiner_gets_transient_local_history_from_another_host, test_qos_and_type_mismatch_across_hosts_raise
from test_net import test_stalled_keep_all_subscriber_on_another_host_raises_back_pressure, test_service_and_action_across_hosts
from test_net import test_dead_host_disappears_within_the_lease, test_deadline_and_manual_liveliness_across_hosts
from test_net import test_speaker_leaving_does_not_drop_its_neighbours, test_image_stream_and_tf_across_hosts
from std.os import argv
from std.time import monotonic_ns

fn main() -> int {
    let tests: dict[str, any] = {
        "talker": test_talker_to_listener_on_another_host,
        "large": test_large_messages_are_fragmented_and_reassembled,
        "late": test_late_joiner_gets_transient_local_history_from_another_host,
        "mismatch": test_qos_and_type_mismatch_across_hosts_raise,
        "stall": test_stalled_keep_all_subscriber_on_another_host_raises_back_pressure,
        "service": test_service_and_action_across_hosts,
        "dead": test_dead_host_disappears_within_the_lease,
        "manual": test_deadline_and_manual_liveliness_across_hosts,
        "speaker": test_speaker_leaving_does_not_drop_its_neighbours,
        "image": test_image_stream_and_tf_across_hosts,
    }
    let names = if argv().len() > 1 { argv().slice(1, argv().len()) } else { tests.keys() }
    for name in names {
        let t0 = monotonic_ns()
        try {
            tests[name]()
            print(f"PASS {name} {(monotonic_ns() - t0) // 1_000_000} ms")
        } catch e: Error {
            print(f"FAIL {name} {(monotonic_ns() - t0) // 1_000_000} ms: {e}")
        }
    }
    return 0
}
