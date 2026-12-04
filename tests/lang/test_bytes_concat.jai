from std.test import assert_eq

fn test_bytes_concatenate() {
    let joined = bytes([1]) + bytes([2, 3])
    assert_eq(list(joined), [1, 2, 3])
}

fn test_bytes_concatenate_with_empty() {
    let empty = bytes([])
    assert_eq(list(empty + bytes([9])), [9])
    assert_eq(list(bytes([9]) + empty), [9])
    assert_eq(list(empty + empty), [])
}

fn test_bytes_concatenate_in_a_hot_loop() {
    var total = 0
    for i in 0..2000 {
        total += len(bytes([i % 256]) + bytes([1, 2]))
    }
    assert_eq(total, 6000)
}
