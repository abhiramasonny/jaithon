pub const _NANOS_PER_MICRO = 1_000
pub const _NANOS_PER_MILLI = 1_000_000
pub const _NANOS_PER_SECOND = 1_000_000_000
pub const _SECONDS_PER_MINUTE = 60
pub const _SECONDS_PER_HOUR = 3_600
pub const _SECONDS_PER_DAY = 86_400
pub const _NANOS_PER_MINUTE = 60_000_000_000
pub const _NANOS_PER_HOUR = 3_600_000_000_000
pub const _NANOS_PER_DAY = 86_400_000_000_000
pub const _NANOS_MIN = -9223372036854775807 - 1

# int64 bounds aren't exactly representable as floats; this is the nearest safe magnitude.
pub const _NANOS_LIMIT_F: float = 9.2e18

pub fn _pad(value: int, width: int) -> str {
    var text = str(value)
    while text.len() < width { text = "0" + text }
    return text
}

pub fn _trim_zeros(text: str) -> str {
    var end = text.len()
    while end > 1 and text[end - 1] == "0" { end -= 1 }
    return text[0:end]
}
