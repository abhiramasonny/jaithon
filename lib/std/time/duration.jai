from std.core import Comparable, Printable

const _NANOS_PER_MICRO = 1_000
const _NANOS_PER_MILLI = 1_000_000
pub const _NANOS_PER_SECOND = 1_000_000_000

const _NANOS_PER_MINUTE = 60_000_000_000
const _NANOS_PER_HOUR = 3_600_000_000_000
const _NANOS_PER_DAY = 86_400_000_000_000
const _NANOS_MIN = -9223372036854775807 - 1

# int64 bounds aren't exactly representable as floats; this is the nearest safe magnitude.
const _NANOS_LIMIT_F: float = 9.2e18

#: A signed span of time, held as a whole number of nanoseconds.
#:
#: Immutable (every operation returns a new one); a span past roughly +/-292
#: years raises `OverflowError` rather than wrapping.
#:
#: ```
#: Duration.from_minutes(1.5).to_str()                     # "1m 30s"
#: Duration.from_seconds(2.0).add(Duration.from_millis(500.0)).to_str()   # "2.5s"
#: ```
pub class Duration: Comparable, Printable {
    let nanos: int

    #: Create a duration of `nanos` nanoseconds, which may be negative.
    #:
    #: ```
    #: Duration(1_500_000_000).to_str()    # "1.5s"
    #: ```
    pub fn init(self, nanos: int) {
        if nanos == _NANOS_MIN {
            throw OverflowError(f"duration of {_NANOS_MIN}ns has no representable magnitude")
        }
        self.nanos = nanos
    }

    #: Return the zero duration.
    pub static fn zero() -> Duration { return Duration(0) }

    #: Create a duration of `nanos` nanoseconds.
    pub static fn from_nanos(nanos: int) -> Duration { return Duration(nanos) }

    #: Create a duration of `micros` microseconds, rounded to the nearest nanosecond.
    pub static fn from_micros(micros: float) -> Duration {
        return _from_unit(micros, _NANOS_PER_MICRO, "microseconds")
    }

    #: Create a duration of `millis` milliseconds, rounded to the nearest nanosecond.
    #:
    #: ```
    #: Duration.from_millis(250.0).to_str()    # "250ms"
    #: ```
    pub static fn from_millis(millis: float) -> Duration {
        return _from_unit(millis, _NANOS_PER_MILLI, "milliseconds")
    }

    #: Create a duration of `seconds` seconds, rounded to the nearest nanosecond.
    pub static fn from_seconds(seconds: float) -> Duration {
        return _from_unit(seconds, _NANOS_PER_SECOND, "seconds")
    }

    #: Create a duration of `minutes` minutes, rounded to the nearest nanosecond.
    pub static fn from_minutes(minutes: float) -> Duration {
        return _from_unit(minutes, _NANOS_PER_MINUTE, "minutes")
    }

    #: Create a duration of `hours` hours, rounded to the nearest nanosecond.
    pub static fn from_hours(hours: float) -> Duration {
        return _from_unit(hours, _NANOS_PER_HOUR, "hours")
    }

    #: Create a duration of `days` days, where a day is exactly 24 hours.
    pub static fn from_days(days: float) -> Duration {
        return _from_unit(days, _NANOS_PER_DAY, "days")
    }

    #: Return the span in whole nanoseconds, exactly.
    pub fn to_nanos(self) -> int { return self.nanos }

    #: Return the span in microseconds, with a fractional part.
    pub fn to_micros(self) -> float { return float(self.nanos) / float(_NANOS_PER_MICRO) }

    #: Return the span in milliseconds, with a fractional part.
    pub fn to_millis(self) -> float { return float(self.nanos) / float(_NANOS_PER_MILLI) }

    #: Return the span in seconds, with a fractional part.
    #:
    #: ```
    #: Duration.from_millis(1500.0).to_seconds()    # 1.5
    #: ```
    pub fn to_seconds(self) -> float { return float(self.nanos) / float(_NANOS_PER_SECOND) }

    #: Return the span in minutes, with a fractional part.
    pub fn to_minutes(self) -> float { return float(self.nanos) / float(_NANOS_PER_MINUTE) }

    #: Return the span in hours, with a fractional part.
    pub fn to_hours(self) -> float { return float(self.nanos) / float(_NANOS_PER_HOUR) }

    #: Return the span in days of exactly 24 hours, with a fractional part.
    pub fn to_days(self) -> float { return float(self.nanos) / float(_NANOS_PER_DAY) }

    #: Return the whole seconds in the span, truncated towards zero.
    #:
    #: Together with `subsec_nanos`, splits the span without losing precision,
    #: unlike `to_seconds` past about 104 days.
    #:
    #: ```
    #: Duration.from_millis(-1500.0).whole_seconds()    # -1
    #: Duration.from_millis(-1500.0).subsec_nanos()     # -500000000
    #: ```
    pub fn whole_seconds(self) -> int {
        if self.nanos < 0 { return -(-self.nanos // _NANOS_PER_SECOND) }
        return self.nanos // _NANOS_PER_SECOND
    }

    #: Return the nanoseconds left over after `whole_seconds`, with the same sign.
    pub fn subsec_nanos(self) -> int {
        return self.nanos - self.whole_seconds() * _NANOS_PER_SECOND
    }

    #: Return `self + other`.
    pub fn add(self, other: Duration) -> Duration { return Duration(self.nanos + other.nanos) }

    #: Return `self - other`.
    pub fn sub(self, other: Duration) -> Duration { return Duration(self.nanos - other.nanos) }

    #: Return the span multiplied by `factor`, rounded to the nearest nanosecond.
    #:
    #: ```
    #: Duration.from_seconds(1.0).scale(2.5).to_str()    # "2.5s"
    #: ```
    pub fn scale(self, factor: float) -> Duration {
        return _from_unit(self.nanos * factor, 1, "nanoseconds")
    }

    #: Return the span divided by `divisor`, rounded to the nearest nanosecond.
    pub fn divide(self, divisor: float) -> Duration {
        if divisor == 0.0 { throw DivisionByZeroError("cannot divide a duration by zero") }
        return _from_unit(self.nanos / divisor, 1, "nanoseconds")
    }

    #: Return how many times `other` fits into `self`, with a fractional part.
    pub fn ratio(self, other: Duration) -> float {
        if other.nanos == 0 {
            throw DivisionByZeroError("cannot divide a duration by a zero duration")
        }
        return float(self.nanos) / float(other.nanos)
    }

    #: Return the span with its sign flipped.
    pub fn negate(self) -> Duration { return Duration(-self.nanos) }

    #: Return the span with its sign removed.
    pub fn absolute(self) -> Duration {
        if self.nanos < 0 { return Duration(-self.nanos) }
        return self
    }

    #: Whether the span is exactly zero.
    pub fn is_zero(self) -> bool { return self.nanos == 0 }

    #: Whether the span points backwards.
    pub fn is_negative(self) -> bool { return self.nanos < 0 }

    #: Order two spans by length, negative spans first.
    pub fn compare(self, other: Duration) -> int {
        if self.nanos < other.nanos { return -1 }
        if self.nanos > other.nanos { return 1 }
        return 0
    }

    #: Render the span for a human reader.
    #:
    #: ```
    #: Duration.from_nanos(1500).to_str()          # "1.5µs"
    #: Duration.from_millis(250.0).to_str()          # "250ms"
    #: Duration.from_seconds(90.0).to_str()        # "1m 30s"
    #: Duration.from_hours(25.0).to_str()          # "1d 1h 0m 0s"
    #: Duration.from_seconds(-1.5).to_str()        # "-1.5s"
    #: Duration.zero().to_str()                    # "0s"
    #: ```
    pub fn to_str(self) -> str {
        if self.nanos == 0 { return "0s" }
        let sign = if self.nanos < 0 { "-" } else { "" }
        let magnitude = if self.nanos < 0 { -self.nanos } else { self.nanos }
        if magnitude < _NANOS_PER_MICRO { return f"{sign}{magnitude}ns" }
        if magnitude < _NANOS_PER_MILLI {
            return sign + _scaled(magnitude, _NANOS_PER_MICRO, 3, "µs")
        }
        if magnitude < _NANOS_PER_SECOND {
            return sign + _scaled(magnitude, _NANOS_PER_MILLI, 6, "ms")
        }
        var rest = magnitude
        let days = rest // _NANOS_PER_DAY
        rest -= days * _NANOS_PER_DAY
        let hours = rest // _NANOS_PER_HOUR
        rest -= hours * _NANOS_PER_HOUR
        let minutes = rest // _NANOS_PER_MINUTE
        rest -= minutes * _NANOS_PER_MINUTE
        var parts: list[str] = []
        if days > 0 { parts.push(f"{days}d") }
        if parts.len() > 0 or hours > 0 { parts.push(f"{hours}h") }
        if parts.len() > 0 or minutes > 0 { parts.push(f"{minutes}m") }
        parts.push(_scaled(rest, _NANOS_PER_SECOND, 9, "s"))
        return sign + " ".join(parts)
    }

    fn __add__(self, other: Duration) -> Duration { return self.add(other) }

    fn __sub__(self, other: Duration) -> Duration { return self.sub(other) }

    fn __mul__(self, factor: float) -> Duration { return self.scale(factor) }

    fn __neg__(self) -> Duration { return self.negate() }

    fn __eq__(self, other: any) -> bool {
        if not isinstance(other, Duration) { return false }
        return self.nanos == other.to_nanos()
    }

    fn __lt__(self, other: Duration) -> bool { return self.nanos < other.to_nanos() }

    fn __le__(self, other: Duration) -> bool { return self.nanos <= other.to_nanos() }

    fn __hash__(self) -> int { return hash(self.nanos) }

    fn __str__(self) -> str { return self.to_str() }

    fn __repr__(self) -> str { return f"Duration({self.nanos})" }
}

fn _from_unit(value: float, unit: int, name: str) -> Duration {
    let nanos = value * unit
    if nanos > _NANOS_LIMIT_F or nanos < -_NANOS_LIMIT_F {
        throw OverflowError(f"{value} {name} does not fit in a Duration")
    }
    return Duration(int(__prim__.f64_round(nanos)))
}

fn _scaled(value: int, unit: int, width: int, suffix: str) -> str {
    let whole = value // unit
    let fraction = value - whole * unit
    if fraction == 0 { return f"{whole}{suffix}" }
    let digits = _trim_zeros(_pad(fraction, width))
    return f"{whole}.{digits}{suffix}"
}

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
