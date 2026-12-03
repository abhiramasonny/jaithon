# A second module declaring its own `Time`, for the same-name identity tests.
pub class Time {
    pub var nsec: int

    pub fn init(self, nsec: int) -> void { self.nsec = nsec }
}

pub fn time_as_any(nsec: int) -> any { return Time(nsec) }
