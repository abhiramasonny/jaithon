# A module the qualified-name tests reach only through an alias.
pub class Node {
    pub var name: str
    pub var rosout: bool

    pub fn init(self, name: str, enable_rosout: bool = true) -> void {
        self.name = name
        self.rosout = enable_rosout
    }

    pub fn describe(self) -> str { return f"node {self.name}" }
}

pub class Publisher[T] {
    pub var topic: str

    pub fn init(self, topic: str) -> void { self.topic = topic }
}

pub trait Named {
    fn label(self) -> str
}

pub class RosError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

pub class Time {
    pub var sec: int

    pub fn init(self, sec: int) -> void { self.sec = sec }
}

pub fn time_as_any(sec: int) -> any { return Time(sec) }

pub fn seconds(t: Time) -> int { return t.sec }

pub fn init(offset: int = 0) -> int { return 40 + offset }
