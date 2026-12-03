#: tf2 exception types, named and worded as in ROS 2 Jazzy.

#: Base class of every tf2 failure.
pub class TransformException extends Error {
    pub fn init(self, message: str) { Error.init(self, message) }
}

#: A frame passed to a lookup is unknown to the buffer.
pub class LookupException extends TransformException {
    pub fn init(self, message: str) { Error.init(self, message) }
}

#: The two frames exist but are not in the same tree.
pub class ConnectivityException extends TransformException {
    pub fn init(self, message: str) { Error.init(self, message) }
}

#: The requested time lies outside the data held for a frame.
pub class ExtrapolationException extends TransformException {
    pub fn init(self, message: str) { Error.init(self, message) }
}

#: A frame id was empty or began with a slash.
pub class InvalidArgumentException extends TransformException {
    pub fn init(self, message: str) { Error.init(self, message) }
}

#: A wait for a transform ran out of time.
pub class TimeoutException extends TransformException {
    pub fn init(self, message: str) { Error.init(self, message) }
}
