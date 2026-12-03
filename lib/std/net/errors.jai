#: The errors `std.net` raises, each carrying the raw `errno` and the
#: operating system's text for it.
#:
#: Each is a direct subclass of `OSError`: `super` does not yet chain through
#: two user-defined classes, so there is no shared `NetError` base to catch.

#: A failed network call. `errno` is the C error number, 0 when unknown.
pub class NetError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    #: Record `message` and the C error number `errno`.
    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

#: The call would have blocked on a non-blocking socket (`EAGAIN`).
pub class WouldBlockError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

#: A timeout expired before the call finished.
pub class TimeoutError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

#: The peer refused, reset or aborted the connection, or the pipe is broken.
pub class ConnectionError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

#: An address is in use, unavailable or could not be resolved.
pub class AddressError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

#: Raise the error that matches `code`, a negative `-errno` from a native.
pub fn fail(code: int, what: str) -> void {
    let number = -code
    let text = f"{what}: {__prim__.net_strerror(number)} (errno {number})"
    let kind = __prim__.net_error_kind(number)
    if kind == 1 { throw WouldBlockError(text, number) }
    if kind == 2 { throw TimeoutError(text, number) }
    if kind == 3 { throw ConnectionError(text, number) }
    if kind == 4 { throw AddressError(text, number) }
    throw NetError(text, number)
}

#: Return `code` unchanged, or raise when it is a negative `-errno`.
pub fn check(code: int, what: str) -> int {
    if code < 0 { fail(code, what) }
    return code
}

#: Whether `code` means "nothing yet": would block, or timed out.
pub fn is_retry(code: int) -> bool {
    let kind = __prim__.net_error_kind(-code)
    return kind == 1 or kind == 2
}

#: Convert seconds (`null` or negative means forever) to nanoseconds.
pub fn to_ns(timeout: float?) -> int {
    let seconds = timeout ?? -1.0
    if seconds < 0.0 { return -1 }
    return int(seconds * 1000000000.0)
}
