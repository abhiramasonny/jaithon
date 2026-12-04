#: ROS logging: severities, hierarchical per-logger levels, once/throttle/skip_first/expression
#: variants, rcutils console formatting and colors from the environment, and the `/rosout` hook.
from std.io import stdout, stderr, open
from std.os import env
from std.time import monotonic_ns, realtime_ns

#: Log severities with rcutils' numeric levels (10 to 50; UNSET is 0).
pub enum Severity { UNSET, DEBUG, INFO, WARN, ERROR, FATAL }

let _LEVELS: list[int] = [0, 10, 20, 30, 40, 50]
let _NAMES: list[str] = ["UNSET", "DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
let _COLORS: list[str] = ["", "\u{1b}[32m", "", "\u{1b}[33m", "\u{1b}[31m", "\u{1b}[31m"]
let _BY_NAME: dict[str, Severity] = {
    "UNSET": Severity.UNSET,
    "DEBUG": Severity.DEBUG,
    "INFO": Severity.INFO,
    "WARN": Severity.WARN,
    "WARNING": Severity.WARN,
    "ERROR": Severity.ERROR,
    "FATAL": Severity.FATAL,
}

#: The rcutils number of a severity (DEBUG is 10, FATAL 50).
pub fn level_number(s: Severity) -> int { return _LEVELS[s.ordinal()] }

#: Parse `"info"`, `"WARN"`, `"20"` and the like.
pub fn parse_severity(text: str) -> Severity {
    let up = text.strip().upper()
    if _BY_NAME.has(up) { return _BY_NAME[up] }
    let n = up.to_int()
    if n != null {
        for i in 0.._LEVELS.len() { if _LEVELS[i] == n { return _BY_NAME[_NAMES[i]] } }
    }
    throw ValueError(f"unknown log severity '{text}'; use DEBUG, INFO, WARN, ERROR or FATAL")
}

const DEFAULT_FORMAT = "[{severity}] [{time}] [{name}]: {message}"

var _default_level: Severity = Severity.INFO
var _levels: dict[str, Severity] = {}
var _sink: any = null
var _rosout: dict[str, any] = {}
var _in_rosout = false
var _stdout_enabled = true
var _file: any = null
var _callsites: dict[str, list[int]] = {}

#: Set the level of loggers that have none of their own (and no ancestor with one).
pub fn set_default_level(level: Severity) -> void { _default_level = level }

#: The default logger level.
pub fn get_default_level() -> Severity { return _default_level }

#: Set the level of the logger called `name` (and the children that inherit it).
pub fn set_logger_level(name: str, level: Severity) -> void {
    if level == Severity.UNSET {
        _levels.remove(name)
    } else {
        _levels[name] = level
    }
}

#: The level set on `name` itself (`UNSET` when it has none), as rcutils reports it.
pub fn get_logger_level(name: str) -> Severity { return _levels.get(name) ?? Severity.UNSET }

#: The level that applies to `name`: its own, else the nearest dotted ancestor's, else the default.
pub fn get_effective_level(name: str) -> Severity {
    var n = name
    loop {
        if _levels.has(n) { return _levels[n] }
        let dot = n.rfind(".")
        if dot < 0 { return _default_level }
        n = n.slice(0, dot)
    }
    return _default_level
}

#: Also append every emitted record, formatted like the console without colors, to the file at
#: `path` (rcl_logging_spdlog's log file); `null` stops.
pub fn set_log_file(path: str?) -> void {
    if _file != null { _file.close() }
    _file = if path == null { null } else { open(path, "a") }
}

#: Route console output to `sink(severity, name, line)` instead of stderr; `null` restores stderr.
pub fn set_sink(sink: any) -> void { _sink = sink }

#: Turn console output on or off (`--disable-stdout-logs`).
pub fn set_console_enabled(enabled: bool) -> void { _stdout_enabled = enabled }

#: Send records of logger `name` and its children to `hook(severity, name, message, file, function, line, stamp_ns)`.
#: Nodes register their `/rosout` publisher here; `null` removes it.
pub fn set_rosout_hook(name: str, hook: any) -> void {
    if hook == null {
        _rosout.remove(name)
    } else {
        _rosout[name] = hook
    }
}

fn _rosout_for(name: str) -> any {
    var n = name
    loop {
        if _rosout.has(n) { return _rosout[n] }
        let dot = n.rfind(".")
        if dot < 0 { return null }
        n = n.slice(0, dot)
    }
    return null
}

fn _frame() -> (str, str, int) {
    let tb = __prim__.traceback()
    var i = tb.len() - 1
    while i >= 0 and tb[i].contains("/jairos/log.jai:") { i -= 1 }
    if i < 0 { return ("", "", 0) }
    let text: str = tb[i]
    let open = text.find(" (")
    if open < 0 { return ("", text, 0) }
    let function = text.slice(0, open)
    let loc = text.slice(open + 2, text.len() - 1)
    let parts = loc.split(":")
    if parts.len() < 3 { return (loc, function, 0) }
    let file = ":".join(parts.slice(0, parts.len() - 2))
    return (file, function, parts[parts.len() - 2].to_int() ?? 0)
}

fn _two(n: int, width: int) -> str {
    var s = str(n)
    while s.len() < width { s = "0" + s }
    return s
}

#: Render one console line with `format` (rcutils tokens: severity, name, message, time,
#: time_as_nanoseconds, date_time_with_ms, file_name, function_name, line_number).
pub fn format_line(
    format: str,
    severity: Severity,
    name: str,
    message: str,
    stamp_ns: int,
    file: str,
    function: str,
    line: int
) -> str {
    let secs = stamp_ns // 1_000_000_000
    let frac = stamp_ns - secs * 1_000_000_000
    var out = format
    out = out.replace("{severity}", _NAMES[severity.ordinal()])
    out = out.replace("{name}", name)
    out = out.replace("{time}", f"{secs}.{_two(frac, 9)}")
    out = out.replace("{time_as_nanoseconds}", str(stamp_ns))
    if out.contains("{date_time_with_ms}") {
        let day = secs % 86400
        out = out.replace(
            "{date_time_with_ms}",
            f"{_two(day // 3600, 2)}:{_two(day % 3600 // 60, 2)}:{_two(day % 60, 2)}.{_two(frac // 1_000_000, 3)}"
        )
    }
    out = out.replace("{file_name}", file)
    out = out.replace("{function_name}", function)
    out = out.replace("{line_number}", str(line))
    return out.replace("{message}", message)
}

fn _colorize() -> bool {
    let v = env("RCUTILS_COLORIZED_OUTPUT")
    return v != null and v == "1"
}

#: Emit one record for logger `name`, after level filtering. Writes the console line and passes
#: the record to the `/rosout` hook of the node that owns the logger.
pub fn emit(severity: Severity, name: str, message: str) -> void {
    if level_number(severity) < level_number(get_effective_level(name)) { return }
    let stamp = realtime_ns()
    let (file, function, line) = _frame()
    if _stdout_enabled or _file != null {
        var text = format_line(
            env("RCUTILS_CONSOLE_OUTPUT_FORMAT") ?? DEFAULT_FORMAT,
            severity,
            name,
            message,
            stamp,
            file,
            function,
            line
        )
        if _file != null { _file.write(text + "\n") }
        if _stdout_enabled {
            if _colorize() and _COLORS[severity.ordinal()] != "" {
                text = _COLORS[severity.ordinal()] + text + "\u{1b}[0m"
            }
            if _sink != null {
                _sink(severity, name, text)
            } elif env("RCUTILS_LOGGING_USE_STDOUT") == "1" {
                stdout.write(text + "\n")
                if env("RCUTILS_LOGGING_BUFFERED_STREAM") != "1" { stdout.flush() }
            } else {
                stderr.write(text + "\n")
                if env("RCUTILS_LOGGING_BUFFERED_STREAM") == "0" or
                    env("RCUTILS_LOGGING_BUFFERED_STREAM") == null {
                    stderr.flush()
                }
            }
        }
    }
    let hook = _rosout_for(name)
    if hook != null and not _in_rosout {
        _in_rosout = true
        try {
            hook(severity, name, message, file, function, line, stamp)
        } finally {
            _in_rosout = false
        }
    }
}

#: A named logger. Children are `parent.child` and inherit the parent's level unless given one.
pub class Logger {
    #: The dotted logger name (a node's logger is named after the node, namespace dots-separated).
    pub let name: str

    pub fn init(self, name: str) { self.name = name }

    #: The logger `name.suffix`.
    pub fn get_child(self, suffix: str) -> Logger { return Logger(f"{self.name}.{suffix}") }

    #: Give this logger its own level.
    pub fn set_level(self, level: Severity) -> void { set_logger_level(self.name, level) }

    #: The level in force for this logger.
    pub fn get_effective_level(self) -> Severity { return get_effective_level(self.name) }

    #: Would a record of `severity` be emitted?
    pub fn is_enabled_for(self, severity: Severity) -> bool {
        return level_number(severity) >= level_number(get_effective_level(self.name))
    }

    #: Log `message` at `severity`. `once` logs only the first time this call site runs,
    #: `skip_first` skips the first, `throttle_duration_sec` logs at most once per period (steady
    #: clock), and `condition` must be true. Returns whether the record was emitted.
    pub fn log(
        self,
        message: any,
        severity: Severity,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        if not condition or not self.is_enabled_for(severity) { return false }
        if once or skip_first or throttle_duration_sec > 0.0 {
            let (file, function, line) = _frame()
            let key = f"{self.name}|{file}|{function}|{line}|{once}|{skip_first}|{throttle_duration_sec}"
            let state = _callsites.get(key) ?? [0, 0]
            state[0] += 1
            _callsites[key] = state
            if once and state[0] > 1 { return false }
            if skip_first and state[0] == 1 { return false }
            if throttle_duration_sec > 0.0 {
                let now = monotonic_ns()
                if state[1] != 0 and now - state[1] < int(throttle_duration_sec * 1e9) {
                    return false
                }
                state[1] = now
            }
        }
        emit(severity, self.name, str(message))
        return true
    }

    #: Log at DEBUG (see `log` for the options).
    pub fn debug(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.DEBUG, once, skip_first, throttle_duration_sec, condition)
    }

    #: Log at INFO.
    pub fn info(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.INFO, once, skip_first, throttle_duration_sec, condition)
    }

    #: Log at WARN.
    pub fn warn(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.WARN, once, skip_first, throttle_duration_sec, condition)
    }

    #: rclpy's alias of `warn`.
    pub fn warning(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.WARN, once, skip_first, throttle_duration_sec, condition)
    }

    #: Log at ERROR.
    pub fn error(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.ERROR, once, skip_first, throttle_duration_sec, condition)
    }

    #: Log at FATAL.
    pub fn fatal(
        self,
        message: any,
        once: bool = false,
        skip_first: bool = false,
        throttle_duration_sec: float = 0.0,
        condition: bool = true
    ) -> bool {
        return self.log(message, Severity.FATAL, once, skip_first, throttle_duration_sec, condition)
    }
}

#: The logger called `name` (rclpy's `get_logger`).
pub fn get_logger(name: str) -> Logger { return Logger(name) }

#: Forget once/throttle/skip_first call-site state (for tests).
pub fn reset_callsites() -> void { _callsites = {} }
