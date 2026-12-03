#: The `$(name args...)` substitution syntax of ROS 2 XML and YAML launch files: parsing into `Sub`
#: values and the truth rules conditions use.
from .model import Sub, SubCall, LaunchError

#: Every substitution name the planner resolves.
pub let SUBSTITUTIONS: list[str] = [
    "var",
    "arg",
    "env",
    "optenv",
    "find-pkg-share",
    "find-pkg-prefix",
    "find-exec",
    "exec-in-package",
    "dirname",
    "filename",
    "command",
    "eval",
    "anon",
    "not",
    "and",
    "or",
    "equals",
    "not-equals",
    "ros-log-dir",
    "launch-log-dir",
    "param",
    "path-join",
    "concat",
]

class _Reader {
    pub let text: str
    pub let where: str
    pub var pos: int

    pub fn init(self, text: str, where: str) {
        self.text = text
        self.where = where
        self.pos = 0
    }

    pub fn at_end(self) -> bool { return self.pos >= self.text.len() }

    pub fn peek(self) -> str { return if self.at_end() { "" } else { self.text[self.pos] } }

    pub fn starts_call(self) -> bool {
        return self.pos + 1 < self.text.len() and
            self.text[self.pos] == "$" and
            self.text[self.pos + 1] == "("
    }

    pub fn fail(self, why: str) -> LaunchError {
        let at = if self.where == "" { "" } else { self.where + ": " }
        return LaunchError([f"{at}{why} in substitution text '{self.text}'"])
    }
}

fn _push_text(parts: list[any], text: str) -> void {
    if text == "" { return }
    if parts.len() > 0 and parts[parts.len() - 1] is str {
        parts[parts.len() - 1] = parts[parts.len() - 1] + text
    } else {
        parts.push(text)
    }
}

fn _call(r: _Reader) -> SubCall {
    r.pos += 2
    var name = ""
    while not r.at_end() and not [" ", "\t", "\n", ")"].contains(r.peek()) {
        name = name + r.peek()
        r.pos += 1
    }
    if name == "" { throw r.fail("a substitution needs a name, as in $(var x)") }
    if not SUBSTITUTIONS.contains(name) {
        throw r.fail(f"unknown substitution '{name}'; known: {', '.join(SUBSTITUTIONS)}")
    }
    var args: list[Sub] = []
    loop {
        while not r.at_end() and [" ", "\t", "\n"].contains(r.peek()) { r.pos += 1 }
        if r.at_end() { throw r.fail(f"$({name} ...) is missing its closing parenthesis") }
        if r.peek() == ")" {
            r.pos += 1
            break
        }
        args.push(_argument(r))
    }
    return SubCall(name, args)
}

fn _argument(r: _Reader) -> Sub {
    var parts: list[any] = []
    while not r.at_end() {
        let c = r.peek()
        if c == " " or c == "\t" or c == "\n" or c == ")" { break }
        if r.starts_call() {
            parts.push(_call(r))
        } elif c == "'" or c == "\"" {
            r.pos += 1
            var closed = false
            while not r.at_end() {
                if r.peek() == c {
                    r.pos += 1
                    closed = true
                    break
                }
                if r.starts_call() {
                    parts.push(_call(r))
                } else {
                    _push_text(parts, r.peek())
                    r.pos += 1
                }
            }
            if not closed { throw r.fail(f"unterminated {c}quoted{c} argument") }
        } else {
            _push_text(parts, c)
            r.pos += 1
        }
    }
    return Sub(parts)
}

#: Parse `text` with `$(...)` substitutions into a `Sub`; `where` (such as `file:line`) prefixes
#: errors.
pub fn parse_sub(text: str, where: str = "") -> Sub {
    let r = _Reader(text, where)
    var parts: list[any] = []
    while not r.at_end() {
        if r.starts_call() {
            parts.push(_call(r))
        } elif r.peek() == "\\" and r.pos + 1 < text.len() and text[r.pos + 1] == "$" {
            _push_text(parts, "$")
            r.pos += 2
        } else {
            _push_text(parts, r.peek())
            r.pos += 1
        }
    }
    return Sub(parts)
}

#: The truth value of a resolved condition string, as ROS reads it: `true`/`1` and `false`/`0`
#: in any case; anything else is an error naming `what`.
pub fn truth(value: str, what: str) -> bool {
    let v = value.strip().lower()
    if v == "true" or v == "1" { return true }
    if v == "false" or v == "0" { return false }
    throw LaunchError([f"{what}: '{value}' is not a boolean; use true, false, 1 or 0"])
}
