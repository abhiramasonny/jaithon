#: A small argparse for `jros` verbs: flags, valued options, positionals, `-h`, and argparse's
#: usage errors (printed to stderr, exit code 2).
from std.io import stderr

class _Opt {
    pub let names: list[str]
    pub let dest: str
    pub let kind: str
    pub let default: any
    pub let help: str
    pub let metavar: str

    fn init(self, names: list[str], dest: str, kind: str, default: any, help: str, metavar: str) {
        self.names = names
        self.dest = dest
        self.kind = kind
        self.default = default
        self.help = help
        self.metavar = metavar
    }
}

class _Pos {
    pub let name: str
    pub let required: bool
    pub let many: bool
    pub let help: str

    fn init(self, name: str, required: bool, many: bool, help: str) {
        self.name = name
        self.required = required
        self.many = many
        self.help = help
    }
}

#: Print `text` to standard error.
pub fn eprint(text: str) -> void {
    stderr.write(text + "\n")
    stderr.flush()
}

#: One verb's options. `parse` returns the values by destination, or null after `-h` (status 0)
#: or a usage error (status 2); `status` then holds the exit code.
pub class Parser {
    pub let prog: str
    pub let description: str
    pub var status: int
    var opts: list[_Opt]
    var pos: list[_Pos]

    pub fn init(self, prog: str, description: str = "") {
        self.prog = prog
        self.description = description
        self.status = 0
        self.opts = []
        self.pos = []
    }

    #: A boolean flag such as `"-t --show-types"`.
    pub fn flag(self, names: str, dest: str, help: str = "") -> Parser {
        self.opts.push(_Opt(names.split(" "), dest, "flag", false, help, ""))
        return self
    }

    #: An option taking one value; `default` when absent.
    pub fn value(
        self,
        names: str,
        dest: str,
        default: any = null,
        help: str = "",
        metavar: str = ""
    ) -> Parser {
        self.opts.push(_Opt(names.split(" "), dest, "value", default, help, metavar))
        return self
    }

    #: An option that may repeat or take several values; collected into a list.
    pub fn many(self, names: str, dest: str, help: str = "", metavar: str = "") -> Parser {
        self.opts.push(_Opt(names.split(" "), dest, "many", [], help, metavar))
        return self
    }

    #: An option that may repeat, one value each time; collected into a list.
    pub fn append(self, names: str, dest: str, help: str = "", metavar: str = "") -> Parser {
        self.opts.push(_Opt(names.split(" "), dest, "append", [], help, metavar))
        return self
    }

    #: A positional argument; `many` takes every remaining positional.
    pub fn positional(
        self,
        name: str,
        required: bool = true,
        many: bool = false,
        help: str = ""
    ) -> Parser {
        self.pos.push(_Pos(name, required, many, help))
        return self
    }

    #: The one-line usage text.
    pub fn usage(self) -> str {
        var parts: list[str] = [f"usage: {self.prog} [-h]"]
        for o in self.opts {
            let shown = if o.kind == "flag" {
                o.names[0]
            } else {
                f"{o.names[0]} {self._metavar(o)}"
            }
            parts.push(f"[{shown}]")
        }
        for p in self.pos {
            if p.many {
                parts.push(f"[{p.name} ...]")
            } elif p.required {
                parts.push(p.name)
            } else {
                parts.push(f"[{p.name}]")
            }
        }
        return " ".join(parts)
    }

    fn _metavar(self, o: _Opt) -> str {
        if not o.metavar.is_empty() { return o.metavar }
        return o.dest.upper()
    }

    #: The `-h` text.
    pub fn help(self) -> str {
        var lines: list[str] = [self.usage(), ""]
        if not self.description.is_empty() {
            lines.push(self.description)
            lines.push("")
        }
        if self.pos.len() > 0 {
            lines.push("positional arguments:")
            for p in self.pos { lines.push(f"  {p.name.pad_right(22)}{p.help}") }
            lines.push("")
        }
        lines.push("options:")
        lines.push(f"  {"-h, --help".pad_right(22)}show this help message and exit")
        for o in self.opts {
            let label = if o.kind == "flag" {
                ", ".join(o.names)
            } else {
                ", ".join(o.names.map(|n| f"{n} {self._metavar(o)}"))
            }
            if label.len() >= 22 {
                lines.push(f"  {label}")
                lines.push(f"  {"".pad_right(22)}{o.help}")
            } else {
                lines.push(f"  {label.pad_right(22)}{o.help}")
            }
        }
        return "\n".join(lines)
    }

    #: Report a usage error the way argparse does and set status 2.
    pub fn error(self, message: str) -> void {
        eprint(self.usage())
        eprint(f"{self.prog}: error: {message}")
        self.status = 2
    }

    fn _find(self, name: str) -> _Opt? {
        for o in self.opts {
            if o.names.contains(name) { return o }
        }
        return null
    }

    fn _is_option(self, a: str) -> bool {
        if not a.starts_with("-") or a == "-" { return false }
        let eq = a.find("=")
        let name = if a.starts_with("--") and eq > 0 { a.slice(0, eq) } else { a }
        if self._find(name) != null or a == "-h" or a == "--help" or a == "--" { return true }
        return not _is_number(a)
    }

    #: Parse `args`; null when the caller should return `status`.
    pub fn parse(self, args: list[str]) -> dict[str, any]? {
        var out: dict[str, any] = {}
        for o in self.opts {
            out[o.dest] = if o.kind == "many" or o.kind == "append" { [] } else { o.default }
        }
        var positionals: list[str] = []
        var i = 0
        var only_positional = false
        while i < args.len() {
            let a = args[i]
            i += 1
            if only_positional or not self._is_option(a) {
                positionals.push(a)
                continue
            }
            if a == "--" {
                only_positional = true
                continue
            }
            if a == "-h" or a == "--help" {
                print(self.help())
                self.status = 0
                return null
            }
            var name = a
            var inline: str? = null
            let eq = a.find("=")
            if a.starts_with("--") and eq > 0 {
                name = a.slice(0, eq)
                inline = a.slice(eq + 1, a.len())
            }
            let o = self._find(name)
            if o == null {
                self.error(f"unrecognized arguments: {a}")
                return null
            }
            if o.kind == "flag" {
                out[o.dest] = true
                continue
            }
            if inline != null {
                if o.kind == "many" or o.kind == "append" {
                    out[o.dest].push(inline)
                } else {
                    out[o.dest] = inline
                }
                continue
            }
            if i >= args.len() or self._is_option(args[i]) {
                self.error(f"argument {"/".join(o.names)}: expected one argument")
                return null
            }
            if o.kind == "append" {
                out[o.dest].push(args[i])
                i += 1
            } elif o.kind == "many" {
                while i < args.len() and not self._is_option(args[i]) {
                    out[o.dest].push(args[i])
                    i += 1
                }
            } else {
                out[o.dest] = args[i]
                i += 1
            }
        }
        var k = 0
        for p in self.pos {
            if p.many {
                out[p.name] = positionals.slice(k, positionals.len())
                k = positionals.len()
                continue
            }
            if k < positionals.len() {
                out[p.name] = positionals[k]
                k += 1
            } elif p.required {
                let missing = self.pos.filter(|q| q.required and not out.has(q.name)).map(
                    |q| q.name
                )
                self.error(f"the following arguments are required: {", ".join(missing)}")
                return null
            } else {
                out[p.name] = null
            }
        }
        if k < positionals.len() {
            self.error(
                f"unrecognized arguments: {" ".join(positionals.slice(k, positionals.len()))}"
            )
            return null
        }
        return out
    }
}

fn _is_number(text: str) -> bool {
    if text.len() < 2 or not text.starts_with("-") { return false }
    let c = text.slice(1, 2)
    return "0123456789.".contains(c)
}

#: The sub-verb table helper: run `table[args[0]]` with the rest, or print the verb list and
#: return 2 (argparse's "invalid choice" for unknown ones; 0 for `-h`).
pub fn dispatch(prog: str, args: list[str], table: dict[str, any], help: dict[str, str]) -> int {
    if args.len() == 0 or args[0] == "-h" or args[0] == "--help" {
        let indent = " " * (prog.len() + 7)
        var lines: list[str] = [
            f"usage: {prog} [-h]",
            f"{indent}Call `{prog} <command> -h` for more detailed usage. ...",
            "",
            "options:",
            "  -h, --help            show this help message and exit",
            "",
            "Commands:",
        ]
        var width = 0
        for name in table.keys() { width = max(width, name.len()) }
        for name in sorted(table.keys()) {
            lines.push(f"  {name.pad_right(width)}  {help.get(name) ?? ""}")
        }
        lines.push("")
        lines.push(f"  Call `{prog} <command> -h` for more detailed usage.")
        print("\n".join(lines))
        return if args.len() == 0 { 2 } else { 0 }
    }
    let f = table.get(args[0])
    if f == null {
        eprint(f"usage: {prog} [-h] Call `{prog} <command> -h` for more detailed usage. ...")
        let choices = ", ".join(sorted(table.keys()).map(|n| f"'{n}'"))
        eprint(
            f"{prog}: error: argument Call `{prog} <command> -h` for more detailed usage.: invalid choice: '{args[0]}' (choose from {choices})"
        )
        return 2
    }
    return f(args.slice(1, args.len()))
}

#: Add the discovery options every graph verb accepts (`--spin-time`, `-s/--use-sim-time`,
#: `--no-daemon`); jaiROS discovery is immediate, so they are accepted and ignored.
pub fn discovery(p: Parser) -> Parser {
    p.value(
        "--spin-time",
        "spin_time",
        help: "Spin time in seconds to wait for discovery (ignored: discovery is immediate)"
    )
    p.flag("-s --use-sim-time", "use_sim_time", help: "Enable ROS simulation time (ignored here)")
    p.flag(
        "--no-daemon",
        "no_daemon",
        help: "Do not spawn nor use an already running daemon (jaiROS has none)"
    )
    return p
}

#: Expand a topic name given on the command line (`chatter` is `/chatter`).
pub fn expand(name: str) -> str {
    if name.starts_with("/") { return name }
    if name.starts_with("~/") { return "/" + name.slice(2, name.len()) }
    return "/" + name
}
