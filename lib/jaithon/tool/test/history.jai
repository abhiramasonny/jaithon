from std.io import Path
from .options import _Options

#: How long each test file took last time, and whether it had to run in a
#: process of its own, kept beside the files in `__jaicache__/test_times`.
#:
#: Only a hint: it orders the work, never what is reported. Starting the
#: longest file first keeps it off the end of the run, where it would leave
#: every other core idle; and a file already known to load a native framework
#: skips the forked attempt that would only exit with _NEEDS_EXEC.
pub class _History {
    var times: dict[str, int]
    #: Files that loaded a native framework, each with the number of runs
    #: since a forked child last proved it: they skip the fork until that
    #: reaches _EXEC_RECHECK, so a file that stops needing a framework goes
    #: back to forking instead of being spawned forever.
    var exec_only: dict[str, int]
    var dirs: dict[str, bool]
    #: `test_times`, or `doc_times` for `--doc`: a doc run times other work.
    var name: str
    #: A filtered run times only part of each file, and a forked child that
    #: finished may just have skipped the test that loads a framework. Such a
    #: run only adds what it learns about frameworks; it used to overwrite the
    #: record with near-zero times and lose the slowest-first order.
    var partial: bool

    pub fn init(self) {
        self.times = {}
        self.exec_only = {}
        self.dirs = {}
        self.name = "test_times"
        self.partial = false
    }

    pub static fn load(paths: list[str], options: _Options) -> _History {
        let history = _History()
        if options.doc { history.name = "doc_times" }
        history.partial = options.filter is not null
        for path in paths {
            let dir = Path(path).parent().text
            if dir in history.dirs { continue }
            history.dirs[dir] = false
            try {
                let file = Path(history.file_of(dir))
                if not file.exists() { continue }
                for line in file.read_text().split("\n") {
                    let fields = line.split("\t")
                    if fields.len() != 3 { continue }
                    let full = dir + "/" + fields[2]
                    history.times[full] = int(fields[0])
                    let flag = fields[1]
                    if flag.starts_with("x") {
                        history.exec_only[full] = if flag.len() > 1 { int(flag[1:]) } else { 0 }
                    }
                }
            } catch _error: Error {
            }
        }
        return history
    }

    fn file_of(self, dir: str) -> str {
        return Path(dir).join("__jaicache__").join(self.name).text
    }

    #: Path indexes, longest recorded first; files with no record keep their
    #: place ahead of every recorded one, so a first run is in path order.
    pub fn slowest_first(self, paths: list[str]) -> list[int] {
        let unknown: list[int] = []
        let by_time: dict[int, list[int]] = {}
        for index in 0..paths.len() {
            let took = self.times.get(_History.key(paths[index]))
            if took is null {
                unknown.push(index)
                continue
            }
            let same = by_time.get(took)
            if same is null { by_time[took] = [index] } else { same.push(index) }
        }
        let order = unknown
        let times = by_time.keys().sorted()
        var at = times.len() - 1
        while at >= 0 {
            order.extend(by_time[times[at]])
            at -= 1
        }
        return order
    }

    pub fn needs_exec(self, path: str) -> bool {
        let runs = self.exec_only.get(_History.key(path))
        return runs is not null and runs < _EXEC_RECHECK
    }

    #: Built the same way from a path as from a record, so the two always
    #: match however the path was spelled (`a//b`, `./a`).
    static fn key(path: str) -> str {
        let file = Path(path)
        return file.parent().text + "/" + file.name()
    }

    pub fn record_time(self, path: str, nanos: int) -> void {
        if self.partial { return }
        self.times[_History.key(path)] = nanos
        self.touch(path)
    }

    #: Its forked child exited with _NEEDS_EXEC: proof it needs a fresh process.
    pub fn needed_exec(self, path: str) -> void {
        self.exec_only[_History.key(path)] = 0
        self.touch(path)
    }

    #: Spawned without trying a fork, on the strength of the record alone.
    pub fn spawned_on_record(self, path: str) -> void {
        let key = _History.key(path)
        self.exec_only[key] = (self.exec_only.get(key) ?? 0) + 1
        self.touch(path)
    }

    #: Its forked child ran to the end without loading a framework.
    pub fn forked(self, path: str) -> void {
        let key = _History.key(path)
        if self.partial or key not in self.exec_only { return }
        self.exec_only.remove(key)
        self.touch(path)
    }

    fn touch(self, path: str) -> void { self.dirs[Path(path).parent().text] = true }

    #: Rewrite each directory's record that this run touched. Written to a
    #: temporary name and renamed over, so a concurrent run reads either the
    #: old record or the new one.
    pub fn save(self) -> void {
        for (dir, touched) in self.dirs.items() {
            if not touched { continue }
            let lines: list[str] = []
            for (key, nanos) in self.times.items() {
                if not key.starts_with(dir + "/") { continue }
                let name = key[dir.len() + 1:]
                if name.contains("/") { continue }
                let runs = self.exec_only.get(key)
                let flag = if runs is null { "-" } else { f"x{runs}" }
                lines.push(f"{nanos}\t{flag}\t{name}")
            }
            try {
                let cache = Path(dir).join("__jaicache__")
                cache.mkdir(false, true)
                let target = self.file_of(dir)
                let staging = target + "." + str(__prim__.time_wall())
                Path(staging).write_text("\n".join(lines.sorted()) + "\n")
                __prim__.io_rename(staging, target)
            } catch _error: Error {
            }
        }
    }
}

#: How many runs a file recorded as needing a fresh process is spawned
#: straight away before a fork is tried again. A wasted fork costs a fraction
#: of a second; a stale record costs a spawn's start-up on every run.
const _EXEC_RECHECK: int = 16
