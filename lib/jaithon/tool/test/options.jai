from jaithon.tool.args import Arguments

pub class _Options {
    pub var verbose: bool
    pub var doc: bool
    pub var filter: str?
    pub var paths: list[str]
    pub var usage_error: str?
    #: How many files to run at once. 0 means "pick one per core"; 1 keeps the
    #: old single-process behaviour, which is what a worker runs under.
    pub var jobs: int
    #: Set on a worker. It runs exactly one file and prints its results as
    #: `@@R` lines for the parent to parse, with no file line and no summary.
    pub var shard: bool

    pub fn init(self) {
        self.verbose = false
        self.doc = false
        self.filter = null
        self.paths = []
        self.usage_error = null
        self.jobs = 0
        self.shard = false
    }

    pub static fn parse(args: list[str]) -> _Options {
        let options = _Options()
        let reader = Arguments(args)
        loop {
            let argument = reader.next()
            if argument is null { break }
            if not argument.is_flag() {
                options.paths.push(argument.text)
                continue
            }
            if argument.name == "--filter" or argument.name == "-k" {
                let value = reader.value_of(argument)
                if value is null { break }
                options.filter = value
            } elif argument.name == "--verbose" or argument.name == "-v" {
                if reader.is_bare(argument) { options.verbose = true }
            } elif argument.name == "--doc" {
                if reader.is_bare(argument) { options.doc = true }
            } elif argument.name == "--jobs" or argument.name == "-j" {
                let value = reader.value_of(argument)
                if value is null { break }
                options.jobs = int(value)
            } elif argument.name == "--_shard" {
                if reader.is_bare(argument) { options.shard = true }
            } else {
                reader.unknown(argument)
            }
        }
        options.usage_error = reader.error
        if options.paths.len() == 0 {
            options.paths = if options.doc { ["lib"] } else { ["tests"] }
        }
        return options
    }
}
