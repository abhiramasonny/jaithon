#: `jros launch`, `jros run` and `jros pkg`: launch files and apps, package executables and the
#: package index.

#: `jros launch <package> <file> [arg:=value ...]` or `jros launch <path> [arg:=value ...]`.
pub fn main_launch(args: list[str]) -> int {
    print("jros launch: not implemented yet")
    return 1
}

#: `jros run <package> <executable> [args ...]`.
pub fn main_run(args: list[str]) -> int {
    print("jros run: not implemented yet")
    return 1
}

#: `jros pkg <list|prefix|executables|xml|create>`.
pub fn main_pkg(args: list[str]) -> int {
    print("jros pkg: not implemented yet")
    return 1
}
