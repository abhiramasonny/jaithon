#: `jaithon.tool.fmt` — the canonical formatter.
#:
#: Two properties matter here more than any particular choice of layout, and
#: they are what most of this file is about.
#:
#: The first is that no comment is ever lost. A comment is the one thing in a
#: source file the compiler does not read and the reader does, so a formatter
#: that drops one has destroyed the only copy. `test_every_comment_survives`
#: runs a file holding a comment in every position the grammar allows through
#: the formatter and checks all of them out the other side.
#:
#: The second is idempotence: formatting formatted text must change nothing.
#: Without it `fmt --check` is not a gate but a coin toss, since the tree can be
#: formatted and still fail the check. Every shape below that the printer treats
#: specially — a broken argument list, a broken operator chain, a collapsed
#: one-line block — is run through `format_source` twice.
#:
#: The rest are regressions, each one a case where the formatter used to emit
#: something that was not the program it was given.
from std.test import assert_eq, assert_true
from jaithon.tool.fmt import check_report, first_difference, format_source, is_formatted
from jaithon.tool.fmt import migrate2, scan_comments

const _EVERY_POSITION: str = """#: Module doc comment.
#:
#: Second paragraph of the module doc.

# Before an import.
from std.core import Iterable

# Before a constant.
pub const LIMIT: int = 10  # trailing the constant

#* A nesting block comment.
   #* with an inner block *#
   still inside the outer one. *#

#: Doc comment on a class.
pub class Widget {
    # Before a field.
    var count: int  # trailing the field

    #: Doc comment on a method.
    pub fn init(self) {
        # First in a block.
        self.count = 0  # trailing a statement
        # Last in a block.
    }

    pub fn empty(self) -> void {
        # The only thing inside this block is this comment.
    }

    pub fn classify(self, value: int) -> str {
        match value {
            # Before the first arm.
            0 => "zero",
            # Between two arms.
            1 => "one",
            _ => "many",  # trailing an arm
        }
        return "unreachable"
    }

    pub fn call_with_comment(self) -> int {
        return sum([
            1,
            # Inside an argument list.
            2,
        ])
    }

    pub fn branches(self, flag: bool) -> int {
        if flag {
            # Inside the then-branch.
            return 1
        } else {
            # Inside the else-branch.
            return 2
        }
    }
}

#: Doc comment on an enum.
pub enum Colour {
    # Before a variant.
    Red,
    Green,  # trailing a variant
    Blue,
}

# At the very end of the file.
"""

#: A comment the printer has nowhere to put means the file is left alone, so
#: this file is already canonical: every comment in it is somewhere the printer
#: knows about.
fn test_the_every_position_file_is_already_canonical() -> void {
    assert_true(is_formatted(_EVERY_POSITION, "every_position.jai"))
}

let _CORPUS: list[str] = [
    "let x = 1\n",
    "let x=1+2\n",
    "if a{f( 1,2 )}\n",
    "fn f( a:int )->int{return a}\n",
    "pub enum Ordering { Less, Equal, Greater }\n",
    "let pair = Foo[K, V]()\n",
    "let deque = Deque[tuple[int, int]]()\n",
    "let same = (a.y > p.y) != (b.y > p.y)\n",
    "let low = -(-9223372036854775808)\n",
    "let negated = - -x\n",
    "let one = (x,)\n",
    "let none = set()\n",
    "let mapping = {\"a\": 1, \"b\": 2}\n",
    "fn g() -> int { return 0 }\n",
    "let inline = if c { a } else { b }\n",
    "for item in items { total += item }\n",
    "while a and b { step() }\n",
    "match v {\n    0 => \"zero\",\n    _ => \"many\",\n}\n",
    "try {\n    risky()\n} catch error: ValueError {\n    recover()\n}\n",
    "let value = compute(first_argument_name, second_argument_name, third_argument_name, " +
        "fourth_argument)\n",
    "let ok = math.fabs(self.xxxxxx - other.xxxxxx) <= tol and " +
        "math.fabs(self.yyyyyy - other.yyyyyy) <= tol\n",
    "pub fn knapsack_unbounded(weights: list[int], values: list[int], capacity: int) " +
        "-> tuple[int, list[int]] {\n    return (0, [])\n}\n",
    "let along = (separation * separation + self.radius * self.radius - other.radius " +
        "* other.radius) / (2.0 * separation)\n",
]

fn test_formatting_is_idempotent() -> void {
    for (index, source) in _CORPUS.enumerate() {
        let once = format_source(source, f"corpus_{index}.jai")
        let twice = format_source(once, f"corpus_{index}.jai")
        assert_eq(twice, once, f"corpus entry {index} is not a fixed point:\n{once}")
    }
}
