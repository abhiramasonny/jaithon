#: String algorithms that the built-in `str` methods do not cover.
#:
#: Every function treats a string as a sequence of Unicode scalar values, so all
#: indices and lengths agree with `str.len()`.
from std.str.builder import StringBuilder
from std.str.casing import to_camel, to_kebab, to_pascal, to_screaming_snake, to_snake, words
from std.str.convert import is_ascii, to_ascii, to_float, to_int
from std.str.distance import damerau_levenshtein, hamming, jaro, jaro_winkler, levenshtein
from std.str.distance import longest_common_subsequence, longest_common_substring
from std.str.escape import escape, escape_html, escape_regex, escape_shell, quote, unescape
from std.str.text import common_prefix, common_suffix, dedent, expand, indent, is_palindrome
from std.str.text import normalize_whitespace, repeat, rotate, shuffle_deterministic, wrap

export { StringBuilder }
export { to_camel, to_kebab, to_pascal, to_screaming_snake, to_snake, words }
export { is_ascii, to_ascii, to_float, to_int }
export { damerau_levenshtein, hamming, jaro, jaro_winkler, levenshtein }
export { longest_common_subsequence, longest_common_substring }
export { escape, escape_html, escape_regex, escape_shell, quote, unescape }
export { common_prefix, common_suffix, dedent, expand, indent, is_palindrome }
export { normalize_whitespace, repeat, rotate, shuffle_deterministic, wrap }
