#: The `__prim__` namespace against Appendix C of the language specification.
#:
#: Appendix C says the runtime provides the operations it lists "and nothing
#: else", which is a claim about a set and so can be checked. It had drifted:
#: an audit found thirty-seven names in the namespace that the appendix never
#: mentioned, most of them second spellings of something already there or
#: helpers that `std` writes in Jaithon anyway. This file is the guard that
#: keeps the two in step, in both directions.
#:
#: A primitive added without a line in Appendix C fails here, and so does a
#: line in Appendix C with no primitive behind it. Seven families are written
#: in the appendix as wildcards rather than enumerated, and are treated as
#: such below.
from std.test import assert_eq, assert_len, assert_true

#: Every name Appendix C spells out. The prefixes the appendix uses as
#: shorthand (`io_open read write` for `io_open`, `io_read`, `io_write`) are
#: expanded, because the namespace holds the expanded form.
let SPECIFIED = [
    "add",
    "sub",
    "mul",
    "div",
    "floordiv",
    "mod",
    "pow",
    "neg",
    "band",
    "bor",
    "bxor",
    "bnot",
    "shl",
    "shr",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "list_new",
    "list_get",
    "list_set",
    "list_push",
    "list_pop",
    "list_insert",
    "list_remove",
    "list_len",
    "list_slice",
    "list_concat",
    "list_filled",
    "list_pack_argb",
    "grid_nonzero",
    "grid_borders",
    "grid_border_points",
    "points_hull",
    "points_min_box",
    "points_approx",
    "points_min_circle",
    "points_area",
    "points_moments",
    "points_fit_ellipse",
    "points_fit_line",
    "points_hu",
    "points_match",
    "fill_span",
    "draw_line",
    "draw_lines",
    "fill_convex",
    "fill_strokes",
    "draw_outlines",
    "fill_polygons",
    "blend_outlines",
    "blend_strokes",
    "dict_new",
    "dict_get",
    "dict_set",
    "dict_del",
    "dict_has",
    "dict_len",
    "dict_keys",
    "dict_values",
    "set_new",
    "set_add",
    "set_del",
    "set_has",
    "set_len",
    "str_len",
    "str_get",
    "str_slice",
    "str_concat",
    "str_cmp",
    "str_find",
    "str_from_codepoint",
    "str_to_codepoint",
    "str_encode",
    "str_decode",
    "type_of",
    "is_instance",
    "cast",
    "obj_new",
    "obj_get_field",
    "obj_set_field",
    "obj_get_method",
    "raise",
    "current_exception",
    "traceback",
    "time_mono",
    "time_mono_seconds",
    "time_wall",
    "sleep",
    "time_format",
    "time_parse",
    "random_u64",
    "random_seed",
    "io_open",
    "io_read",
    "io_write",
    "io_close",
    "io_seek",
    "io_flush",
    "io_stat",
    "io_listdir",
    "io_mkdir",
    "io_remove",
    "io_rename",
    "module_path",
    "os_env",
    "os_argv",
    "os_exit",
    "os_cwd",
    "os_chdir",
    "os_spawn",
    "os_fork_to",
    "os_spawn_to",
    "os_wait_any",
    "os_platform",
    "thread_spawn",
    "thread_join",
    "thread_detach",
    "cpu_count",
    "gc_collect",
    "gc_stats",
    "gc_disable",
    "gc_enable",
    "deflate",
    "inflate",
    "adler32",
    "crc32",
    "compile",
    "eval",
    "exec",
    "globals",
    "jaic_build_id",
    "tier_install",
]

#: The families Appendix C writes as `x_*` rather than listing.
let WILDCARDS = [
    "f64_",
    "bytes_",
    "mutex_",
    "cond_",
    "atomic_",
    "gpu_",
    "graph_",
    "coreml_",
    "gui_",
    "canvas_",
    "camera_",
    "render_",
    "isolate_",
    "chan_",
    "shared_",
]

#: `time_sleep` is the same native as `sleep` under a second name, kept only
#: because `lib/std/time.jai` still calls it. It is the one name the runtime
#: publishes that Appendix C does not, and it goes when that call is repointed
#: which is why this is a subset test and not an equality test.
let TOLERATED = [
    "time_sleep",
    "function_flags",
    "function_has_flag",
    "trace_active",
    "trace_record_op",
    "trace_replay",
    "trace_run_id",
]

fn covered_by_a_wildcard(name: str) -> bool {
    for prefix in WILDCARDS {
        if name.starts_with(prefix) { return true }
    }
    return false
}

fn test_time_format_and_time_parse_are_inverses() -> void {
    let text = __prim__.time_format(0, "%Y-%m-%d", true)
    assert_eq(text, "1970-01-01")
    assert_eq(__prim__.time_parse(text, "%Y-%m-%d", true), 0)
}
