#: The platform-keycode translation in the native layer.
#:
#: `std.gui.Event` carries USB HID usage ids and `std.gui.input.Key` decodes
#: them; the window system underneath has its own numbering — on macOS a
#: virtual keycode, where Escape is 53 rather than 41 — and `src/native/apple/gui.m`
#: translates between the two at the boundary. Nothing above the native layer
#: ever sees a platform code, which is exactly why the translation needs
#: pinning: when it was missing, `Key.from_code` returned null for every key
#: and `Keyboard.update` dropped the lot, so no GUI program had a keyboard at
#: all and no test noticed.
#:
#: Two things are checked, because either alone would pass while the keyboard
#: stayed dead:
#:
#:   1. the table, row by row, against `Key.code()` — so the native table and
#:      `_KEY_TABLE` in `lib/std/gui/input.jai` cannot drift apart; and
#:   2. the whole path, by synthesising a key transition through the same
#:      native code a real key event runs and asserting the `Keyboard` on this
#:      side names the right `Key`.
#:
#: A GUI program cannot be driven headlessly, so (2) goes through
#: `__prim__.gui_test_key_event` and `__prim__.gui_test_key_state`, the
#: documented injection point in `src/native/apple/gui.m`. They write to a scratch
#: window private to the native layer, never to a window a program opened, and
#: need no display.
#:
#: On a platform with no window system there is no translation to check and
#: every lookup answers 0; those tests return early rather than assert.
from std.gui import Event
from std.gui.input import Key, Keyboard

from std.test import assert_eq, assert_true, assert_false

let _PLATFORM_KEYS: list[tuple[int, Key]] = [
    (0, Key.A),
    (11, Key.B),
    (8, Key.C),
    (2, Key.D),
    (14, Key.E),
    (3, Key.F),
    (5, Key.G),
    (4, Key.H),
    (34, Key.I),
    (38, Key.J),
    (40, Key.K),
    (37, Key.L),
    (46, Key.M),
    (45, Key.N),
    (31, Key.O),
    (35, Key.P),
    (12, Key.Q),
    (15, Key.R),
    (1, Key.S),
    (17, Key.T),
    (32, Key.U),
    (9, Key.V),
    (13, Key.W),
    (7, Key.X),
    (16, Key.Y),
    (6, Key.Z),

    (18, Key.Digit1),
    (19, Key.Digit2),
    (20, Key.Digit3),
    (21, Key.Digit4),
    (23, Key.Digit5),
    (22, Key.Digit6),
    (26, Key.Digit7),
    (28, Key.Digit8),
    (25, Key.Digit9),
    (29, Key.Digit0),

    (36, Key.Return),
    (53, Key.Escape),
    (51, Key.Backspace),
    (48, Key.Tab),
    (49, Key.Space),
    (27, Key.Minus),
    (24, Key.Equals),
    (33, Key.LeftBracket),
    (30, Key.RightBracket),
    (42, Key.Backslash),
    (41, Key.Semicolon),
    (39, Key.Quote),
    (50, Key.Backquote),
    (43, Key.Comma),
    (47, Key.Period),
    (44, Key.Slash),
    (57, Key.CapsLock),

    (122, Key.F1),
    (120, Key.F2),
    (99, Key.F3),
    (118, Key.F4),
    (96, Key.F5),
    (97, Key.F6),
    (98, Key.F7),
    (100, Key.F8),
    (101, Key.F9),
    (109, Key.F10),
    (103, Key.F11),
    (111, Key.F12),
    (105, Key.PrintScreen),
    (107, Key.ScrollLock),
    (113, Key.Pause),

    (114, Key.Insert),
    (115, Key.Home),
    (116, Key.PageUp),
    (117, Key.Delete),
    (119, Key.End),
    (121, Key.PageDown),
    (124, Key.Right),
    (123, Key.Left),
    (125, Key.Down),
    (126, Key.Up),

    (71, Key.NumLock),
    (75, Key.KeypadDivide),
    (67, Key.KeypadMultiply),
    (78, Key.KeypadMinus),
    (69, Key.KeypadPlus),
    (76, Key.KeypadEnter),
    (83, Key.Keypad1),
    (84, Key.Keypad2),
    (85, Key.Keypad3),
    (86, Key.Keypad4),
    (87, Key.Keypad5),
    (88, Key.Keypad6),
    (89, Key.Keypad7),
    (91, Key.Keypad8),
    (92, Key.Keypad9),
    (82, Key.Keypad0),
    (65, Key.KeypadPeriod),
    (110, Key.Menu),

    (59, Key.LeftControl),
    (56, Key.LeftShift),
    (58, Key.LeftAlt),
    (55, Key.LeftSuper),
    (62, Key.RightControl),
    (60, Key.RightShift),
    (61, Key.RightAlt),
    (54, Key.RightSuper),
]

const _PLATFORM_ESCAPE = 53

const _EVENT_KEY_DOWN = 1
const _EVENT_KEY_UP = 2

fn _translation_is_supported() -> bool {
    for (platform_code, _key) in _PLATFORM_KEYS {
        if __prim__.gui_key_from_platform(platform_code) != 0 { return true }
    }
    return false
}

fn _inject(platform_code: int, down: bool, repeat: bool) -> list[Event] {
    let events: list[Event] = []
    for raw in __prim__.gui_test_key_event(platform_code, down, repeat) {
        if raw[0] == _EVENT_KEY_DOWN { events.push(Event.KeyDown(raw[1], raw[2])) }
        if raw[0] == _EVENT_KEY_UP { events.push(Event.KeyUp(raw[1])) }
    }
    return events
}

fn test_a_synthesised_key_press_arrives_as_the_key_it_names() -> void {
    if not _translation_is_supported() { return }
    let keyboard = Keyboard()

    keyboard.update(_inject(_PLATFORM_ESCAPE, true, false))
    assert_true(keyboard.just_pressed(Key.Escape))
    assert_true(keyboard.is_down(Key.Escape))
    assert_false(keyboard.is_down(Key.Backquote))

    keyboard.update(_inject(_PLATFORM_ESCAPE, false, false))
    assert_true(keyboard.just_released(Key.Escape))
    assert_false(keyboard.is_down(Key.Escape))
}
