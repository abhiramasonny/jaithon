#: Display kinds by name, as the Add menu, config files and `.rviz` mapping see them.
from jaiviz.display import Display
from jaiviz.displays.basic import AxesDisplay, GridDisplay, TFDisplay
from jaiviz.displays.markers import MarkerArrayDisplay, MarkerDisplay

#: Every display kind jaiviz can create, in menu order.
pub let KINDS: list[str] = ["Grid", "Axes", "TF", "Marker", "MarkerArray"]

#: A new display of `kind` called `name` with `props`; throws `ValueError` for an unknown kind.
pub fn make_display(kind: str, name: str, props: dict[str, any] = {}) -> Display {
    if kind == "Grid" { return GridDisplay(name, props) }
    if kind == "Axes" { return AxesDisplay(name, props) }
    if kind == "TF" { return TFDisplay(name, props) }
    if kind == "Marker" { return MarkerDisplay(name, props) }
    if kind == "MarkerArray" { return MarkerArrayDisplay(name, props) }
    throw ValueError(f"unknown display kind '{kind}'")
}
