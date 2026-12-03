#: Display kinds by name, as the Add menu, config files and `.rviz` mapping see them.
from jaiviz.display import Display
from jaiviz.displays.basic import AxesDisplay, GridDisplay, TFDisplay
from jaiviz.displays.clouds import LaserScanDisplay, PointCloud2Display, PointCloudDisplay
from jaiviz.displays.geometry import GEOMETRY_KINDS, GeometryDisplay
from jaiviz.displays.images import CameraDisplay, ImageDisplay, MapDisplay
from jaiviz.displays.interactive import InteractiveMarkersDisplay
from jaiviz.displays.markers import MarkerArrayDisplay, MarkerDisplay
from jaiviz.displays.robot import RobotModelDisplay

#: Every display kind jaiviz can create, in menu order.
pub let KINDS: list[str] = [
    "Grid",
    "Axes",
    "TF",
    "RobotModel",
    "Marker",
    "MarkerArray",
    "InteractiveMarkers",
    "PointCloud2",
    "PointCloud",
    "LaserScan",
    "Map",
    "Image",
    "Camera",
    "Odometry",
    "Path",
    "Pose",
    "PoseArray",
    "PoseWithCovariance",
    "PointStamped",
    "Polygon",
    "WrenchStamped",
    "Range",
    "GridCells",
    "Illuminance",
    "Temperature",
    "RelativeHumidity",
    "FluidPressure",
]

#: A new display of `kind` called `name` with `props`; throws `ValueError` for an unknown kind.
pub fn make_display(kind: str, name: str, props: dict[str, any] = {}) -> Display {
    if kind == "Grid" { return GridDisplay(name, props) }
    if kind == "Axes" { return AxesDisplay(name, props) }
    if kind == "TF" { return TFDisplay(name, props) }
    if kind == "RobotModel" { return RobotModelDisplay(name, props) }
    if kind == "Marker" { return MarkerDisplay(name, props) }
    if kind == "MarkerArray" { return MarkerArrayDisplay(name, props) }
    if kind == "PointCloud2" { return PointCloud2Display(name, props) }
    if kind == "PointCloud" { return PointCloudDisplay(name, props) }
    if kind == "LaserScan" { return LaserScanDisplay(name, props) }
    if kind == "InteractiveMarkers" { return InteractiveMarkersDisplay(name, props) }
    if kind == "Map" { return MapDisplay(name, props) }
    if kind == "Image" { return ImageDisplay(name, props) }
    if kind == "Camera" { return CameraDisplay(name, props) }
    if GEOMETRY_KINDS.has(kind) { return GeometryDisplay(kind, name, props) }
    throw ValueError(f"unknown display kind '{kind}'")
}
