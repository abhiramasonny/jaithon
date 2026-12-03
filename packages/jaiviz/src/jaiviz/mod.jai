#: jaiviz: the RViz2 replacement for jaiROS, drawn with Metal through std.render. Displays subscribe to
#: ROS topics, transform through tf2 into a fixed frame and render with instancing and GPU arrays.
#:
#: ```
#: from jaiviz import VizApp
#: let app = VizApp(1280, 720, fixed_frame: "map")
#: app.add_display("Grid")
#: app.add_display("TF")
#: app.record(5.0, video: "view.mp4")
#: ```
from jaiviz.app import FrameStats, VizApp
from jaiviz.context import Label, Pickable, TfListener, VizContext
from jaiviz.display import Display, ERROR, OK, WARN, parse_color
from jaiviz.registry import KINDS, make_display
from jaiviz.tools import Tool, ToolManager
from jaiviz.views import ViewController

export { FrameStats, VizApp }
export { Label, Pickable, TfListener, VizContext }
export { Display, ERROR, OK, WARN, parse_color }
export { KINDS, make_display }
export { Tool, ToolManager }
export { ViewController }
