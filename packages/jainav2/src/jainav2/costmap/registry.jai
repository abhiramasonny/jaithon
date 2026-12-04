#: The pluginlib equivalent for costmap layers: Nav2 plugin type names mapped to factories; more can be registered.
from .static_layer import StaticLayer
from .inflation_layer import InflationLayer
from .obstacle_layer import ObstacleLayer
from .voxel_layer import VoxelLayer
from .range_sensor_layer import RangeSensorLayer
from .filters import KeepoutFilter, SpeedFilter, BinaryFilter

let _FACTORIES: dict[str, any] = {
    "nav2_costmap_2d::StaticLayer": || StaticLayer(),
    "nav2_costmap_2d::InflationLayer": || InflationLayer(),
    "nav2_costmap_2d::ObstacleLayer": || ObstacleLayer(),
    "nav2_costmap_2d::VoxelLayer": || VoxelLayer(),
    "nav2_costmap_2d::RangeSensorLayer": || RangeSensorLayer(),
    "nav2_costmap_2d::KeepoutFilter": || KeepoutFilter(),
    "nav2_costmap_2d::SpeedFilter": || SpeedFilter(),
    "nav2_costmap_2d::BinaryFilter": || BinaryFilter(),
}

#: Register `factory` (no arguments, returns a Layer) under the plugin type `name`.
pub fn register_layer(name: str, factory: any) -> void { _FACTORIES[name] = factory }

pub fn layer_types() -> list[str] { return sorted(_FACTORIES.keys()) }

#: A new layer of plugin type `name`; raises like pluginlib for unknown types.
pub fn create_layer(name: str) -> any {
    let f = _FACTORIES.get(name, null)
    if f is null {
        throw RuntimeError(
            f"According to the loaded plugin descriptions the class {name} with base class type nav2_costmap_2d::Layer does not exist. Declared types are  {" ".join(layer_types())}"
        )
    }
    return f()
}
