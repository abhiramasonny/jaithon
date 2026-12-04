#: The pluginlib equivalent for global planners: Nav2 plugin type names mapped to factories.
from .navfn_planner import NavfnPlanner
from .theta_star_planner import ThetaStarPlanner
from .smac_planner_2d import SmacPlanner2D

let _FACTORIES: dict[str, any] = {
    "nav2_navfn_planner::NavfnPlanner": || NavfnPlanner(),
    "nav2_navfn_planner/NavfnPlanner": || NavfnPlanner(),
    "nav2_theta_star_planner::ThetaStarPlanner": || ThetaStarPlanner(),
    "nav2_theta_star_planner/ThetaStarPlanner": || ThetaStarPlanner(),
    "nav2_smac_planner::SmacPlanner2D": || SmacPlanner2D(),
    "nav2_smac_planner/SmacPlanner2D": || SmacPlanner2D(),
}

pub fn register_planner(name: str, factory: any) -> void { _FACTORIES[name] = factory }

pub fn planner_types() -> list[str] { return sorted(_FACTORIES.keys()) }

pub fn create_planner(name: str) -> any {
    let f = _FACTORIES.get(name, null)
    if f is null {
        throw RuntimeError(
            f"According to the loaded plugin descriptions the class {name} with base class type nav2_core::GlobalPlanner does not exist. Declared types are  {" ".join(planner_types())}"
        )
    }
    return f()
}
