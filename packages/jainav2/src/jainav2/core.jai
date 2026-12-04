#: nav2_core: the plugin interfaces (GlobalPlanner, Controller, Smoother, Behavior, GoalChecker, ProgressChecker)
#: and the planner/controller exceptions with Nav2's error codes.
pub class PlannerException extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

pub class StartOccupied extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class GoalOccupied extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class StartOutsideMapBounds extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class GoalOutsideMapBounds extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class NoValidPathCouldBeFound extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class PlannerTimedOut extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class PlannerTFError extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class NoViapointsGiven extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class PlannerCancelled extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class ControllerException extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

pub class ControllerTFError extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class FailedToMakeProgress extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class PatienceExceeded extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class InvalidPath extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class NoValidControl extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class ControllerTimedOut extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}

pub class SmootherException extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

pub class InvalidSmoother extends SmootherException {
    pub fn init(self, message: str) { super(message) }
}

pub class SmoothedPathInCollision extends SmootherException {
    pub fn init(self, message: str) { super(message) }
}

pub class FailedToSmoothPath extends SmootherException {
    pub fn init(self, message: str) { super(message) }
}

pub class SmootherTimedOut extends SmootherException {
    pub fn init(self, message: str) { super(message) }
}

#: The global planner plugin interface (nav2_core::GlobalPlanner).
pub trait GlobalPlanner {
    fn configure(self, node: any, name: str, tf: any, costmap_ros: any) -> void

    fn cleanup(self) -> void

    fn activate(self) -> void

    fn deactivate(self) -> void

    fn create_plan(self, start: any, goal: any, cancel_checker: any) -> any
}

pub class InvalidPlanner extends PlannerException {
    pub fn init(self, message: str) { super(message) }
}

pub class InvalidController extends ControllerException {
    pub fn init(self, message: str) { super(message) }
}
