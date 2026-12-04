#: Imports every standard controller and the mock hardware so their registry entries exist wherever a
#: controller manager runs (a spawned isolate imports only the manager's module).
import jairos.control.mock as _mock
import jairos.control.controllers.joint_state as _joint_state
import jairos.control.controllers.forward as _forward
import jairos.control.controllers.trajectory as _trajectory
import jairos.control.controllers.diff_drive as _diff_drive
import jairos.control.controllers.gripper as _gripper
import jairos.control.controllers.sensors as _sensors
import jairos.control.controllers.pid as _pid
import jairos.control.controllers.steering as _steering
import jairos.control.controllers.mecanum as _mecanum
import jairos.control.controllers.tricycle as _tricycle
import jairos.control.controllers.admittance as _admittance
