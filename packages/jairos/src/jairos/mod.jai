#: jaiROS: the ROS 2 client runtime (contexts, nodes, publishers, subscriptions, QoS, executors,
#: timers, clocks, graph, logging) and the ROS 2 message, service and action types as Jaithon classes.
#:
#: ```
#: import jairos as ros
#: from jairos.msg.std_msgs import String
#: let node = ros.Node("talker")
#: let pub = node.publisher(String, "chatter", qos: ros.QoS.reliable(depth: 10))
#: node.every(ros.hz(2), || pub.publish(String(data: "hello")))
#: ros.run(node)
#: ```
#:
#: The IDL compiler (`jairos.idl`) reads `.msg`, `.srv`, `.action` and `.idl` files and writes the
#: modules under `jairos.msg`, one per ROS 2 package. Each message class has typed fields with the
#: ROS defaults, constants, a keyword constructor, `==`, a repr, `to_cdr`/`from_cdr` (byte-identical
#: to ROS 2 Jazzy's CDR) and `to_native`/`from_native` (the compact native encoding), and carries its
#: `TYPE_NAME` and RIHS01 `TYPE_HASH`.
#:
#: ```
#: from jairos.msg.geometry_msgs import Twist, Vector3
#: let wire = Twist(Vector3(1.0, 0.0, 0.0), Vector3()).to_cdr()
#: Twist.from_cdr(wire).linear.x     # 1.0
#: ```
from .registry import register, lookup, names
from .typedesc import DescField, DescType, FullDescription, describe, type_hash
from .typesupport import ServiceType, ActionType
from .idl.model import IdlError, InterfaceSet
from .idl.msg import parse_msg, parse_srv, parse_action, load_interfaces
from .idl.idl import parse_idl

export { register, lookup, names }
export { DescField, DescType, FullDescription, describe, type_hash }
export { ServiceType, ActionType }
export { IdlError, InterfaceSet }
export { parse_msg, parse_srv, parse_action, load_interfaces, parse_idl }

from .time import Duration, Time, Clock, ClockType, ClockChange, ClockMismatchError, TimeSource, JumpThreshold
from .time import TimeJump, JumpHandle, Rate, hz, ms, sec
from .qos import QoS, History, Reliability, Durability, Liveliness, PolicyKind, QoSIncompatibleError
from .qos import Incompatibility, check_compatible, policy_name
from .qos import QoSPresetProfiles, preset_profile, preset_short_keys, qos_profile_from_short_key
from .names import InvalidNameError, RosArgsError, RemapRule, RosArgs, validate_node_name, validate_namespace
from .names import validate_topic_name, validate_full_topic_name, expand_topic_name, parse_ros_args, is_hidden
from .filter import ContentFilter, FilterError
from .graph import Domain, TopicEndpointInfo, EndpointType
from .log import Logger, Severity, get_logger, set_logger_level, set_default_level, get_effective_level
from .runtime import Context, ContextError, init, ok, shutdown, default_context
from .endpoint import Publisher, Subscription, SerializedMessage, TypeAdapter, MessageInfo, LinkStats
from .endpoint import DeadlineMissedStatus, LivelinessLostStatus, LivelinessChangedStatus, MessageLostStatus
from .endpoint import IncompatibleQoSStatus, IncompatibleTypeStatus, MatchedStatus, PublisherEventCallbacks, SubscriptionEventCallbacks
from .endpoint import TypeMismatchError, BackPressureError, MessageMutatedError, LoanError
from .entities import Timer, TimerInfo, GuardCondition, GuardHandle, CallbackGroup, CallbackGroupType, Future, Waitable
from .node import Node, NodeOptions
from .qos_overrides import QosOverridingOptions, QosCallbackResult, InvalidQosOverridesError
from .params import Parameter, ParameterType, ParameterDescriptor, SetParametersResult, ParameterCallbackHandle, ParameterStore
from .params import ParameterNotDeclaredError, ParameterAlreadyDeclaredError, InvalidParameterValueError, InvalidParameterTypeError
from .params import ParameterImmutableError, ParameterUninitializedError, ParameterFileError, parameter_type_of, parameter_type_from_int
from .params import value_to_msg, value_from_msg, parse_params_text, load_params_file, overrides_for, node_pattern_matches, dump_params
from .yaml import parse_yaml, dump_yaml, YamlError
from .param_services import ParameterService, TypeDescriptionService, LoggerService, ParameterEventHandler, ParameterEventCallbackHandle
from .param_services import AsyncParametersClient, SyncParametersClient, get_parameter_from_event, get_parameters_from_event
from .executor import SingleThreadedExecutor, StaticSingleThreadedExecutor, EventsExecutor, MultiThreadedExecutor
from .executor import WaitSet, WaitResult, static_wait_set, spin, spin_once, spin_until_future_complete, run
from .info import topic_info, describe_topic
from .topic_stats import TopicStatisticsOptions, TopicStatisticsState, SubscriptionStatistics
from .link import TopicLink, Loan, HostGraph
from .network import NetConfig, net_config_from_env
from .host import RegistryError
from .service import Service, Client, RequestHeader, ServiceIntrospectionState, Introspection, SyncCallError, ServiceTimeoutError
from .lifecycle import LifecycleNode, LifecyclePublisher, LifecycleManager, LifecycleState, TransitionInfo, TransitionCallbackReturn
from .lifecycle import InvalidTransitionError, lifecycle_state, TRANSITIONS
from .action import ActionServer, ActionClient, ServerGoalHandle, ClientGoalHandle, GoalResponse, CancelResponse
from .action import GoalTransitionError, goal_transition, status_name, new_goal_uuid
from .action import get_action_names_and_types, get_action_server_names_and_types_by_node, get_action_client_names_and_types_by_node
from .component import ComponentContainer, ComponentError, LoadRequest, register_component, component_types, find_component
from .component import load_component, component_isolate
from .node import with_node_options
from .msg.geometry_msgs import Vector3
from .graph import SealedError
from .launch.model import LaunchError, Description, Action, Sub
from .launch.app import App, Actions, config, subst
from .launch.files import load_launch_file
from .launch.plan import make_plan, Plan, PlanOptions
from .launch.runner import Launcher, RunOptions
from .launch.packages import package_index, PackageIndex

export { Duration, Time, Clock, ClockType, ClockChange, ClockMismatchError, TimeSource, JumpThreshold }
export { TimeJump, JumpHandle, Rate, hz, ms, sec }
export { QoS, History, Reliability, Durability, Liveliness, PolicyKind, QoSIncompatibleError }
export { QoSPresetProfiles, preset_profile, preset_short_keys, qos_profile_from_short_key }
export { Incompatibility, check_compatible, policy_name }
export { InvalidNameError, RosArgsError, RemapRule, RosArgs, validate_node_name, validate_namespace }
export { validate_topic_name, validate_full_topic_name, expand_topic_name, parse_ros_args, is_hidden }
export { ContentFilter, FilterError }
export { Domain, TopicEndpointInfo, EndpointType }
export { Logger, Severity, get_logger, set_logger_level, set_default_level, get_effective_level }
export { Context, ContextError, init, ok, shutdown, default_context }

#: A `geometry_msgs/Vector3`: `Twist(linear: ros.vec3(0.2, 0.0, 0.0))`.
pub fn vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Vector3 { return Vector3(x, y, z) }
export { Publisher, Subscription, SerializedMessage, TypeAdapter, MessageInfo, LinkStats }
export { DeadlineMissedStatus, LivelinessLostStatus, LivelinessChangedStatus, MessageLostStatus }
export { IncompatibleQoSStatus, IncompatibleTypeStatus, MatchedStatus, PublisherEventCallbacks, SubscriptionEventCallbacks }
export { TypeMismatchError, BackPressureError, MessageMutatedError, LoanError }
export { Timer, TimerInfo, GuardCondition, GuardHandle, CallbackGroup, CallbackGroupType, Future, Waitable }
export { Node, NodeOptions }
export { QosOverridingOptions, QosCallbackResult, InvalidQosOverridesError }
export { Parameter, ParameterType, ParameterDescriptor, SetParametersResult, ParameterCallbackHandle, ParameterStore }
export { ParameterNotDeclaredError, ParameterAlreadyDeclaredError, InvalidParameterValueError, InvalidParameterTypeError }
export { ParameterImmutableError, ParameterUninitializedError, ParameterFileError, parameter_type_of, parameter_type_from_int }
export { value_to_msg, value_from_msg, parse_params_text, load_params_file, overrides_for, node_pattern_matches, dump_params }
export { parse_yaml, dump_yaml, YamlError }
export { ParameterService, TypeDescriptionService, LoggerService, ParameterEventHandler, ParameterEventCallbackHandle }
export { AsyncParametersClient, SyncParametersClient, get_parameter_from_event, get_parameters_from_event }
export { SingleThreadedExecutor, StaticSingleThreadedExecutor, EventsExecutor, MultiThreadedExecutor }
export { WaitSet, WaitResult, static_wait_set, spin, spin_once, spin_until_future_complete, run }
export { topic_info, describe_topic, TopicLink, Loan, HostGraph, RegistryError }
export { NetConfig, net_config_from_env }
export { TopicStatisticsOptions, TopicStatisticsState, SubscriptionStatistics }
export { LifecycleNode, LifecyclePublisher, LifecycleManager, LifecycleState, TransitionInfo, TransitionCallbackReturn }
export { InvalidTransitionError, lifecycle_state, TRANSITIONS }
export { ActionServer, ActionClient, ServerGoalHandle, ClientGoalHandle, GoalResponse, CancelResponse }
export { GoalTransitionError, goal_transition, status_name, new_goal_uuid }
export { get_action_names_and_types, get_action_server_names_and_types_by_node, get_action_client_names_and_types_by_node }
export { ComponentContainer, ComponentError, LoadRequest, register_component, component_types, find_component }
export { load_component, component_isolate, with_node_options }
export { Service, Client, RequestHeader, ServiceIntrospectionState, Introspection, SyncCallError, ServiceTimeoutError }
export { SealedError, LaunchError, Description, Action, Sub, App, Actions, config, subst, load_launch_file }
export { make_plan, Plan, PlanOptions, Launcher, RunOptions, package_index, PackageIndex }

#: Serialize `message` as `"cdr"` or `"native"`.
pub fn serialize(message: any, encoding: str = "cdr") -> bytes {
    if encoding == "cdr" { return message.to_cdr() }
    if encoding == "native" { return message.to_native() }
    throw ValueError(f"unknown encoding {encoding}; use \"cdr\" or \"native\"")
}

#: Read a `cls` message from `data` written in `encoding`.
pub fn deserialize(cls: any, data: bytes, encoding: str = "cdr") -> any {
    if encoding == "cdr" { return cls.from_cdr(data) }
    if encoding == "native" { return cls.from_native(data) }
    throw ValueError(f"unknown encoding {encoding}; use \"cdr\" or \"native\"")
}

#: The package version, which `jaithon.package.json` also carries.
pub let VERSION = "0.1.0"
