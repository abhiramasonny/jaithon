#: `jros control`: ros2controlcli's verbs, each a call to the controller manager's services from one
#: hidden node (`-c` picks the manager, default `/controller_manager`).
from .args import Parser, dispatch, eprint, discovery

fn _cmm() -> any { return __prim__.import_module("jairos.msg.controller_manager_msgs") }

fn _parser(prog: str, description: str) -> Parser {
    let p = discovery(Parser("jros control " + prog, description))
    p.value(
        "-c --controller-manager",
        "cm",
        "/controller_manager",
        help: "Name of the controller manager ROS node (default: controller_manager)"
    )
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    return p
}

fn _cm(a: dict[str, any]) -> str {
    let n: str = a["cm"]
    return if n.starts_with("/") { n } else { "/" + n }
}

fn _with_live(body: any) -> int {
    let m = __prim__.import_module("jairos.cli.live")
    let live = m.Live()
    try {
        return body(live)
    } finally {
        live.close()
    }
    return 0
}

fn _call(live: any, cm: str, srv: any, name: str, request: any) -> any {
    let c = live.node.client(srv, cm + "/" + name)
    if not c.wait_for_service(live.wait(5.0)) {
        throw RuntimeError(f"Could not contact service {cm}/{name}")
    }
    return c.call(request, live.wait(10.0))
}

fn _list(live: any, cm: str) -> list[any] {
    let m = _cmm()
    return _call(live, cm, m.ListControllers, "list_controllers", m.ListControllers.Request()).controller
}

fn cmd_list_controllers(args: list[str]) -> int {
    let p = _parser(
        "list_controllers",
        "Output the list of loaded controllers, their type and status"
    )
    p.flag("--claimed-interfaces", "claimed", help: "List controller's claimed interfaces")
    p.flag(
        "--required-state-interfaces",
        "req_state",
        help: "List controller's required state interfaces"
    )
    p.flag(
        "--required-command-interfaces",
        "req_cmd",
        help: "List controller's required command interfaces"
    )
    p.flag(
        "--chained-interfaces",
        "chained",
        help: "List interfaces that the controllers are chained to"
    )
    p.flag("--reference-interfaces", "refs", help: "List controller's exported references")
    p.flag(
        "--verbose -v",
        "verbose",
        help: "List controller's claimed interfaces, required state interfaces and required command interfaces"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let cs = _list(live, _cm(a))
        var wn = 0
        var wt = 0
        for c in cs {
            wn = max(wn, c.name.len())
            wt = max(wt, c.type_.len())
        }
        let v = a["verbose"]
        for c in cs {
            print(f"{c.name.pad_right(wn)} {c.type_.pad_right(wt)}  {c.state}")
            if a["claimed"] or v {
                print("\tclaimed interfaces:")
                for i in c.claimed_interfaces {
                    print(f"\t\t{i}")
                }
            }
            if a["req_cmd"] or v {
                print("\trequired command interfaces:")
                for i in c.required_command_interfaces {
                    print(f"\t\t{i}")
                }
            }
            if a["req_state"] or v {
                print("\trequired state interfaces:")
                for i in c.required_state_interfaces {
                    print(f"\t\t{i}")
                }
            }
            if a["chained"] or v {
                print("\tchained to interfaces:")
                for cc in c.chain_connections {
                    for r in cc.reference_interfaces {
                        print(f"\t\t{r}")
                    }
                }
            }
            if a["refs"] or v {
                print("\texported reference interfaces:")
                for r in c.reference_interfaces {
                    print(f"\t\t{r}")
                }
            }
        }
        return 0
    })
}

fn cmd_list_controller_types(args: list[str]) -> int {
    let p = _parser(
        "list_controller_types",
        "Output the available controller types and their base classes"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let r = _call(live, _cm(a), m.ListControllerTypes, "list_controller_types", m.ListControllerTypes.Request())
        var w = 0
        for t in r.types {
            w = max(w, t.len())
        }
        for (i, t) in r.types.enumerate() {
            print(f"{t.pad_right(w)} {r.base_classes[i]}")
        }
        return 0
    })
}

fn cmd_list_hardware_interfaces(args: list[str]) -> int {
    let p = _parser(
        "list_hardware_interfaces",
        "Output the list of available command and state interfaces"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let r = _call(live, _cm(a), m.ListHardwareInterfaces, "list_hardware_interfaces", m.ListHardwareInterfaces.Request())
        print("command interfaces")
        for i in r.command_interfaces {
            let avail = if i.is_available {
                "[available]"
            } else {
                "[unavailable]"
            }
            let claimed = if i.is_claimed {
                "[claimed]"
            } else {
                "[unclaimed]"
            }
            print(f"\t{i.name} {avail} {claimed}")
        }
        print("state interfaces")
        for i in r.state_interfaces {
            print(f"\t{i.name}")
        }
        return 0
    })
}

fn cmd_list_hardware_components(args: list[str]) -> int {
    let p = _parser("list_hardware_components", "Output the list of available hardware components")
    p.flag(
        "--verbose -v",
        "verbose",
        help: "List hardware components with command and state interfaces"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let r = _call(live, _cm(a), m.ListHardwareComponents, "list_hardware_components", m.ListHardwareComponents.Request())
        for (i, c) in r.component.enumerate() {
            print(f"Hardware Component {i + 1}")
            print(f"\tname: {c.name}")
            print(f"\ttype: {c.type_}")
            print(f"\tplugin name: {c.plugin_name}")
            print(f"\tstate: id={c.state.id} label={c.state.label}")
            print(f"\tread/write rate: {c.rw_rate} Hz")
            print(f"\tis_async: {if c.is_async { "True" } else { "False" }}")
            print("\tcommand interfaces")
            for ci in c.command_interfaces {
                let avail = if ci.is_available {
                    "[available]"
                } else {
                    "[unavailable]"
                }
                let claimed = if ci.is_claimed {
                    "[claimed]"
                } else {
                    "[unclaimed]"
                }
                print(f"\t\t{ci.name} {avail} {claimed}")
            }
            if a["verbose"] {
                print("\tstate interfaces")
                for si in c.state_interfaces {
                    let avail = if si.is_available {
                        "[available]"
                    } else {
                        "[unavailable]"
                    }
                    print(f"\t\t{si.name} {avail}")
                }
            }
        }
        return 0
    })
}

fn _set_state(live: any, cm: str, name: str, state: str) -> bool {
    let m = _cmm()
    if state == "inactive" {
        let cs = _list(live, cm).filter(|c| c.name == name)
        if cs.len() > 0 and cs[0].state == "active" {
            let sw = m.SwitchController.Request(deactivate_controllers: [name], strictness: 2)
            if not _call(live, cm, m.SwitchController, "switch_controller", sw).ok {
                eprint(f"Error deactivating {name}")
                return false
            }
            print(f"Successfully deactivated {name}")
            return true
        }
        if not _call(live, cm, m.ConfigureController, "configure_controller", m.ConfigureController.Request(name: name)).ok {
            eprint(f"Error configuring {name}")
            return false
        }
        print(f"Successfully configured {name}")
        return true
    }
    if state == "active" {
        let cs = _list(live, cm).filter(|c| c.name == name)
        if cs.len() > 0 and cs[0].state == "unconfigured" {
            if not _call(live, cm, m.ConfigureController, "configure_controller", m.ConfigureController.Request(name: name)).ok {
                eprint(f"Error configuring {name}")
                return false
            }
        }
        let sw = m.SwitchController.Request(activate_controllers: [name], strictness: 2)
        if not _call(live, cm, m.SwitchController, "switch_controller", sw).ok {
            eprint(f"Error activating {name}")
            return false
        }
        print(f"Successfully activated {name}")
        return true
    }
    eprint(f"Unknown state '{state}', use inactive or active")
    return false
}

fn cmd_load_controller(args: list[str]) -> int {
    let p = _parser("load_controller", "Load a controller in a controller manager")
    p.value(
        "--set-state",
        "set_state",
        help: "Set the state of the loaded controller (inactive or active)"
    )
    p.positional("controller_name", help: "Name of the controller")
    p.positional(
        "param_file",
        required: false,
        help: "The YAML file with the controller parameters"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let name: str = a["controller_name"]
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let cm = _cm(a)
        if a["param_file"] != null {
            let pc = __prim__.import_module("jairos.param_services").SyncParametersClient(live.node, cm)
            let pm = __prim__.import_module("jairos.params")
            pc.set_parameters([pm.Parameter(name + ".params_file", str(a["param_file"]))])
        }
        if not _call(live, cm, m.LoadController, "load_controller", m.LoadController.Request(name: name)).ok {
            eprint(f"Error loading controller {name}, check controller_manager logs")
            return 1
        }
        print(f"Successfully loaded controller {name}")
        if a["set_state"] != null and not _set_state(live, cm, name, a["set_state"]) {
            return 1
        }
        return 0
    })
}

fn cmd_set_controller_state(args: list[str]) -> int {
    let p = _parser("set_controller_state", "Adjust the state of the controller")
    p.positional("controller_name", help: "Name of the controller to be changed")
    p.positional(
        "state",
        help: "State in which the controller should be changed to (inactive or active)"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        return if _set_state(live, _cm(a), a["controller_name"], a["state"]) {
            0
        } else {
            1
        }
    })
}

fn cmd_switch_controllers(args: list[str]) -> int {
    let p = _parser("switch_controllers", "Switch controllers in a controller manager")
    p.many("--activate", "activate", help: "Name of the controllers to be activated")
    p.many("--deactivate", "deactivate", help: "Name of the controllers to be deactivated")
    p.flag("--strict", "strict", help: "Strict switch")
    p.flag("--best-effort", "best_effort", help: "Best effort switch")
    p.flag("--activate-asap", "asap", help: "Start asap controllers")
    p.value("--switch-timeout", "timeout", "5.0", help: "Timeout for switching controllers")
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let t = str(a["timeout"]).to_float() ?? 5.0
        let req = m.SwitchController.Request(activate_controllers: a["activate"], deactivate_controllers: a["deactivate"], strictness: if a["best_effort"] {
            1
        } else {
            2
        }, activate_asap: a["asap"])
        req.timeout.sec = int(t)
        req.timeout.nanosec = int((t - float(int(t))) * 1e9)
        let r = _call(live, _cm(a), m.SwitchController, "switch_controller", req)
        if not r.ok {
            eprint("Error switching controllers, check controller_manager logs")
            if r.message != "" {
                eprint(r.message)
            }
            return 1
        }
        print("Successfully switched controllers")
        return 0
    })
}

fn cmd_unload_controller(args: list[str]) -> int {
    let p = _parser("unload_controller", "Unload a controller in a controller manager")
    p.positional("controller_name", help: "Name of the controller")
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let name: str = a["controller_name"]
        if not _call(live, _cm(a), m.UnloadController, "unload_controller", m.UnloadController.Request(name: name)).ok {
            eprint(f"Error unloading controller {name}, check controller_manager logs")
            return 1
        }
        print(f"Successfully unloaded controller {name}")
        return 0
    })
}

fn cmd_reload_controller_libraries(args: list[str]) -> int {
    let p = _parser("reload_controller_libraries", "Reload controller libraries")
    p.flag("--force-kill", "force", help: "Force stop of loaded controllers")
    let a = p.parse(args)
    if a == null { return p.status }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let r = _call(live, _cm(a), m.ReloadControllerLibraries, "reload_controller_libraries", m.ReloadControllerLibraries.Request(force_kill: a["force"]))
        if not r.ok {
            eprint("Error reloading libraries, check controller_manager logs")
            return 1
        }
        print("Reload successful")
        return 0
    })
}

fn cmd_set_hardware_component_state(args: list[str]) -> int {
    let p = _parser("set_hardware_component_state", "Adjust the state of the hardware component")
    p.positional("hardware_component_name", help: "Name of the hardware_component to be changed")
    p.positional(
        "state",
        help: "State in which the hardware component should be changed to (unconfigured, inactive, active, finalized)"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let ids: dict[str, int] = {"unconfigured": 1, "inactive": 2, "active": 3, "finalized": 4}
    let state: str = a["state"]
    if not ids.has(state) {
        eprint(f"Unknown state '{state}'")
        return 1
    }
    return _with_live(fn(live: any) -> int {
        let m = _cmm()
        let lm = __prim__.import_module("jairos.msg.lifecycle_msgs")
        let name: str = a["hardware_component_name"]
        let req = m.SetHardwareComponentState.Request(name: name, target_state: lm.State(ids[state], state))
        let r = _call(live, _cm(a), m.SetHardwareComponentState, "set_hardware_component_state", req)
        if not r.ok {
            eprint(f"Error setting {name} to {state}, check controller_manager logs")
            return 1
        }
        print(f"Successfully set {name} to state {r.state.label}")
        return 0
    })
}

#: `jros control <verb> ...`; returns the exit code.
pub fn main_control(args: list[str]) -> int {
    let table: dict[str, any] = {
        "list_controllers": cmd_list_controllers,
        "list_controller_types": cmd_list_controller_types,
        "list_hardware_components": cmd_list_hardware_components,
        "list_hardware_interfaces": cmd_list_hardware_interfaces,
        "load_controller": cmd_load_controller,
        "reload_controller_libraries": cmd_reload_controller_libraries,
        "set_controller_state": cmd_set_controller_state,
        "set_hardware_component_state": cmd_set_hardware_component_state,
        "switch_controllers": cmd_switch_controllers,
        "unload_controller": cmd_unload_controller,
    }
    let help: dict[str, str] = {
        "list_controllers": "Output the list of loaded controllers, their type and status",
        "list_controller_types": "Output the available controller types and their base classes",
        "list_hardware_components": "Output the list of available hardware components",
        "list_hardware_interfaces": "Output the list of available command and state interfaces",
        "load_controller": "Load a controller in a controller manager",
        "reload_controller_libraries": "Reload controller libraries",
        "set_controller_state": "Adjust the state of the controller",
        "set_hardware_component_state": "Adjust the state of the hardware component",
        "switch_controllers": "Switch controllers in a controller manager",
        "unload_controller": "Unload a controller in a controller manager",
    }
    return dispatch("jros control", args, table, help)
}
