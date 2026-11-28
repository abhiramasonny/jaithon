#: Compiles a whole imported model with known shapes into one graph, falling back to
#: running its operators one at a time when anything is unsupported.
from .plan.compile import compile_plan, DEFAULT_DEVICE, route_of, run_best, submit_best
from .plan.plan import Plan

export { compile_plan, DEFAULT_DEVICE, Plan, route_of, run_best, submit_best }
