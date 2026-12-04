#: The compiled graph a caller holds on to, and feeding it.
from jaitensor import Tensor
from jaitensor.ane import CoreMLProgram, InferenceRouter

#: A model compiled to one graph, ready to be fed.
#:
#: The same graph is recorded as a Core ML program, so `run` can place it on
#: the neural engine or the CPU instead of the GPU (see `jaitensor.ane`).
pub class Plan {
    let handle: int
    pub let inputs: list[str]
    pub let input_shapes: list[list[int]]
    pub let outputs: list[str]
    pub let output_shapes: list[list[int]]
    var freed: bool
    var router: InferenceRouter?

    pub fn init(
        self,
        handle: int,
        inputs: list[str],
        input_shapes: list[list[int]],
        outputs: list[str],
        output_shapes: list[list[int]],
        program: CoreMLProgram? = null
    ) {
        self.handle = handle
        self.inputs = [name for name in inputs]
        self.input_shapes = [[d for d in shape] for shape in input_shapes]
        self.outputs = [name for name in outputs]
        self.output_shapes = [[d for d in shape] for shape in output_shapes]
        self.freed = false
        self.router = if program is null { null } else { InferenceRouter(program, "jaicv-plan") }
    }

    #: Whether this plan was built for the shapes it is being handed. A plan is
    #: compiled for one set of sizes and is wrong for any other, so a caller
    #: that changes them gets the interpreter back rather than a wrong answer.
    pub fn fits(self, feeds: dict[str, Tensor]) -> bool {
        for (index, name) in self.inputs.enumerate() {
            let fed = feeds.get(name, null)
            if fed is null { return false }
            if fed.shape != self.input_shapes[index] { return false }
        }
        return true
    }

    #: Feed the plan and get its outputs, by the names the model gave them.
    #:
    #: `device` is "gpu" (the compiled graph), "ane" or "cpu" (the Core ML
    #: program, half precision on the neural engine), or "auto", which
    #: measures them and keeps the fastest.
    pub fn run(self, feeds: dict[str, Tensor], device: str = "gpu") -> dict[str, Tensor] {
        return self.routed(feeds, device, false)
    }

    #: `run`, returning as soon as the work is queued: on the engine or the
    #: CPU the Core ML program runs off this thread (`InferenceRouter.submit`),
    #: and reading an output waits for it. A detector that submits frame `n`
    #: and then prepares frame `n + 1` on the GPU keeps both devices busy.
    pub fn submit(self, feeds: dict[str, Tensor], device: str = "gpu") -> dict[str, Tensor] {
        return self.routed(feeds, device, true)
    }

    fn routed(self, feeds: dict[str, Tensor], device: str, queued: bool) -> dict[str, Tensor] {
        if self.freed { throw RuntimeError("this Plan has already been freed") }
        if device == "gpu" { return self.run_gpu(feeds) }
        let router = self.router
        if router is null {
            if device == "auto" { return self.run_gpu(feeds) }
            throw RuntimeError(f"this plan has no Core ML program to run on {device}")
        }
        var ordered: list[Tensor] = []
        for name in self.inputs {
            let fed = feeds.get(name, null)
            if fed is null { throw ValueError(f"the plan's input {name} was not fed") }
            ordered.push(fed)
        }
        let names = self.inputs
        let direct = self.run_gpu
        let gpu_path = fn(given: list[Tensor]) -> list[Tensor] {
            var keyed: dict[str, Tensor] = {}
            for (index, name) in names.enumerate() {
                keyed[name] = given[index]
            }
            let made = direct(keyed)
            return [made[name] for name in self.outputs]
        }
        let produced = if queued {
            router.submit(ordered, gpu_path, device)
        } else {
            router.run(ordered, gpu_path, device)
        }
        var out: dict[str, Tensor] = {}
        for (index, name) in self.outputs.enumerate() { out[name] = produced[index] }
        return out
    }

    #: Where "auto" currently sends this plan's calls.
    pub fn route(self) -> str {
        let router = self.router
        if router is null { return "gpu" }
        return router.route()
    }

    #: The router behind `run`'s other devices, or null when the graph could
    #: not be recorded.
    pub fn inference_router(self) -> InferenceRouter? { return self.router }

    #: The compiled graph alone, on the GPU.
    pub fn run_gpu(self, feeds: dict[str, Tensor]) -> dict[str, Tensor] {
        var handles: list[int] = []
        for name in self.inputs {
            let fed = feeds.get(name, null)
            if fed is null { throw ValueError(f"the plan's input {name} was not fed") }
            handles.push(fed.buffer().handle_of())
        }
        var produced: dict[str, Tensor] = {}
        var out_handles: list[int] = []
        for (index, name) in self.outputs.enumerate() {
            let tensor = Tensor(self.output_shapes[index])
            produced[name] = tensor
            out_handles.push(tensor.buffer().handle_of())
        }
        __prim__.graph_run(self.handle, handles, out_handles)
        return produced
    }

    pub fn free(self) -> void {
        if self.freed { return }
        self.freed = true
        __prim__.graph_plan_free(self.handle)
        let router = self.router
        if router is not null { router.free() }
        self.router = null
    }
}
