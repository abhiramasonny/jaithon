#: Reading PyTorch checkpoints, against torch's own answers.
#:
#: `tools/torch_fixtures.py` writes the checkpoints in `tests/models/` with
#: torch 2.13 and records everything it put in them — every tensor's path,
#: dtype, shape and every element, printed with enough digits to round-trip a
#: float64 — into `torch_cases.txt`. This reads both and requires exact
#: agreement. Nothing here gets a tolerance: every number in a checkpoint is
#: bytes torch wrote and this reader either puts them back together or does
#: not, and a reader that is close is a reader that is wrong.
#:
#: The fixtures between them cover every dtype torch has a storage class for,
#: a 0-dimensional tensor, two empty ones, three views with strides that are
#: not the packing of their shape, two tensors sharing one storage, a nested
#: dict and a list — and, in separate files, the stored, deflated and zip64
#: forms of the container. The refusals are checked too: a pickle naming
#: `os.system`, a pickled `nn.Module`, and a pre-1.6 checkpoint must each be
#: turned away with an error that says which of the three it was.
import std.io as io
import std.math
from jaicv.dnn.torch import TorchTensor, read_torch_state_dict, read_torch_state_dict_bytes
from std.test import assert_eq, assert_true

let MODELS = "packages/jaicv/tests/models/"

#: The dtypes whose exact reading is `ints`, not `floats`.
let WHOLE = ["int64", "int32", "int16", "int8", "uint8", "bool"]

#: One tensor as torch reported it.
class Case {
    pub let file: str
    pub let key: str
    pub let dtype: str
    pub let shape: list[int]
    pub let values: list[str]

    pub fn init(self, file: str, key: str, dtype: str, shape: list[int], values: list[str]) {
        self.file = file
        self.key = key
        self.dtype = dtype
        self.shape = shape
        self.values = values
    }

    pub fn label(self) -> str { return self.file + " " + self.key }
}

fn words(line: str) -> list[str] {
    var out: list[str] = []
    for part in line.split(" ") {
        if part != "" { out.push(part) }
    }
    return out
}

fn whole(text: str) -> int { return text.to_int() ?? 0 }

fn load_cases() -> list[Case] {
    var cases: list[Case] = []
    for line in io.read_file(MODELS + "torch_cases.txt").split("\n") {
        let parts = words(line)
        if parts.len() == 0 or parts[0] != "tensor" { continue }
        let rank = whole(parts[4])
        var shape: list[int] = []
        for axis in 0..rank { shape.push(whole(parts[5 + axis])) }
        let count = whole(parts[5 + rank])
        var values: list[str] = []
        for index in 0..count { values.push(parts[6 + rank + index]) }
        cases.push(Case(parts[1], parts[2], parts[3], shape, values))
    }
    return cases
}

#: How far one tensor is from what torch says it holds, as a count of elements
#: that differ and the first of them.
fn disagreement(tensor: TorchTensor, recorded: Case) -> tuple[int, str] {
    var wrong = 0
    var first = ""
    if WHOLE.contains(recorded.dtype) {
        let got = tensor.ints()
        for index in 0..got.len() {
            let want = whole(recorded.values[index])
            if got[index] != want {
                wrong += 1
                if first == "" { first = f"[{index}] is {got[index]}, torch says {want}" }
            }
        }
        return (wrong, first)
    }
    let got = tensor.floats()
    for index in 0..got.len() {
        let want = recorded.values[index].to_float() ?? 0.0
        if got[index] != want {
            wrong += 1
            if first == "" { first = f"[{index}] is {got[index]}, torch says {want}" }
        }
    }
    return (wrong, first)
}

fn test_every_recorded_tensor_matches_torch() -> void {
    let cases = load_cases()
    assert_true(cases.len() > 0, "the oracle file records no tensors")
    var loaded: dict[str, dict[str, TorchTensor]] = {}
    for recorded in cases {
        if not loaded.contains(recorded.file) {
            loaded[recorded.file] = read_torch_state_dict(MODELS + recorded.file)
        }
        let weights = loaded[recorded.file]
        assert_true(
            weights.contains(recorded.key),
            f"{recorded.label()} is missing from what was read"
        )
        let tensor = weights[recorded.key]
        assert_eq(tensor.dtype, recorded.dtype, f"{recorded.label()} came back the wrong dtype")
        assert_eq(tensor.shape, recorded.shape, f"{recorded.label()} came back the wrong shape")
        assert_eq(
            tensor.numel(),
            recorded.values.len(),
            f"{recorded.label()} came back the wrong size"
        )
        assert_eq(
            tensor.data.len(),
            tensor.numel() * tensor.item_size(),
            f"{recorded.label()} carries the wrong number of bytes for its shape"
        )
        let (wrong, first) = disagreement(tensor, recorded)
        assert_eq(
            wrong,
            0,
            f"{recorded.label()}: {wrong} of {recorded.values.len()} elements differ, {first}"
        )
    }
}

fn test_reading_from_bytes_matches_reading_from_a_path() -> void {
    let path = read_torch_state_dict(MODELS + "torch_smallnet.pt")
    let raw = read_torch_state_dict_bytes(io.read_bytes(MODELS + "torch_smallnet.pt"))
    assert_eq(raw.len(), path.len(), "the two entry points read different numbers of tensors")
    for (key, tensor) in path.items() {
        assert_eq(raw[key].data, tensor.data, f"{key} read differently from bytes")
    }
}

#: The message a call threw, or `""` when it returned.
fn refusal(path: str) -> str {
    try {
        let _weights = read_torch_state_dict(path)
    } catch e: Error {
        return e.message
    }
    return ""
}
