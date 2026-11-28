#: Token and learned positional embedding layers.
import std.gpu.host as accel
from std.os import env
from std.random import Random
from ..ops import gather_rows
from ..ops import add, copy_into
from ..ops.attention import hand_to_graph
from ..tensor import Tensor
from .base import Layer

#: Lookup table: integer indices into rows of a `[vocab, dim]` weight matrix.
pub class Embedding: Layer {
    pub let vocab: int
    pub let dim: int
    #: How many indices a sample carries, which the layer learns when it is
    #: built. One means a single index a sample, which is the rank-one case.
    var span: int
    var table: Tensor?

    pub fn init(self, vocab: int, dim: int) {
        if vocab <= 0 or dim <= 0 { throw ValueError("Embedding vocab and dim must be positive") }
        self.vocab = vocab
        self.dim = dim
        self.span = 1
        self.table = null
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        self.span = max(1, input_units)
        if self.table is not null { return }
        let table = Tensor([self.vocab, self.dim], requires_grad: true)
        table.buffer().fill_uniform(-0.05, 0.05, rng.next_int())
        self.table = table
    }

    #: A batch of index rows, not only a single row of them.
    #:
    #: `gather_rows` wants the indices flat, so a `[batch, span]` block is
    #: read as `batch * span` lookups and the result put back as
    #: `[batch, span * dim]` -- which is the width the layer after this one
    #: was sized for. Without this the layer could not be used in a model
    #: that trains in batches at all, which is every model here.
    pub fn forward(self, x: Tensor) -> Tensor {
        let table = self.table
        if table is null { throw RuntimeError("Embedding has not been built") }
        if x.rank() < 2 { return gather_rows(table, x) }
        if x.rank() > 2 {
            throw ValueError(f"Embedding takes indices of rank one or two, got {x.shape}")
        }
        return gather_rows(table, x, [x.shape[0], x.shape[1] * self.dim])
    }

    #: One row of the table per index, keeping the indices' shape:
    #: `[batch, seq]` gives `[batch, seq, dim]`, `[n]` gives `[n, dim]`.
    #:
    #: `forward` is what a `Sequential` wants, a `[batch, seq * dim]` block
    #: the next layer was sized for; a transformer wants the rows kept apart,
    #: which is this. Both are the same gather, read under a different shape,
    #: and the gradient reaches the table either way.
    pub fn lookup(self, indices: Tensor) -> Tensor {
        let table = self.table
        if table is null { throw RuntimeError("Embedding has not been built") }
        var shape = [dimension for dimension in indices.shape]
        shape.push(self.dim)
        return gather_rows(table, indices, shape)
    }

    pub fn parameters(self) -> list[Tensor] {
        let table = self.table
        if table is null { throw RuntimeError("Embedding has not been built") }
        return [table]
    }

    pub fn host_eval_ready(self) -> bool { return self.table is not null }

    pub fn host_lookup(self) -> list[int] {
        if self.table is null { return [] }
        return [self.vocab, self.dim, self.span]
    }

    pub fn host_eval_forward(self, x: Tensor) -> Tensor {
        let table = self.table
        if table is null { throw RuntimeError("Embedding has not been built") }
        if x.rank() > 2 {
            throw ValueError(f"Embedding takes indices of rank one or two, got {x.shape}")
        }
        let shape = if x.rank() < 2 {
            [x.size, self.dim]
        } else {
            [x.shape[0], x.shape[1] * self.dim]
        }
        let output = Tensor(shape)
        accel.gather_rows(table.buffer(), x.buffer(), output.buffer(), x.size, self.dim, self.vocab)
        return output
    }

    pub fn output_width(self) -> int { return self.span * self.dim }

    pub fn free(self) -> void {
        let table = self.table
        if table is not null { table.free() }
        self.table = null
    }

    fn __str__(self) -> str { return f"Embedding({self.vocab}, {self.dim})" }
}

var _position_view: int = -1

fn position_view_on() -> bool {
    if _position_view < 0 {
        let text = env("JAITENSOR_POSITION_VIEW")
        _position_view = if text is not null and text == "0" { 0 } else { 1 }
    }
    return _position_view == 1
}

#: Learned positional embeddings: row `p` of a `[max_seq, dim]` table is added
#: to every sequence's position `p`.
#:
#: `forward` takes `[seq, dim]` or `[batch, seq, dim]` activations and adds
#: positions `0..seq`; `forward_at(x, start)` adds `start..start + seq`, which
#: is what a cached decoder feeding one token at a time needs. Only the `seq`
#: rows in use are gathered and they broadcast over the batch, so the
#: gradient reaches the table as one sum over the batch rather than `batch`
#: colliding atomic adds per row. `batch_first: false` takes `[seq, batch,
#: dim]`, to sit beside a sequence-first `MultiHeadAttention`; there the rows
#: are gathered once per sequence, since the batch is not a leading axis.
pub class PositionalEmbedding: Layer {
    pub let max_seq: int
    pub let dim: int
    #: Half-width of the uniform initialisation `build` draws from.
    pub let init_limit: float
    #: Whether a rank-three input is `[batch, seq, dim]` (true) or
    #: `[seq, batch, dim]` (false).
    pub let batch_first: bool
    var table: Tensor?
    var index: Tensor?
    var index_start: int
    var index_repeat: int

    pub fn init(self, max_seq: int, dim: int, init_limit: float = 0.05, batch_first: bool = true) {
        if max_seq <= 0 or dim <= 0 {
            throw ValueError("PositionalEmbedding max_seq and dim must be positive")
        }
        self.max_seq = max_seq
        self.dim = dim
        self.init_limit = init_limit
        self.batch_first = batch_first
        self.table = null
        self.index = null
        self.index_start = -1
        self.index_repeat = 0
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = input_units
        if self.table is not null { return }
        let table = Tensor([self.max_seq, self.dim], requires_grad: true)
        table.buffer().fill_uniform(-self.init_limit, self.init_limit, rng.next_int())
        self.table = table
    }

    #: The table's rows `start..start + seq` as `[seq, dim]`, recorded for the
    #: gradient when the table trains. When it does not -- generation -- the
    #: rows are contiguous, so this is a view of them: no index upload and no
    #: gather for every decoded token. Free it either way; a view's free
    #: leaves the table alone. `JAITENSOR_POSITION_VIEW=0` gathers anyway, for
    #: an A/B in one binary; read once.
    pub fn positions(self, seq: int, start: int = 0) -> Tensor {
        let table = self.table
        if table is null { throw RuntimeError("PositionalEmbedding has not been built") }
        if seq <= 0 or start < 0 or start + seq > self.max_seq {
            throw ValueError(
                f"positions {start}..{start + seq} run past the {self.max_seq} this table holds"
            )
        }
        if not table.requires_grad and position_view_on() {
            return table.view(start * self.dim, [seq, self.dim])
        }
        return self.gather_positions(table, seq, start, 1, null)
    }

    #: `x` plus positions `0..seq`.
    pub fn forward(self, x: Tensor) -> Tensor { return self.forward_at(x, 0) }

    #: `x` plus positions `start..start + seq`, for `[seq, dim]` or a
    #: rank-three batch of them.
    pub fn forward_at(self, x: Tensor, start: int) -> Tensor {
        if x.rank() < 2 or x.rank() > 3 or x.shape[x.rank() - 1] != self.dim {
            throw ValueError(
                f"PositionalEmbedding needs [seq, {self.dim}] or a rank-three batch of them, got {x.shape}"
            )
        }
        if x.rank() == 3 and not self.batch_first {
            let table = self.table
            if table is null { throw RuntimeError("PositionalEmbedding has not been built") }
            let seq = x.shape[0]
            if start < 0 or start + seq > self.max_seq {
                throw ValueError(
                    f"positions {start}..{start + seq} run past the {self.max_seq} this table holds"
                )
            }
            let rows = self.gather_positions(table, seq, start, x.shape[1], x.shape)
            let output = add(x, rows)
            hand_to_graph(output, [rows])
            return output
        }
        let rows = self.positions(x.shape[x.rank() - 2], start)
        let output = add(x, rows)
        hand_to_graph(output, [rows])
        return output
    }

    #: The table's rows at positions `start..start + seq`, each `repeat`
    #: times over, shaped `shape`.
    #:
    #: A gather that records reads its index again in the backward, which may
    #: come after several more forwards. Those can ask for another length or
    #: offset and replace the cached index, so a recorded gather reads a
    #: device copy of it instead, which the graph owns and frees with its other
    #: intermediates. Freeing the cached index for another then leaves every
    #: graph its own: two forwards of different lengths before one backward
    #: used to throw that the index had already been freed. A gather that does
    #: not record -- generation -- reads the cached index directly.
    fn gather_positions(
        self,
        table: Tensor,
        seq: int,
        start: int,
        repeat: int,
        shape: list[int]?
    ) -> Tensor {
        let cached = self.indices(seq, start, repeat)
        if not table.requires_grad { return gather_rows(table, cached, shape) }
        let owned = Tensor([cached.size])
        copy_into(cached, owned)
        let rows = gather_rows(table, owned, shape)
        let node = rows.creator
        if node is not null { node.extras.push(owned) } else { owned.free() }
        return rows
    }

    #: The index tensor for positions `start..start + seq`, each `repeat`
    #: times over, kept between calls: training asks for the same one every
    #: step. Only work already queued reads it -- a gather that did not record,
    #: or the copy a recorded one took -- so a different one is a new tensor,
    #: not an upload over the old, and the old one can go.
    fn indices(self, seq: int, start: int, repeat: int) -> Tensor {
        let held = self.index
        if held is not null and held.size == seq * repeat and self.index_start == start {
            if self.index_repeat == repeat { return held }
        }
        if held is not null { held.free() }
        var values: list[float] = []
        for offset in 0..seq {
            for _copy in 0..repeat { values.push(float(start + offset)) }
        }
        let made = Tensor([seq * repeat], values)
        self.index = made
        self.index_start = start
        self.index_repeat = repeat
        return made
    }

    pub fn parameters(self) -> list[Tensor] {
        let table = self.table
        if table is null { throw RuntimeError("PositionalEmbedding has not been built") }
        return [table]
    }

    pub fn output_width(self) -> int { return self.dim }

    pub fn free(self) -> void {
        let table = self.table
        if table is not null { table.free() }
        let held = self.index
        if held is not null { held.free() }
        self.table = null
        self.index = null
        self.index_start = -1
        self.index_repeat = 0
    }

    fn __str__(self) -> str { return f"PositionalEmbedding({self.max_seq}, {self.dim})" }
}
