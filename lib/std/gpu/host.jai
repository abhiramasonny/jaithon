#: CPU kernels over device buffers, backed by Apple's Accelerate framework:
#: BLAS GEMM on the matrix units, vDSP and vForce for the elementwise work,
#: LAPACK for host factorizations.
#:
#: Device buffers are shared memory, so these read and write them in place
#: with no copy. Each call waits for queued GPU work that touches a buffer it
#: reads or writes, and then runs on the calling thread before returning: a
#: GPU dispatch encoded afterwards sees its results. A chain of these never
#: waits past the first call, which is what makes a small model cheaper on
#: the CPU than a round trip through the queue.
from std.gpu.kernel import Buffer

fn _handle(buffer: Buffer?) -> int? {
    if buffer is null { return null }
    return buffer.handle_of()
}

#: Whether the CPU kernels can run here: an Apple device with Accelerate.
pub fn available() -> bool { return __prim__.gpu_host_available() }

#: Whether no queued GPU work still reads or writes `buffer`, so a CPU kernel
#: could touch it without waiting.
pub fn settled(buffer: Buffer) -> bool { return __prim__.gpu_buffer_settled(buffer.handle_of()) }

#: Whether GPU work was encoded on `buffer` after the host last waited for
#: it, or for anything encoded later. Unlike `settled` this follows only the
#: order of the program, never how far the device has got, so a choice made
#: from it comes out the same on every run.
pub fn pending(buffer: Buffer) -> bool { return __prim__.gpu_buffer_pending(buffer.handle_of()) }

#: `output = op(a) @ op(b)` on the CPU with the same epilogues as the GPU
#: GEMM: 0 none, 1 bias, 2 bias and ReLU, 3 bias and sigmoid, 4 bias and
#: tanh, 5 bias and GELU, 6 add a full `rows x columns` residual. With
#: `accumulate` the product is added to what `output` holds.
pub fn gemm(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer?,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    epilogue: int = 0,
    accumulate: bool = false
) -> void {
    __prim__.gpu_host_gemm(
        a.handle_of(),
        b.handle_of(),
        output.handle_of(),
        _handle(bias),
        rows,
        inner,
        columns,
        trans_a,
        trans_b,
        epilogue,
        accumulate
    )
}

#: Backward of `y = act(x @ w + b)`: writes whichever of `dw`, `db` and `dx`
#: are given. `activation` is 0 linear, 1 ReLU, 2 sigmoid, 3 tanh, applied
#: through the saved output `y`.
pub fn dense_backward(
    x: Buffer,
    w: Buffer,
    y: Buffer,
    upstream: Buffer,
    dw: Buffer?,
    db: Buffer?,
    dx: Buffer?,
    rows: int,
    inputs: int,
    outputs: int,
    activation: int
) -> void {
    __prim__.gpu_host_dense_backward(
        x.handle_of(),
        w.handle_of(),
        y.handle_of(),
        upstream.handle_of(),
        _handle(dw),
        _handle(db),
        _handle(dx),
        rows,
        inputs,
        outputs,
        activation
    )
}

#: Sparse softmax cross-entropy over raw logits: the summed loss of the rows
#: and how many rows' largest logit is their label. With `grad` it also
#: writes the gradient of the batch mean.
pub fn sparse_ce(
    logits: Buffer,
    labels: Buffer,
    grad: Buffer?,
    rows: int,
    classes: int
) -> tuple[float, int] {
    let found = __prim__.gpu_host_sparse_ce(
        logits.handle_of(),
        labels.handle_of(),
        _handle(grad),
        rows,
        classes
    )
    return (found[0], found[1])
}

#: One optimizer update of `count` parameters, the same arithmetic as the GPU
#: update kernel: `kind` 0 SGD, 1 Adam, 2 SGD with L2 decay, 3 Adam with L2
#: decay, 4 AdamW. `s1`, `s2` and `s3` are the kind's own settings: momentum,
#: Nesterov and nothing for descent, the two betas and epsilon for Adam.
pub fn param_update(
    value: Buffer,
    grad: Buffer,
    first: Buffer?,
    second: Buffer?,
    count: int,
    kind: int,
    step: int,
    rate: float,
    s1: float,
    s2: float,
    s3: float,
    decay: float
) -> void {
    __prim__.gpu_host_param_update(
        value.handle_of(),
        grad.handle_of(),
        _handle(first),
        _handle(second),
        count,
        kind,
        step,
        rate,
        s1,
        s2,
        s3,
        decay
    )
}

#: Copy row `indices[i]` of a `vocab x dim` table into row `i` of `output`.
pub fn gather_rows(
    table: Buffer,
    indices: Buffer,
    output: Buffer,
    count: int,
    dim: int,
    vocab: int
) -> void {
    __prim__.gpu_host_gather_rows(
        table.handle_of(),
        indices.handle_of(),
        output.handle_of(),
        count,
        dim,
        vocab
    )
}

#: The gradient of `gather_rows` for its table: zero the `vocab x dim`
#: `grad`, then add row `i` of `upstream` into row `indices[i]`.
pub fn scatter_add_rows(
    upstream: Buffer,
    indices: Buffer,
    grad: Buffer,
    count: int,
    dim: int,
    vocab: int
) -> void {
    __prim__.gpu_host_scatter_add_rows(
        upstream.handle_of(),
        indices.handle_of(),
        grad.handle_of(),
        count,
        dim,
        vocab
    )
}

#: Fold the first `count` floats of `x` into `output[0]`: `op` 0 sums them, 1
#: takes the smallest and 2 the largest, a NaN winning either of those.
pub fn reduce(x: Buffer, output: Buffer, count: int, op: int) -> void {
    __prim__.gpu_host_reduce(x.handle_of(), output.handle_of(), count, op)
}

#: Softmax of each row of a `rows x columns` matrix into `output`.
pub fn softmax_rows(x: Buffer, output: Buffer, rows: int, columns: int) -> void {
    __prim__.gpu_host_softmax_rows(x.handle_of(), output.handle_of(), rows, columns)
}

#: The column of each row's largest value in a `rows x columns` matrix, the
#: first one on a tie.
pub fn argmax_rows(x: Buffer, rows: int, columns: int) -> list[int] {
    return __prim__.gpu_host_argmax_rows(x.handle_of(), rows, columns)
}

#: `PA = LU` of a row-major `n x n` matrix by LAPACK: the packed factors and
#: the row each step swapped with, as `getrf` reports them.
pub fn lu_factor(values: list[float], n: int) -> tuple[list[float], list[int]] {
    let found = __prim__.gpu_host_lu_factor(values, n)
    return (found[0], found[1])
}

#: Solve `A X = B` from `lu_factor`'s factors of `A`, for a row-major
#: `n x wide` right-hand side: the swaps, then the two triangular solves.
pub fn lu_solve(
    factors: list[float],
    rows: list[int],
    n: int,
    rhs: list[float],
    wide: int
) -> list[float] {
    return __prim__.gpu_host_lu_solve(factors, rows, n, rhs, wide)
}

#: Lower Cholesky factor of a row-major symmetric `n x n` matrix by LAPACK,
#: reading its lower triangle, and -1; or an empty list and the index of the
#: first pivot that was not positive.
pub fn cholesky(values: list[float], n: int) -> tuple[list[float], int] {
    let found = __prim__.gpu_host_cholesky(values, n)
    return (found[0], found[1])
}

#: `A = U S V^T` of a row-major `m x n` matrix by LAPACK's `gesdd`: `U`, the
#: singular values descending and `V^T`, row-major, `full` giving the square
#: bases and `vectors` false leaving both empty; or null when LAPACK could
#: not answer (a value that is not finite, or no convergence).
pub fn svd(
    values: list[float],
    m: int,
    n: int,
    full: bool,
    vectors: bool
) -> tuple[list[float], list[float], list[float]]? {
    let found = __prim__.gpu_host_svd(values, m, n, full, vectors)
    if found is null { return null }
    return (found[0], found[1], found[2])
}

#: `A = QR` of a row-major `m x n` matrix by LAPACK's `geqrf` and `orgqr`:
#: `Q` as `m x k` and `R` as `k x n` for `k = min(m, n)`, or `m x m` and
#: `m x n` when `complete`; null when LAPACK could not answer.
pub fn qr(
    values: list[float],
    m: int,
    n: int,
    complete: bool
) -> tuple[list[float], list[float]]? {
    let found = __prim__.gpu_host_qr(values, m, n, complete)
    if found is null { return null }
    return (found[0], found[1])
}

#: Eigenvalues ascending and, with `vectors`, the row-major matrix whose
#: columns are their eigenvectors, of a symmetric `n x n` matrix by LAPACK's
#: `syevd`; null when LAPACK could not answer.
pub fn eigh(values: list[float], n: int, vectors: bool) -> tuple[list[float], list[float]]? {
    let found = __prim__.gpu_host_eigh(values, n, vectors)
    if found is null { return null }
    return (found[0], found[1])
}

#: Eigenvalues and, with `vectors`, unit right eigenvectors as columns, of a
#: general `n x n` matrix by LAPACK's `geev`; null when LAPACK could not
#: answer or found a complex pair.
pub fn eig(values: list[float], n: int, vectors: bool) -> tuple[list[float], list[float]]? {
    let found = __prim__.gpu_host_eig(values, n, vectors)
    if found is null { return null }
    return (found[0], found[1])
}
