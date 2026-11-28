#: Mixed-precision GPT training against float32, on a synthetic corpus so it
#: needs no download.
#:
#:     jaithon run examples/story_chat/amp_bench.jai -- <fp32|fp16|bf16> <seed>
#:
#: The corpus is a random bigram chain over `VOCAB` tokens with four likely
#: successors a token, so a model has about two bits a token to learn. Prints
#: the median step time and the held-out loss, evaluated in float32, after
#: `STEPS` steps; fp16 trains with a `LossScaler` and half-precision gradient
#: products, bf16 with bfloat16 gradient products and no scaling. One AdamW
#: over every parameter, stepped by `fused_step` with the gradient clipped
#: to a norm of 1.
import jaitensor as jt
import std.gpu as gpu
import std.os
from jaitensor import LossScaler, SparseCategoricalCrossentropy
from std.random import Random
from std.time import Instant
from .model import Config, GPT, Sampler, TokenFile, drop_grads, env_int, free_all
from .model import held_out_loss, held_out_starts

fn corpus(tokens: int, vocab: int, seed: int) -> TokenFile {
    let table = Random.with_seed(99)
    var successors: list[list[int]] = []
    for _token in 0..vocab {
        var row: list[int] = []
        for _k in 0..4 { row.push(int(table.next_float() * float(vocab)) % vocab) }
        successors.push(row)
    }
    let rng = Random.with_seed(seed)
    var data: list[int] = []
    var current = 0
    for _i in 0..tokens {
        data.push(current % 256)
        data.push(current // 256)
        let roll = rng.next_float()
        current = if roll < 0.05 {
            int(rng.next_float() * float(vocab)) % vocab
        } else {
            successors[current][int(roll * 4.0) % 4]
        }
    }
    return TokenFile(bytes(data))
}

fn median(values: list[float]) -> float {
    let sorted = values.sort()
    return sorted[sorted.len() // 2]
}

fn main() -> int {
    let args = os.argv()
    let arm = args[1]
    let seed = int(args[2])
    let vocab = env_int("VOCAB", 1024)
    let cfg = Config(
        env_int("GPT_LAYERS", 4),
        env_int("GPT_DIM", 384),
        env_int("GPT_HEADS", 6),
        env_int("GPT_SEQ", 128),
        env_int("GPT_BATCH", 16),
        vocab
    )
    let steps = env_int("STEPS", 400)
    let train = corpus(1 << 20, vocab, 1)
    let valid = corpus(1 << 16, vocab, 2)
    let model = GPT(cfg, seed: seed)
    let params = model.params()
    let opt = jt.AdamW(
        learning_rate: 1.0e-3,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1.0e-8,
        weight_decay: 0.1
    )
    let ce = SparseCategoricalCrossentropy(from_logits: true)
    let sampler = Sampler(train, seed)
    let scaler = if arm == "fp16" { LossScaler() } else { null }
    jt.set_matmul_precision(arm, backward: if arm == "bf16" { "bf16" } else { null })
    var times: list[float] = []
    var last = 0.0
    var block = Instant.now()
    for step in 0..steps {
        let lr = 1.0e-3 * min(1.0, float(step + 1) / 50.0)
        opt.set_learning_rate(lr)
        let (x, y) = sampler.next(cfg.batch, cfg.seq)
        let logits = model.forward(x)
        let loss = ce.forward(logits, y)
        let held = if scaler is not null { scaler.backward(loss) } else { loss.backward() }
        let norm = if scaler is not null {
            scaler.step(opt, params, max_norm: 1.0)
        } else {
            jt.fused_step(opt, params, max_norm: 1.0)
        }
        norm.free()
        drop_grads(params)
        free_all(held)
        if step % 20 == 19 {
            last = loss.download()[0]
            if step >= 40 { times.push(block.elapsed().to_seconds() / 20.0) }
            block = Instant.now()
        }
        free_all([loss, logits, x, y])
    }
    gpu.synchronize()
    jt.set_matmul_precision("fp32")
    let held_out = held_out_loss(model, valid, held_out_starts(valid, cfg.seq, 8 * cfg.batch))
    if scaler is not null { scaler.settle() }
    let scaling = if scaler is null {
        "-"
    } else {
        f"scale={scaler.scale} skipped={scaler.skipped_steps}"
    }
    print(
        f"amp\tgpt\t{arm}\t{seed}\teager\t{median(times) * 1000.0:.3f}\t{last:.5f}\t{held_out:.5f}\t-\t{scaling}"
    )
    model.free()
    return 0
}
