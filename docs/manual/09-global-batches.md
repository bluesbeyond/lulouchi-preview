# 9. Keep a global loss across physical calls

For an existing PyTorch script, wrap the independent encoder once with `parallelize(encoder, "pool.json")`. Keep the loader, user loss, optimizer, scheduler and checkpoint code. If the script already uses `parallelize` or `open_pool`, the changes below are pool settings. They require no new training loop.

## Start with the existing forward

~~~python
import torch
from lulouchi import parallelize

with parallelize(encoder, "pool.json") as model:
    optimizer = torch.optim.AdamW(model.parameters())
    for inputs, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = objective(outputs, labels.to(model.device))
        loss.backward()
        optimizer.step()
~~~

The coordinator splits the leading dimension, restores row order and routes each gradient seed back to the corresponding graph. When examples in the loss depend on one another, compute it once over the gathered output. Keep the same labels and denominator even when a short final batch changes the split. The default native path uses even shares and retains the graphs until backward. Select only operations with independent forwards. Training BatchNorm, dropout and arbitrary cross-row operations can change results under splitting. The wrapper rejects known unsafe modules. For a coupled model, see [selected-layer placement](01-code.md).

## Replay an independent encoder

The installed wheel supports opt-in replay. Add the following options to the existing `[training]` table.

~~~toml
[training]
gradient_replay = true
profile_steps = true
~~~

Only the first option enables replay. Profiling is optional. JSON accepts the same boolean keys under `training`. Use the same build on both Macs. The default keeps the ordinary autograd graph. The [pair check](10-pair-check.md#check-gradient-replay) compares the two strategies on MPS.

Keep the loop above. Each rank briefly builds a graph for one physical block so the wrapper can distinguish differentiable outputs from detached heads. It drops the inner graph and retains the block inputs, parameter references, buffer snapshot and detached representations. Ordered gather gives the caller one complete set of rows. The caller evaluates the objective once. During backward each rank recomputes the blocks needed for those gradient seeds locally. The original ticket returns the gradients and the optimizer stays on the controller. The input payload stays on its assigned rank throughout backward. No sampler code, rank lookup or manual gradient split is needed.

Use this option only for deterministic, sample-independent, side-effect-free forwards. Keep parameters, buffers, modes and inputs fixed through the single first-order backward. The pool checks state versions, RNG changes and exact recomputed outputs. It rejects known unsafe modules and module hooks. It cannot prove arbitrary Python code pure or undo external state changes. Avoid random augmentation, I/O, mutable caches, in-place writes, custom generators and data-dependent side effects in the replayed region. After an error discard that update and restore the last good state before retrying. `torch.no_grad()` bypasses replay. The prepared `train fit` loop retains its own loss contract.

Inspect `model.last_batch["calls"]` after backward. For a 5 + 3 dispatch the `replay` object can contain `captured = [[5], [2, 1]]` and `recomputed = [[5], [2, 1]]`. A zero slot after backward means the block needed no gradient. Count the eight logical rows once. The [offline report](../../lulouchi/misc/selection.md) separates recomputation from owned work. A replay adds compute and exact comparisons can synchronize MPS. Measure the actual peak and complete update time on your own model.

## Keep training BatchNorm on the whole batch

When a network needs batch statistics, leave its BatchNorm layers in the original model. Select only supported independent operations by name. For example, with a projection named `projection` and a model already on MPS, put this context around the existing loop.

~~~python
from lulouchi import parallelize_layers

with parallelize_layers(model, ["projection"], "pool.toml") as receipt:
    train_one_epoch(model, loader, optimizer)
print(receipt.calls, receipt.shards, receipt.physical_calls)
~~~

The controller runs the surrounding network, including training BatchNorm, on the original batch. Each selected Linear or supported Conv2d can use the same replay setting. `calls[name]` counts logical forwards, `shards[name, sizes]` counts each dispatch including a short tail and `physical_calls[name, rank, size]` counts reported forward blocks. Rank zero is the controller. Check the receipt since unsupported signatures may run locally.

| Path | Statistics and saved buffers |
| --- | --- |
| Native split or replay of an entire module | Requires fixed BN statistics. Evaluation mode with missing running buffers still uses batch statistics and is rejected. Freezing affine weights alone leaves a training BN stateful. |
| Selected layers with BN outside them | Ordinary PyTorch updates on the complete batch. Unsplit local calls with replay disabled also keep normal PyTorch semantics. |
| Prepared `train fit` with rank-local BN | The training forward uses local statistics per physical block. For fixed momentum, merge running mean and variance in rank order using each layer's actual counter delta from the shared starting snapshot. Frozen, skipped and reused layers can contribute different counts. |
| Post-training calibration | A separate data pass can refresh evaluation buffers. It cannot reconstruct earlier training gradients. |

True synchronized BatchNorm needs coordinated statistics and backward across ranks. None of these buffer operations implements SyncBN. See [state changes and numerical checks](../../lulouchi/misc/runtime.md#replay-and-running-statistics) before comparing checkpoints.

## Optional sample selection

Most scripts can keep their existing PyTorch sampler. When an objective needs specific examples together, use your own `batch_sampler` or the [optional GroupSampler and pair_indices helpers](../../lulouchi/misc/selection.md). The sampler chooses membership and order for the logical batch. Each Mac can still process its own subset. A comparison between examples on different Macs belongs in the objective after gather.

When a forward itself needs every view of a sample together, pack those views inside a single leading row, for example `[samples, views, features]`. Have the encoder preserve the leading dimension in its output. The wrapper assigns complete rows. If the forward couples the whole batch, keep that operation on the coordinator and distribute only independent layers. The native pool has no callback for arbitrary row-to-device placement.

## Independent local widths

These settings are optional. `shard_weights` determines the relative sizes of contiguous shards. `rank_microbatches` limits each Mac’s local forward width within its assigned shard. A plain pool with only a worker configured divides eight rows evenly between the two Macs. The following diagnostic deliberately uses unequal shares to check that a loss can still compare rows on opposite sides of a cut. Keep these checks outside the training loop.

~~~toml
[cluster]
workers = [{host = "training-worker", python = "/absolute/venv/bin/python"}]
shard_weights = [5, 3]
rank_microbatches = [5, 2]

[training]
profile_steps = true
~~~

For eight rows the controller owns rows 1–5 and the worker owns rows 6–8. The controller sends one three-row shard. The worker runs 2 then 1, concatenates its outputs in order and sends one reply. A single backward ticket covers the worker's graphs. Read `model.last_batch["calls"][0]["physical_calls"]` for `[[5], [2, 1]]`. The [offline reader](../../lulouchi/misc/selection.md) counts two worker forwards and one worker backward receipt. This keeps a pair across the cut available to the original loss. There is no requirement for the application to know where the cut is.

| Logical rows | Shard weights | Local limits | Controller forwards | Worker forwards |
| --- | --- | --- | --- | --- |
| 24 | 14, 10 | 7, 5 | 7, 7 | 5, 5 |
| 23 | 14, 10 | 7, 5 | 7, 6 | 5, 5 |
| 23 | 14, 10 | 14, 10 | 13 | 10 |

`set_rank_microbatches([5, 3])` changes future calls without moving the cut. Pass a list when setting limits. If saving and restoring the tuple returned by `pool.rank_microbatches`, use `pool.set_rank_microbatches(list(saved) if saved is not None else None)`. The [optional optimizer hook](01-code.md#follow-changing-unified-memory-use-in-a-native-pool) changes limits at update boundaries. Profiling alone never changes them. A native prepared configuration inherits the measured shard weights and local limits unless explicit legacy wave limits were requested. A stricter explicit local cap wins. This preserves the measured maximum row count per local forward. A native global loss can retain all graphs longer than a prepared fit. Recheck peak MPS memory before reusing a size.

## Limit physical calls from configuration

Use the following earlier wave mode **or** independent local widths. Supplying both keys raises an error.

Add keys to the existing tables in a TOML pool, or use equivalent JSON. The controller is rank zero.

~~~toml
[cluster]
workers = [{host = "training-worker", python = "/absolute/venv/bin/python"}]
microbatch_limits = [7, 5]

[training]
profile_steps = true
profile_layouts = true
~~~

With neither limit configured, the wrapper makes one physical call using `shard_weights` or equal shares. With `microbatch_limits`, their sum sets the width of each consecutive block. Limits also set the relative shares for the final short block and take precedence over `shard_weights`. Only the available leading ranks participate in a very short tail. Keep each sample's views inside its row.

| Rows entering one model call | Limits | Physical calls in global order |
| --- | --- | --- |
| 24 | 7, 5 | 7 + 5 then 7 + 5 |
| 24 | 14, 10 | 14 + 10 |
| 23 | 7, 5 | 7 + 5 then 6 + 5 |
| 23 | 14, 10 | 13 + 10 |

With the default `gradient_replay = false`, the wrapper keeps graphs until backward. Smaller calls can reduce temporary workspace but retained activations can still dominate memory. The caller controls loss scaling and the optimizer step. [Gradient replay](#replay-an-independent-encoder) requires explicit opt-in. When an optimizer update spans multiple user calls, the wrapper knows only each call's row count. Keep the optimizer boundary and effective count in the job record.

## Send a plan to a local reader

When the model already reads data locally, set `cluster.plan_columns` to the number of integer fields per row. The wrapper then accepts a single int32 or int64 tensor shaped `[rows, columns]` or `[rows, views, columns]`. Extra tensor arguments and scalar options are rejected before dispatch. This check is for the input schema. The model must resolve the plan against equivalent data on each node. Ordinary pixel-input models still send their tensors. The framework cannot infer a reader from arbitrary pixel tensors.

A contiguous view can retain a much bigger storage allocation. The remote transport detaches that view and copies it only when needed to isolate its storage. A 48 × 2 × 46 int32 buffer occupies 17,664 bytes. A ten-row shard occupies 3,680 bytes. No universal payload ceiling applies. Copies break storage aliasing across the link. Model weights, buffers, gradients and framing add bytes beyond the plan.

## Read the evidence

Use the [fixed-work comparison](../../lulouchi/misc/arrival-check.md) to separate receipt gaps from time spent at joins.

Both profiling flags default to false. Step profiling synchronizes device work and affects timings. Layout profiling stores metadata only. Disable them after diagnosis.

- `model.last_batch` gives the logical row count and a list of physical calls with starting offsets and actual per-rank sizes. `last_shard_sizes`, `last_timings` and `last_layouts` describe the last physical call. Inspect the batch after backward for all gradient records.
- `forward_rpc` and `backward_rpc` give frame sizes and controller-side send and reply intervals. Reply time includes worker service and transport. `forward_ready_s` and `backward_ready_s` use one controller clock, from dispatch to local completion or remote reply. Per-rank `*_wait_s` is the gap to the last observed arrival. `*_join_s` is time the controller actually spent waiting at joins. Neither directly measures GPU idle time. Missing measurements stay unknown.
- With `train run --run-dir`, the same options write `pool-forward` and `pool-backward` records in `training.sqlite3`. Within a pool, match the forward ID and zero-based physical call index. These are execution records. Count optimizer commits from the training ledger.

~~~sh
sqlite3 runs/example/training.sqlite3 "SELECT stream,payload FROM records WHERE stream IN ('pool-forward','pool-backward') ORDER BY id DESC LIMIT 4"
~~~

## Isolate stride failures

Compare `input`, `shards`, `sent`, each worker's `received`, `input`, `output`, `sent`, then `gather_inputs`, `output` and `gradient_seeds`. Metadata includes shape, stride, storage offset, storage bytes, dtype, device and layout flags. No input values are recorded.

1. A frozen BatchNorm layer can still backpropagate into its input. A channels-last backward failure also observed on one Mac calls for a single-device reproduction with the same shape, model layout and frozen buffers. Compare ordinary and channels-last layouts before drawing a transport conclusion.
2. On the controller, taking `prediction[:, :4]` from a five-view result can leave the stride of the fifth view. Compare the gathered output with the two operands at the failing Smooth L1 boundary. Test materialization only there if the kernel requires it. A slice created after return is outside the wrapper's visibility.

See the [synthetic regressions](../../tests/test_batch_runtime.py), [MPS update checks](../../tests/test_rank_calls.py) and [standalone kernel checks](../../lulouchi/misc/runtime.md#single-mac-mps-checks). CPU equivalence covers ordering, the global loss, input and parameter gradients, frozen buffers and an AdamW update. Metal kernel behavior still needs separate verification on the affected device, including equal and unequal shards and a tail.

[Memory and recovery](08-recovery.md) · [Pair setup and verification](10-pair-check.md)
