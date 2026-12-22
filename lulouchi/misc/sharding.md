# Assign specific rows to each Mac

For a normal native loop, keep `logits = pool(images)`. The pool assigns rows and gathers the outputs in order. Use [`manual_forward`](sharding.py) only when the application already knows which Mac must process each row. No new sampler, registration or worker code is required.

## A six-image example

Suppose an MNIST experiment compares two devices against an existing assignment. The controller processes even sample IDs and the worker processes odd IDs. Shuffling interleaves them. A ratio alone cannot express this rule.

| Position in this batch | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Sample ID | 12 | 7 | 36 | 90 | 15 | 88 |
| Mac | Controller | Worker | Controller | Controller | Worker | Controller |

In a [native pool](../../docs/manual/01-code.md), replace just the forward for this batch. Pass **zero-based batch positions** in pool order, controller first. The input to the loss still has the loader’s original row order.

~~~python
from lulouchi.misc.sharding import manual_forward

optimizer.zero_grad(set_to_none=True)
logits = manual_forward(pool, [[0, 2, 3, 5], [1, 4]], images)
loss = criterion(logits, labels.to(pool.device))
loss.backward()
optimizer.step()
~~~

For a fresh batch, derive the assignment from metadata in the same order as the images. Repeated sample IDs occupy distinct positions.

~~~python
sample_ids = [12, 7, 36, 90, 15, 88]
rows = [[], []]
for position, sample_id in enumerate(sample_ids):
    rows[sample_id % 2].append(position)
~~~

Use `manual_forward(pool, rows, images)` when both Macs have work. If this rule leaves a Mac idle, the active-rank requirements below still apply. Choose batches that satisfy the rule. Only use ordinary `pool(images)` when placement is genuinely optional.

## Run the check

Use the [complete rc2 installation](../../docs/manual/01-commands.md#use-the-supplied-wheel) and a [trusted two-Mac pool](../../docs/manual/10-pair-check.md#one-setup-command). Run the following with the installed controller interpreter and the generated pool file. Both Macs need MPS. The [example](manual_mnist.py) draws six synthetic 28 × 28 grayscale digits in memory. No download, dataset or pretrained weights are needed.

~~~sh
"$PY" -I -B -m lulouchi.misc.manual_mnist "$LAB/pool.json"
~~~

The check compares logits, cross-entropy, gradients and one SGD update with a single-Mac FP32 reference. With no local limits it prints `[[4], [2]]`. With `cluster.rank_microbatches = [3, 1]` it prints `[[3, 1], [1, 1]]`. Both executions use six images and one update. The example passes image tensors. Routing does not create local dataset caches.

## Contract and limits

- Call `manual_forward(pool, rows_by_rank, /, *args, **kwargs)` with an open `parallelize` or `open_pool` instance. Each inner sequence may also be a one-dimensional CPU int32 or int64 tensor. Include each position exactly once. Missing, duplicate, negative and out-of-range positions fail before dispatch.
- Supply one sequence per Mac. The first `min(batch_size, number_of_macs)` participants each need at least one row. Only the remaining trailing entries can be empty. A one-row tail on two Macs accepts `[[0], []]`. Skipping the controller or a middle worker is unsupported.
- The helper packs the requested rows for one native dispatch and restores output order with differentiable indexing. It handles batch-first tensor arguments and nested results, including keyword arguments and scalar options. Nonidentity permutations need extra storage. Keep the original targets, loss denominator and optimizer.
- Manual ownership overrides `shard_weights` only during that call. The prior setting is restored on return or exception. Use the pool from one caller at a time. The usual `rank_microbatches` caps and optional gradient replay still apply. The older `microbatch_limits` wave mode repartitions a batch, so the helper rejects it.
- Keep the forward sample-independent. Placing rows on the same Mac does not guarantee a single physical call. For coupled views, pack them in one leading row. Training BatchNorm and replay retain their [usual restrictions](runtime.md#replay-and-running-statistics). Prepared `train fit` jobs keep their existing planner.
- The application chooses positions. [GroupSampler](selection.md) chooses batch membership. The pool handles placement, gather and gradient transport. The ordinary call records report per-Mac counts and physical calls. The helper adds no row IDs or tensor values to logs.
