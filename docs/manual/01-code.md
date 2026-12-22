# 1. How the multi-Mac code wraps a training job

This is the implementation companion to [installation and commands](01-commands.md). The Model, Data, Loss and Optimizer are the four pieces to identify in an existing PyTorch project. Keep a working single-machine reference and select one of the three entry paths below. The [examples index](../../examples/README.md) identifies an executable adapter and a pinned upstream model for each case.

An ordered gather restores sample order. It cannot make a batch-dependent forward independent. Local training BatchNorm computes statistics at each physical call and updates running buffers. Changing widths or assigning rows to another replica can change the loss and gradients even in a serial replay. Check [same-call controls and recovery](rc2-build3-three-macs.md#numerical-scope) and evaluate convergence on a held-out set.

## Path A. Wrap a normal model in a user-owned Python loop

Use this path when you already have a standard loop and independent forwards. In an existing wrapper, set `cluster.rank_microbatches` for independent local widths or `cluster.microbatch_limits` for successive pool calls and enable `training.profile_steps` for the [call and wait records](09-global-batches.md#read-the-evidence). An objective that compares rows can run on the complete ordered output. Keep the original model factory, criterion, data order, gradients, and optimizer.

~~~python
from lulouchi import parallelize
from lulouchi.monitoring.training import record_step

with parallelize(build_model(), "pool.toml") as model:
    optimizer = make_optimizer(model.parameters())
    for step, (inputs, targets) in enumerate(train_loader, 1):
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)
        loss = criterion(output, targets.to(model.device))
        loss.backward()
        optimizer.step()
        record_step(step=step, images=len(inputs), loss=float(loss.detach()))
~~~

The coordinator receives the input batch from your loader. `parallelize` splits the leading batch dimension according to the pool weights, starts forward on its own MPS and the selected workers, then assembles the output in original sample order. PyTorch's backward sends each worker the upstream gradient for its output shard. The wrapper gathers the results and adds parameter gradients at the coordinator. The coordinator's optimizer sees the resulting global gradient once. When the parameters change, this path can send the updated weights to workers. It is the simplest integration path and can be communication-heavy for a large model or small workload. [Wrapped model and autograd bridge](../../lulouchi/core/torch.py) · [Remote worker](../../lulouchi/worker.py)

Use [gradient replay](09-global-batches.md#replay-an-independent-encoder) to release internal graphs between physical blocks. For an existing native pool set `training.gradient_replay = true` and keep the loop above. If training BN needs all rows, [select independent layers](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch) around it.

Keep the user script responsible for its own scheduler and checkpoint if it owns the entire loop. For a model containing training-time operations that depend on the complete batch, use a supported layer-level placement or a workload adapter with an explicit, verified contract. Native BatchNorm statistics, a global contrastive loss and stochastic operations require particular attention. [Layer-level API](../../lulouchi/core/layers.py)

If a particular batch has an externally defined row assignment, the [optional manual forward](../../lulouchi/misc/sharding.md) accepts positions for each Mac. The next ordinary call uses the usual policy. Most scripts need only the loop above.

## Path B. Prepare a workload where the data are read on each node

Run `prepare sync` and `prepare env` first. The launcher gives each participant a checked copy of the same ordered input and code. Place the factory and data/optimizer functions in importable Python modules. In the iNaturalist example the factory calls the original TorchVision ResNet, the dataset preserves the official class IDs and uses the declared transforms, and the optimizer stays on the coordinator.

~~~toml
[model]
file = "model.py"
factory = "network"

[workload]
dataset = "dataset"
loss = "loss"
optimizer = "optimizer"
shard_contract = "rank_local_sample_mean"
~~~

The `rank_local_sample_mean` declaration describes the iNaturalist example's native training BatchNorm running on each rank's physical microbatch. If the forward is sample-independent, declare the independent contract. A comparison with a different native BatchNorm partition can legitimately have different statistics. State that explicitly in a quality comparison. Each layer contributes its measured update count to the [running buffer merge](../../lulouchi/misc/runtime.md#replay-and-running-statistics).

When a mask or token can be ignored, equal numbers of images or sentences do not imply equal loss weight. An adapter can supply `loss_sum` and `loss_units`, with a registered independent expected denominator. For two ranks, the combined mean is `(numerator1 + numerator2) / (units1 + units2)`. The framework checks counts before updating. The COCO example returns a sum and exact CPU valid-pixel counts. A mismatch stops the update. [Workload contracts](../../lulouchi/core/workload.py) · [Local data, gradient assembly and counters](../../lulouchi/fixed_training.py) · [Segmentation adapter](../../examples/native_training/replica_workloads.py)

The short probe resets the initial model before comparing candidate plans. It samples actual read time, forward and backward time, physical memory and coordination time. On a prepared job, `train fit` uses the validated plan and commits one optimizer update for the whole effective batch. The prepared path sends current parameters to workers and aggregates their gradient results. Inspect that traffic when interpreting gains. [Probe and update loop](../../lulouchi/core/job.py)

## Path C. Keep complete replicas resident and exchange gradients

For the DETR and YOLOS examples, each participating Mac loads the same frozen source revision and initialization, picks its assigned part of the registered sample order, reads its images locally, runs the original model, and produces the local gradient. Before the exchange, the pair agrees on the global batch metadata, such as the number of targets and the padded image canvas. The examples multiply each native loss component by its own local-to-global denominator ratio. This preserves the global objective and the original loss coefficients.

The two ranks exchange flat FP32 gradients once per update. They sum the gradients, run the same clipping and AdamW step, and copy the updated parameters into their local MPS replicas. Normal updates do not transfer images, activations or backbone weights. Checkpoint slots are local to each machine; the example publishes a shared recovery position only after the model digests agree. Existing short-window and full-epoch logs record both directions' byte counts. This resident transport example targets a pair. The three-Mac prepared example in Chapter 7 uses Path B. [Resident gradient transport](../../lulouchi/core/resident.py) · [DETR adapter and exchange loop](../../examples/native_training/detr_resident.py) · [YOLOS adapter](../../examples/native_training/yolos_resident.py)

## System configuration and the acceptance loop

1. Keep the explicit interpreter path, address, and SSH host verification in the pool. Put each dataset on its participating node if the selected case reads locally. Read the actual rank list before measuring.
2. Fix the initial checkpoint, seed, sample order, effective batch and update count. Probe safe physical microbatches and the shard split against the original single-machine reference.
3. Check the math before treating speed as useful. Independently verify valid counts or full-model gradients at the physical shape you will actually train. Record actual microbatch arrays from the trace.
4. Use the selected plan for training and keep the loss, data coverage, wait, transport and resource records. Use the same run directory and original configuration for supervised resume. Evaluate drift with a small matched setup before assigning long GPU time.
5. When using `train adaptive`, put deterministic sample construction in `mean_loss(pool, epoch, first, count)` and export `optimizer(parameters)`. The framework can change physical batching while retaining a numeric fixed effective batch. A verified checkpoint contains the model, optimizer, cursor, and RNG state. Use `--mps-recovery` at initialization for pressure-aware cache release and process restart. For join and removal of a verified extra worker, use the separate `train elastic` path.

## Optional cleanup between runs

For the native parallelize interface, request **process-local** garbage collection and MPS cache release at an idle boundary. Wait for the previous backward pass, finish the optimizer update and drop references to old batches first.

    receipts = model.memory_stats(include_thermal=True, release_cache=True,
                                  collect_garbage=True)

Each participating process synchronizes MPS, collects Python cycles and releases unused allocator blocks. The returned rows include python_collected and post-release memory counters. Ordinary sampling does none of this. With release_cache alone, the existing synchronize and cache release behavior is unchanged. This API keeps live tensors, the optimizer and remote backward tickets intact. Close the pool to end its remote worker. Collect on the controller again after the model and optimizer go out of scope if a new run follows.

## Follow changing unified memory use in a native pool

For a pool with [rank-local widths](09-global-batches.md#independent-local-widths), attach the existing monitor once after creating your PyTorch optimizer. Keep the training loop unchanged.

~~~python
monitor = model.physical_memory(target=0.60)
handle = monitor.bind(optimizer)
# Run the usual training loop.
handle.remove()
~~~

This example checks the pool once at binding and after each optimizer step. It reduces a pressured rank by one item after repeated warnings. A rank already at one cannot shrink. To permit recovery, pass `item_bytes=[local_cost, worker_cost]` to `bind`, using conservative additional byte costs measured for this workload and each Mac. Only previously reduced widths are eligible. Inspect `monitor.latest`, `monitor.last_adjustment` and the `pool-memory` change records. Use one hook per pool and remove it before changing limits manually or closing the pool.

A hook failure comes **after** the current optimizer step. Stop before the next batch and verify the committed cursor before recovery. A post-step hook cannot prevent an allocation failure inside a step or infer a valid checkpoint. Check actual peak allocation separately. If a step may take more than the monitor's freshness interval, poll within the step or expect recovery evidence to expire.

For custom accumulation or monitoring between calls, use the manual interface below instead of the hook. The 70% non-free target below illustrates a workload-specific choice. The default hard floor is 20% real free. The native monitor requires an explicit target. Create one monitor per pool. Poll it before starting work, between microbatches and after each optimizer update. Calls use the existing memory request on each Mac. There is no polling thread.

```python
monitor = pool.physical_memory(target=0.70, stop_free=0.20,
                               window=5, hits=3, seconds=3, recovery_steps=5)
rows = monitor.sample()
for batch in batches:
    # The workload keeps its effective batch, sample order and loss normalization.
    # train_one_update polls sample() between physical microbatches.
    train_one_update(pool, batch, counts, monitor.sample)
    rows = monitor.sample(step_complete=True)
    new_counts = monitor.adjust(counts, item_bytes=measured_costs)
    if new_counts != counts:
        counts = new_counts
        monitor.sample(release_cache=True, collect_garbage=True)
```

Here `counts` contains one physical microbatch limit per rank in pool order. Supply conservative incremental costs in bytes per item from a representative probe. The loop in this manual example owns accumulation. With the native rank mode, apply changes using `pool.set_rank_microbatches(new_counts)` between logical updates. The pool owns sharding and tails. If the minimum is reached, stop or recover from a verified checkpoint. A hot rank cannot shrink below one item.

Each reading reports `physical_margin_bytes` as the target fraction times physical RAM minus current non-free RAM. Only actual free pages count as free. Negative values indicate overshoot. The scheduler uses this signed margin, including changes made by other applications. MPS driver allocations are already included in non-free RAM. The separate allocator safeguard uses the current driver allocation plus room to the hard free floor, bounded by Metal's recommended working set and any lower positive environment ceiling. This backstop handles transient growth, never authorizes a larger microbatch and does not reserve memory. A trigger at the target freezes increases. The example requests a decrease on three of five samples or three continuous seconds. The monitor latches the request until a boundary. It restores only a previously reduced size after five clean steps with enough headroom throughout, one item at a time.

A live poll must return every participant in order under one request ID. The coordinator measures elapsed time locally and checks that each rank's own sample time advanced. The default `max_age=3.0` seconds bounds the round trip, gaps between polls for recovery, and reuse in `adjust`. Direct observations also require recent wall timestamps. A missing, late or stale rank invalidates recovery evidence for the entire pool. Read `memory_action_reason` on each row to distinguish the original trigger from a hold during recovery. A changed boot ID, physical capacity or swap counter invalidates the monitor. Requalify before resuming.

Read `physical_free_bytes`, `inactive_bytes`, `speculative_bytes`, `compressed_bytes`, pressure and swap counters on each Mac. Mach free includes speculative pages, which are subtracted to match the free row of `vm_stat`. Inactive pages may be file-backed. Their count alone establishes neither a leak nor how many pages macOS can reclaim. Process footprint, MPS tensors and MPS driver allocations overlap. Never add them to physical occupancy. A cache release affects the job only and offers no guarantee about inactive pages.

Invalid readings, host changes, swap activity, abnormal pressure, serious thermal conditions and the free floor stop processing. Sampling cannot guarantee the absence of spikes between calls. Avoid running multiple controllers for the same process. Ordinary `memory_stats()` leaves allocator settings untouched. A legacy `target` allocation now also uses real free pages and respects the free floor. Historical `system_used_bytes` is a separate estimate.
