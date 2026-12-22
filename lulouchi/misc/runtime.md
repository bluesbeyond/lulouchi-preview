# Runtime troubleshooting for multi-Mac PyTorch

Use synthetic inputs to isolate the first changed boundary. Enable `training.profile_layouts` for shapes and storage or `training.profile_steps` for synchronized timing. Disable both for ordinary throughput measurements. The [native integration guide](../../docs/manual/09-global-batches.md) lists the pool options, receipts and run-log query.

## Cross-rank objectives

**Symptom.** An eight-row group runs on two devices but the loss or update changes. Consider two classes, two instances per class and two views per instance. In a 5 + 3 split, rows five and six of the ordered group land on different ranks. Computing a separate loss on each rank loses one adjacent comparison. Even an even split can remove cross-rank negatives. No weighting of shard-local means can restore comparisons that were never computed.

**Resolution.** Wrap only the independent encoder with `parallelize`. Gather in original row order, form the positive and negative masks over all rows once and let autograd route each seed. Keep labels, grouping and the original optimizer in the user's loop. A model that mixes rows during forward needs separate analysis. Keep the relevant operation on the complete group or select independent layers. The runtime cannot infer a grouping rule or recover a pair absent from the loader.

**Check.** Compare a single-process reference with 5 + 3, then compare 24 rows in two 7 + 5 calls with one 14 + 10 call. For 23 rows compare 7 + 5 then 6 + 5 with 13 + 10. Check order, global loss, input and parameter gradients, frozen buffers, parameters and AdamW state after one step. A forward call does not necessarily mark an optimizer step. By default the pool keeps contributing graphs until their backward passes. The native replay option changes that lifetime.

## Replay and running statistics

A repeatable output does not prove that a second training forward is safe. For a synthetic BatchNorm layer with momentum 0.1, zero running mean and a batch mean of [7, 8], one pass writes [0.7, 0.8] and a second writes [1.33, 1.52]. Both passes normalize with the current batch. An output-only test can miss both the counter increment and the changed evaluation state.

Use fixed statistics for an independent pooled encoder. When training requires the full batch, distribute eligible Linear or Conv2d layers with `parallelize_layers` and run the surrounding BN once on the coordinator. For a prepared rank-local workload compare with a serial reference using the identical physical blocks in rank order. For one layer let B be the common starting running buffer, A the accumulated buffer, R the worker's final buffer, m its fixed momentum and k its actual counter delta. Compose the next state as `R + (A - B) * (1 - m)**k` for both mean and variance. Skip zero updates. With momentum zero only the count changes. A frozen layer and a reused layer need different deltas even on the same shard. This composition preserves the local-statistics contract. Global statistics during training need a different forward and backward.

For replay, compare retained and recomputed receipts with the [two-Mac tool](replay_check.py). Require matching output structure and gradient masks. Check input and parameter gradients, unused heads, running buffers and AdamW state. A replayed output view can pin a large intermediate allocation after detaching. The runtime copies an oversized representation on its original device. It also retains inputs until backward. Do not infer driver savings from graph lifetime alone.

An RNG, version, hook or output mismatch invalidates the update. Stop before stepping the optimizer. Restore from a clean checkpoint if any custom code could have changed application state. The replay checks cannot roll back user writes. Keep the encoder deterministic and move external effects outside its forward. Rerun with `gradient_replay = false` for comparison.

## Backing storage

A contiguous slice can still reference an entire prefetch allocation. Check `storage_bytes` against `numel() * element_size()` and inspect `offset`. A zero offset does not guarantee compact storage. For example, the first ten rows of a 48 × 46 int64 table use 3,680 bytes while the backing allocation is 17,664 bytes.

The [transport helper](../batch_tree.py) detaches the outgoing shard, transfers it to CPU and clones an offset or oversized view with preservation of dense layout where possible. Compare `shards` with `sent` and the worker's `received`. Check gradient seeds and return payloads independently. If bytes remain high, distinguish model updates and framing from input storage. No fixed byte threshold can describe all valid inputs.

For data already on each Mac, send integer coordinates or indices to a local reader. `cluster.plan_columns` checks one integer tensor and its final dimension. It cannot create a reader, check data contents or convert images into coordinates. Keep the source image and prefetch buffer out of the model arguments.

## Layout boundaries

First record metadata at the point of failure. This helper records no tensor values.

~~~python
from lulouchi.batch_tree import tensor_layouts
print(tensor_layouts([prediction, target]))
~~~

1. **Frozen BatchNorm backward.** Freezing parameters and running in evaluation mode still permits a gradient into the input. A previous channels-last failure also reproduced on a single device. Compare ordinary and channels-last inputs and parameter layouts on one Mac using identical shapes and a differentiable input. Hold the frozen buffers fixed. If it fails there, isolate the specific backward operation before investigating a remote transfer. Run a local materialization experiment only at the suspect boundary and measure its memory cost.
2. **Loss input after gather.** A contiguous result shaped `[B, 5, D]` has strides `[5D, D, 1]`. The slice `prediction[:, :4]` has shape `[B, 4, D]` but retains those strides. For `B > 1` and positive `D` it has a gap between rows. Inspect both operands immediately before Smooth L1. Compare a local contiguous copy of the affected operand with the original slice using the same reduction and gradient. The pool cannot see views created after return.

Compare the controller input, split view, packed tensor, worker receive, device input, output, worker send, gather inputs, gathered result and upstream seeds. Only a mismatch at one of these boundaries implicates that stage. Do not force a global layout conversion. CPU checks leave both Metal paths open. To close a case, record OS and PyTorch versions, dtype, shapes, strides, offset, storage bytes and whether the operation passed on one device, equal and unequal splits and a tail. Verify gradients against the same reference.

## Single-Mac MPS checks

Run the installed checker on an idle Mac. It uses generated inputs, reports layout metadata and a pass or failure stage for each case, and exits with status 1 if any case fails. It emits no tensor values. A failing kernel case does not change the model, the loss or pool defaults.

~~~sh
python -I -B -m lulouchi.misc.mps_layout
~~~

On one M3 Ultra with macOS 27.3 and PyTorch 2.12.0, the following FP32 checks produced these observations. They apply to these shapes and software versions only.

| Operation | Cases | Observation |
| --- | --- | --- |
| Smooth L1 forward | A slice of shape `[8, 4]` with stride `[5, 1]`, paired with an expanded target with stride `[0, 1]` | Neither copy, input-only copy and target-only copy each failed with a stride error. Copying both operands immediately before the loss passed the gradient check. |
| Frozen BatchNorm2d | Input shape `[8, 4, 5, 6]`, fixed affine parameters, evaluation mode and differentiable input | Ordinary storage matched the analytical gradient. Channels-last storage failed in backward. |
| Conv, frozen BatchNorm, pooling and linear head | Input shape `[8, 3, 4, 5]`. Compare the input gradient with an FP32 CPU reference at `atol=1e-5`, `rtol=1e-4`. | Ordinary storage matched. The channels-last variant completed backward but failed the gradient comparison. This combined check cannot attribute the mismatch to a specific kernel. |

For the first case, keep the original objective and denominator. Try `F.smooth_l1_loss(prediction[:, :4].contiguous(), target.contiguous())` after the gather, preserving the original loss options. The synthetic [update comparison](../../tests/test_rank_calls.py) keeps the two copies at this boundary. For the frozen layer, compare with the model and input in ordinary contiguous format under the same weights before enabling channels-last. Check unaffected layers and gradients first. A local workaround leaves the underlying Metal behavior open.

## BatchNorm statistics

An independent forward permits the original global loss after gathering. Training-mode BatchNorm mixes examples before the gather. Different local means and variances can change the logits, gradients and running buffers even when the final loss divides by exactly the same count.

- The native split wrapper rejects recognized training BatchNorm or a module that lacks running statistics. Keep the coupled layer on the full batch and pool independent layers if appropriate. With a single unsplit local call the original module owns its buffers.
- A prepared job that deliberately declares rank-local semantics computes local statistics per physical microbatch. For tracked fixed-momentum BatchNorm, the coordinator composes running means and variances in shard order. For a peer with `k` updates, multiply the difference between the current and initial buffers by `(1 - momentum) ** k`, then add the peer's final buffer. Add the peer's actual update count to `num_batches_tracked`. Check all three buffers and the physical grouping, including the tail.
- Calibration after training re-estimates buffers for evaluation using fixed weights. It cannot change gradients already applied. Synchronized BatchNorm would require shared statistics and matching backward communication across participants. This release does not silently enable it.

## Memory decisions

1. Read each Mac separately. Mach free includes speculative pages. Subtract them once to match `vm_stat` free pages. Compute occupancy as physical capacity minus that real free count. Track inactive, speculative, compressor storage, pressure and swap-in/out counters alongside it. Inactive pages do not establish a leak or a guaranteed reclaimable amount.
2. Compare process footprint with live MPS tensors and driver allocations before and after a completed update. They overlap. A growing live set can indicate retained graphs or outputs. Stable live tensors and elevated driver memory can warrant an idle cache check. Keep the optimizer and active backward tickets alive.
3. At an idle boundary only, use `pool.memory_stats(release_cache=True, collect_garbage=True)` for a synchronized job-local collection. Resample under the same conditions. A falling driver counter does not guarantee the same change in real free or inactive pages. Never purge the system, restart a host or terminate another process to improve a reading.
4. The default hard floor is 20% real free. A 70% non-free target is one optional experiment. The native monitor freezes upward decisions on the first target crossing, latches the affected host after repeated or sustained crossings and restores at most one previously reduced item with sufficient headroom. Inspect `memory_action_reason`. A late, incomplete or replayed poll invalidates the recovery window. Boot, RAM or swap changes require requalification. An old stress result cannot replace a new sample.

## Placement decisions

Read `physical_calls` for executed sizes and `probe-rejection` for discarded tiers. A single rank's service advantage may disappear when paired with a slower peer. Hold effective batch and sample windows fixed. Check synchronized step time, arrival gaps and actual coordinator wait. An RPC wait can include transport, serialization and worker execution.

When a larger call exceeds a ceiling, discard higher sizes for that changed rank. If independently chosen sizes exceed the ceiling together, the prepared probe retries the measured common reference. Without a safe reference or enough completed layouts, stop and qualify smaller starting sizes. A timeout cannot certify an incomplete trial. After admission, use the [balance and recovery rules](../../docs/manual/08-recovery.md) to distinguish a transient warning, a trial increase and a hard stop.

## CPU regression command

From the tagged source with PyTorch and cloudpickle installed, run the focused synthetic suite. It uses a local CPU worker for the transport protocol.

~~~sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   nice -n 15 python -B -m unittest tests.test_batch_runtime tests.test_physical_memory tests.test_train_memory tests.test_probe_policy tests.test_pair_tools
~~~

[Case index](README.md) · [Numerical cases](numerics.md) · [Verify a pair](../../docs/manual/10-pair-check.md)

## When driver allocation leads free-page counters

A prompt RPC response only establishes when the worker answered. Its operating-system counters may still describe an earlier allocation. In a controlled two-Mac test, the worker's driver allocation grew from 58 to 70 GiB while the reported free page count stayed flat. A calculation based on current driver bytes plus reported free headroom would have increased the allocation limit by about 12 GiB. Holding the graph without further growth let the two readings converge. The delay varies. Do not add a fixed sleep to a training loop.

For a native physical target, take the first sample before building the batch graph. For each Mac, compare its current driver bytes and real free bytes with its own previous sample. An increase in driver bytes without a corresponding decrease in real free bytes is an outstanding allocation. The guard deducts that amount from the planning margin and hard headroom. A later decrease in free pages or release by the driver settles it. A new monitor on the same pool cannot reset the starting reserve. Requalify the pool after a boot, capacity or swap change.

- `physical_free_bytes` is the operating-system reading after excluding speculative pages. Keep inactive, compressed, process, tensor and driver measurements separate.
- `physical_margin_bytes` is the raw distance to the configured non-free target. `pending_driver_bytes` tracks unaccounted growth. `planning_margin_bytes` is the remaining scheduling margin after that reserve.
- The hard floor defaults to 20% real free. Keep the soft target below 80% non-free. The first hold caused only by that reserve reports `pending_driver_growth`. Repeated crossings can lower the width. At minimum width, an optimizer post-hook may raise after the update. Use a verified committed cursor to resume. Never infer a rollback from the exception.
- Release exhausted application-owned prefetch mappings at a safe boundary. Releasing idle MPS cache can reduce driver bytes while leaving inactive mappings untouched. Neither operation promises a specific amount of system memory. Do not purge the machine.

## Prepared fit stops after waiting for a worker

A coordinator may finish its local backward long before the gradient reply. Previously, a background memory reading captured during that wait could appear after the optimizer boundary in the next update. The balance check then rejected the timestamp even when both Macs had ample free memory.

The meter now takes its VM timestamp and queues that reading under the same lock, after slower device queries. The coordinator drains the queue after gradient merge and again before publishing the optimizer update. These readings contribute to the same update's system peak, MPS peaks and pressure checks. A hard warning still stops the job. Per-rank timestamp checks remain enabled.

Check each rank's records in its own clock domain. Compare the oldest reading of one update with the latest of the previous one. Never use another Mac's clock or a cached allocation to fill a gap. Keep the failed run, then prepare the current wheel on every node, repeat the probe in a fresh directory and verify the committed ranges with the matching inspector. An uncommitted attempt does not establish extra optimizer progress.
