# 11. From 0.6 and 0.7 to 0.8.1

**Which build should I install?** Use the [0.8.1 Public Preview](preview-081.md) on every Mac. [Check the wheel and source archive](01-commands.md#download-and-verify-the-release) before installation. The earlier versions below identify historical tests. [Upgrade a 0.7 project](upgrade-from-07.md) without replacing its training loop.

## What the original training interface promised

The 0.6 workflow started with a working PyTorch script. Wrap an independent forward with `parallelize`, create the optimizer on the wrapped parameters and keep the DataLoader, global loss, scheduler and checkpoint code. Change the pool configuration to add a Mac and rerun the same script. Each Mac holds a complete replica. A cross-row loss can use the ordered output. By 0.7.0rc4, users with batch-dependent forwards could [place selected independent layers](../../lulouchi/core/layers.py) and inspect `receipt.shards` to see which calls ran across Macs.

Early 0.7 acceptance called for matching wheels in clean environments, unequal shards and short tails, input gradients and parameter updates against a local reference, optional Lightning resume, node-local reads, durable progress and a replayable resource history. The following historical examples show what each check could establish.

| Exercise | Observed result | Limit of the evidence |
| --- | --- | --- |
| Native starter | The same 17 inputs gave three matching printed losses on one and two Macs. Saved model tensors matched at `rtol=1e-5`, `atol=1e-7`. | A model export alone leaves optimizer, RNG and cursor recovery untested. |
| [Prepared iNaturalist prefix](02-inaturalist.md) | A three-plan probe selected 6 + 2. The fit covered 128 images in 16 updates. | This checked setup and local reads. Requalify the split on today's workload. |
| Adaptive FashionMNIST | The pair raised the physical batch from 64 to 128 to 256 while committing 235 updates over 60,000 examples at effective batch 256. | This exercised the adaptive supervisor. A user-owned Torch loop controls its own optimizer boundaries. |
| [Recovery](08-recovery.md) | Early controlled tests compared resumed model and optimizer state after a simulated OOM or interrupted training link. An RC5 link drill later resumed at durable cursor 32 after reaching 40. | Verify the final ledger and checkpoint. Simulated failures leave sustained pressure recovery open. |

## What carried forward

| Milestone | What was available | Where to check |
| --- | --- | --- |
| 0.7.0rc4 | `parallelize`, `open_pool` and `parallelize_layers` already supported PyTorch training. The native wrapper split rows, gathered outputs in order and routed gradients. Prepared jobs could stage code and data, install environments, probe candidate layouts and replay measurements. Adaptive training already had checkpoints. Elastic worker admission was experimental. | [PyTorch API](01-code.md) |
| 0.7.0rc5 | Prepared multi-Mac fits required a matching measured shard comparison. They could shift work after repeated warnings or long waits, roll back a trial, resume from verified checkpoints and retry a failed link. The recorded sample cursor distinguished durable and discarded work. | [Measured epochs](inaturalist-resnet50-results.md) |
| After 0.7.0rc5 | The benchmark reports expanded while the package code stayed the same. | [Measured cases](appendix.md) |
| 0.7.0rc6 development | Optional BF16 and calibration at fixed shard boundaries preceded comparisons of synchronous splits. The memory controller gained counters for near misses. | [Changelog](../../CHANGELOG.md) |
| 0.8.0rc1 original build | The native wrapper gained successive pool calls through `microbatch_limits`, compact wire storage, optional integer input plans, layout metadata and a per-Mac memory monitor. Prepared probes checked actual calls, boot identity and physical peaks. The wheel included matched environment setup and a bounded pair check. | [Global batches](09-global-batches.md) |
| 0.8.0rc1 Build 2 | Prepared placement returned to complete gradient receipts. It identified the rank hitting a limit and sampled MPS peaks and controller traffic around computation. | [Probe policy](../../lulouchi/core/probe_policy.py) |
| 0.8.0rc1 Build 3 | Native `cluster.rank_microbatches` limits local calls independently of `cluster.shard_weights`. Existing `cluster.microbatch_limits` keeps its original behavior. | [Native wrapper](../../lulouchi/core/torch.py) · [Global losses and physical calls](09-global-batches.md) |
| 0.8.0rc1 Build 4 | Enable optional local gradient replay, verify BN updates per layer and distinguish recomputations from original rows. | [Global objective and BN placement](09-global-batches.md#replay-an-independent-encoder) · [Native MPS workarounds](../../lulouchi/misc/mps-native.md) |
| 0.8.0rc1 Build 5 | Use a single matching wheel and example tree. Account for pending MPS allocations on each rank and support [manual row placement](../../lulouchi/misc/sharding.md) as an optional call. | [Memory guard](../../lulouchi/physical_memory.py) · [Row placement](../../lulouchi/misc/sharding.md) |
| 0.8.1rc1 Build 1 | [Paired layout trials and independent calibration](release-081.md), progress, snapshot reuse, prepared elastic launch and numerical diagnostics. | [Review the evidence](release-081.md) |
| 0.8.1rc2 Build 1 | Deadline and resource checks, live status, whole-update audits, recovery on a pair and a verified epoch reader. | [Check RC2 scope](release-081rc2.md) |
| 0.8.1rc2 Build 2 | [Wheel-only three-Mac training](../three-mac-acceptance/README.md), generated jobs, native MPS checks, default cache receipts and installed result readers. | [Three-Mac measurements](rc2-acceptance.md) |
| 0.8.1rc2 Build 3 | [Controlled FP32 updates, qualification status and resource history](release-081rc2.md). | [M3-led pair](rc2-build3.md) and [independent all-M2 pool](rc2-build3-three-macs.md) |
| 0.8.1rc2 Build 4 candidate | Reserve recheck, trial explanations, monitor qualification, timing and interruption receipts. | [Independent local verification](rc2-build4.md) |
| 0.8.1 Public Preview · Build 2 | The 0.8.1 trainer, public packaging and installation checks. Qualify a new plan on the current pool. | [Release scope and limits](preview-081.md) |

## How the probe evolved and why completion time matters

RC4 and RC5 already allowed per-Mac limits. Their automatic search could raise several microbatch sizes in the same trial. RC4 compared measured throughput and optionally required a repeatable gain. With a physical target and no minimum gain, the RC5 selector looked for layouts within five percentage points of the target on every Mac and favored close arrivals among those layouts.

The rc1 probe treats the memory target as a ceiling. It can retain a smaller microbatch where increasing it fails to improve service. Build 2 added measurements of allocator use, comparable DRAM costs and synchronized MPS time on each rank to resolve close local rates. It then checks the selected combination under synchronous execution.

The rc4 planner and rc5 balancer used the time the coordinator finished receiving each gradient. The original rc1 planner preferred the earlier ready signal. A worker can finish computation first and deliver last.

Suppose the coordinator finishes locally at 300 ms. A worker signals readiness at 240 ms and its gradient reaches the coordinator at 350 ms. The worker signaled 60 ms early and delivered 50 ms late. Assigning it extra samples based on readiness alone can lengthen the update.

Build 2 restored the distinction between the two observations. For prepared jobs, compare `gradient_delivery_s` with rank zero on the same coordinator clock. The spread is the last delivery minus the first completion within each update. An early reply also counts towards the spread, even when coordinator wait is zero. Among safe layouts within 1% of the fastest eligible throughput, prefer the smaller mean spread. Keep `gradient_ready_s` and `gradient_return_s` for diagnosis. The return interval includes transport and host work.

For native pools, compare the signed differences from rank zero in `forward_ready_s` and `backward_ready_s` separately. Here each remote timestamp already represents a complete reply. Take absolute differences before combining phases so early and late replies cannot cancel. The [call records](09-global-batches.md#read-the-evidence) also show time blocked at each join.

## Choose how to split a native call

For eight ordered rows, add the following keys to the existing `[cluster]` table in this build. Keep the same model and training loop.

```toml
shard_weights = [5, 3]
rank_microbatches = [5, 2]
```

The coordinator owns the first five rows and runs them together. The worker owns the last three and runs two, then one. Check `pool.last_batch["calls"][0]["physical_calls"]` for `[[5], [2, 1]]`. The application computes one global loss and one update. The graphs can stay live until backward, so measure actual MPS peaks before claiming a memory saving.

Choose either `rank_microbatches` or `microbatch_limits` in a pool. The latter reproduces earlier calls. With `[5, 2]` the first pool call takes seven rows and the coordinator processes the final row alone. That gives six local rows and two remote rows. With `[7, 5]`, a 24-row batch makes two 7 + 5 calls. Check the [23-row tail](09-global-batches.md) as well. For a user-controlled trial with independent local sizes, call `pool.set_rank_microbatches([5, 2])` between updates in the first mode.

## Reading each Mac's contribution

- **Rows and calls.** A shard is the rank's share of a logical batch. Its microbatch limit controls how many rows it executes at once. The independent calibration probe varies one rank at a time, then measures combinations. A known ceiling on one rank can leave another rank's selection intact. The fit tests changes at update boundaries. A trial rollback changes future placement and preserves completed optimizer updates.
- **Memory.** RC4 and RC5 already recorded real free memory. Some allocator paths also used an estimate that discounted inactive pages. The rc1 guard uses real free pages on each Mac, with a default 20% floor. Review inactive pages, pressure, swap, the process footprint, MPS tensors and driver allocations separately. Those byte counts overlap. [Memory decisions](../../lulouchi/misc/runtime.md#memory-decisions)
- **Bandwidth and GPU.** Compare synchronized MPS time and observed driver peaks per rank. Byte counters measure whole-machine DRAM traffic. A controller's high-band residency is a fraction of time in labeled bands. Compare like units on the same Mac. SSH frame sizes and GPU busy percentages answer separate questions. [Probe procedure](acceptance.md#qualify-the-full-epoch-layout)

## What a run can prove

| Owner | Responsibility | Evidence |
| --- | --- | --- |
| PyTorch application | Choose samples, views, labels and valid comparisons. Keep a batch-wide objective on ordered outputs. In a native loop, decide when to call the optimizer. | Dataset order, valid pair counts, denominator, gradients and optimizer state |
| Native pool | Split independent forwards, transport shards, gather outputs and return gradients. The configured limits govern calls. | `pool-forward` and `pool-backward` records with profiling enabled |
| Prepared probe and fit | Compare measured plans, schedule rank work, merge gradients, update the optimizer and maintain recovery records for a supported loss contract. | `selection.json`, committed `steps`, `balance` and checkpoint records |
| Operator | Stage matching inputs, choose a safe workload and preserve comparable measurements. | Wheel digest, environment lock, device qualification and a matched single-Mac baseline |

For a crossed eight-row group, the application can use the optional [group sampler and pair indices](../../lulouchi/misc/selection.md) or its own DataLoader. The pool can send five rows to one replica and three to the other. Define the positive and negative comparisons over all eight gathered rows. A 5 + 3 split alone says nothing about which pairs belong in the objective.

After setup, the fixed training path uses Python, PyTorch and OpenSSH. It requires no coding agent or remote model service. Read a recorded run locally with `python -m lulouchi.misc.contribution RUN_OR_DB`. A worker's row share and backward replies establish participation. A speedup requires a matched baseline with the same work and timing boundaries.

## Historical benchmarks

These measurements predate rc1. Keep the workload, software, timing window and validation outcome alongside each result.

| Record | Interpretation |
| --- | --- |
| [iNaturalist ResNet-50](inaturalist-resnet50-results.md) | RC5 covered 500,000 images. Fit times were 50 min 39 s on the faster single Mac, 38 min 11 s on the matched pair and 33 min 48 s on three Macs. |
| [COCO LR-ASPP](coco-fixed-pool-results.md) | An RC4-derived test build ran on a coordinator and two workers. Going from two to three Macs reduced elapsed time from 193.54 to 176.79 seconds. Validation mIoU fell from 39.27% to 34.80%. |
| [DETR-R50](05-detr.md#matched-full-epoch-comparison) and [YOLOS-Ti](yolos-ti-full-epoch-results.md) | The later matched full-epoch tables cover 118,287 training images and 5,000 validation images. The DETR M2 time combines training with successful validation after recovery. The YOLOS-Ti table uses 925 updates, separate from the earlier 1,849-update pair run. [Timing definitions](appendix.md) |
| [FashionMNIST](03-fashion.md) | At batch 64 the faster single Mac took 2.91 seconds and the pair took 28.89 seconds. Replication and exchange can outweigh useful work. |

## What the historical MPS evidence leaves open

- An earlier LR-ASPP pressure experiment kept physical microbatches at 2,880 and 912 while changing the effective batch from 4,096 to 8,192. The measured gradient arrival gap fell from 6.86 to 4.53 seconds. The update count also fell from four to two. The experimental adapter changed the forward and loss reduction. Isolate placement effects by holding the effective batch and optimizer budget fixed. Its 60% operating target and 80% exploration reference were experiment settings.
- In the [YOLOS-Ti check](../../lulouchi/misc/numerics.md#linear-weight-gradients), a similar forward loss hid a large M2 gradient error at 14 images. Recheck parameter gradients and the actual update for each chip, shape, precision and tail. A passing shape on one Mac cannot qualify another.
- The [first rc1 arrival comparison](../../lulouchi/misc/arrival-check.md) kept a 5 + 3 assignment and split each shard **inside the test model**. With local caps 5 and 2, the median combined gap was 3.258 ms over eight timed updates. Sampled driver peaks matched the 5 and 3 case. This run predates Build 3's native option and never crossed a safety threshold.

## Upgrade from 0.7 or an earlier rc1 build

1. Verify the [source archive and wheel](01-commands.md) against the current checksums. A local tag from an earlier download may still resolve to the initial build. Compare the full commit with the published release.
2. Follow [pair setup](10-pair-check.md) in fresh environments. Run the [native MPS checks](../../lulouchi/misc/mps-native.md) separately on each Mac and compare [retained and replayed blocks](10-pair-check.md#check-gradient-replay). Keep the same wheel and dependency lock on every rank. Start in FP32. Qualify BF16 separately if selected.
3. Keep an existing native loop for independent forwards. Choose the split mode above and inspect actual row ownership. For cross-row objectives, preserve the complete group and check a split that separates a valid pair. Compare row order, global loss, gradients and one optimizer update. [Global losses](09-global-batches.md)
4. For a prepared multi-Mac fit, stage the workload again and run a fresh measured probe. Recheck the device, boot, swap and workload identity before relying on a plan. Keep prior run directories intact. [Recovery](08-recovery.md)
5. Compare matched timing windows, wait distributions and actual row counts. Qualify sustained pressure, rollback, frozen BatchNorm backward and post-gather loss strides on the target devices before relying on them. Keep full-epoch performance claims separate.
