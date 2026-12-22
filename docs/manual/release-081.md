# RC1 operator notes and evidence for 0.8.1

For the subsequent release candidate see [RC2 package scope](release-081rc2.md). These measurements and the original wheel hash belong to RC1.

Use the wheel, source and hashes supplied together. Keep the wheel, its exact hash, the environment lock and each topology's own receipts. A branch checkout may contain changes made after the original wheel was built. This chapter separates those changes from measurements of Build 1.

## Installation and compatibility

The historical RC1 tests below used a different wheel. For a new exercise, follow [the current installation steps](01-commands.md#download-and-verify-the-release) and record the version, build and checksum. For offline work, use the same absolute wheelhouse directory on every node.

The independent pair check used two arm64 installations with Python 3.11.9, PyTorch 2.7.1, torchvision 0.22.1 and fallback disabled. Each passed `pip check`, the isolated import check and the MPS doctor calculation. A fresh interpreter was created on each Mac. Both directions used a verified SSH login via the Thunderbolt bridge.

| Node | Physical memory | GPU cores | macOS | Initial free | Thermal state | Swap in use |
|---|---:|---:|---|---:|---|---:|
| M3 Ultra | 512 GiB | 80 | 27.3 | 458.4 GiB | Nominal | 0 |
| M2 Ultra | 192 GiB | 76 | 27.2.1 | 147.6 GiB | Nominal | 0 |

The one-off 256 MiB SSH stream delivered about 1.23 GB/s from M3 to M2 and 0.87 GB/s in reverse. Five ping packets each way averaged about 0.55 ms with no loss. Those measurements cover the bridge and SSH. GPU memory bandwidth must be measured independently.

## What worked without training script changes

The original 0.7.0rc4, 0.7.0rc5 and Build 1 starter scripts used the installed Build 1 wheel. On the M3 alone and with the M2 as a worker they printed the same losses at six decimal places, 1.146004, 1.084124 and 1.028566. Each optimizer step used 17 examples. Only the pool configuration changed. This check covers the user loop. Private test doubles and old readers need their own checks.

[Gradient replay](10-pair-check.md#check-gradient-replay) passed all six ordered 8, 23 and 24 row comparisons against the single-device reference, including the global loss, gradients and AdamW update. The training BN rejection and full-batch BN control also passed. Replay is opt-in. Keep a stateful layer outside the replayed block. These tests do not establish SyncBN equivalence, lower memory use or faster training.

## Native MPS results

Both 2.7.1 checks exited 1. Each exposed seven native failures and one count discrepancy. Three strided Smooth L1 combinations, frozen channels-last BN backward, the channels-last encoder, combined copy and cast, and trilinear 2× interpolation failed. All three mask reductions produced 16,909,312 for 16,909,311. The scoped loss, ordinary layouts, two-stage conversion, bilinear resize and the sampled Linear products passed. Keep fallback disabled. Use the [operator-specific controls](../../lulouchi/misc/mps-native.md) and qualify the actual graph. Do not generalize the successful resize result from a newer PyTorch build to 2.7.1.

## Operational boundaries

The [two-Mac procedure](two-mac-081.md) covers data verification, plan selection, recovery and elapsed time. The CLI owns staging, probe qualification, gradient exchange, accounting and checkpoint recovery. The operator chooses the hardware, verifies trust and supplies the workload, limits and candidate layouts. A separate fault-injection harness, a file comparison or a command timer is an acceptance aid. No agent, remote model or external training scheduler takes part.


## Audited prefix

One identical local 128-image prefix, effective batch eight, no dynamic moves and a checkpoint every four updates produced the following results. Both ledgers cover 16 updates. Both runs used numerical auditing, which changes timing.

| Coordinator and worker | Selected shards | Physical calls | First loss | Last loss | Training seconds |
|---|---|---|---:|---:|---:|
| M3 alone | 8 | 4 + 4 | 9.601468 | 7.754551 | 5.071 |
| M3 with M2 | 5 and 3 | 3 + 2 and 2 + 1 | 9.694190 | 5.543880 | 15.716 |

The first merged gradient norms and all-layer BN digests already differed at update one. Matching image positions alone cannot prove gradient equivalence. Different physical boundaries change the local training statistics. These results alone cannot isolate the cause. Compare identical boundaries and per-example inputs before attributing a difference to a backend or a link.

## Independent controls after the original run

**First divergent update.** A separate, operator-specified control compared 4 + 4 physical calls on the M3 against one four-example call on each device. The input digests matched for all 16 updates. The first loss was 9.601468086 on the M3 and 9.601468563 on the pair. Two independent runs of the second block with identical initial weights and identical input bytes gave summed losses 38.342643738 on the M3 and 38.342647552 on the M2, before any gradient exchange. The difference divided by eight accounts for the observed first-step loss gap. This isolates a local numerical difference. It does not identify a specific faulty Metal kernel or explain all later drift. Local BN and reduction order still matter.

**Recovery.** An isolated wheel built from the revised sources repeated the two interruptions at observed cursor 40, durable cursor 32. The new per-example digests agreed across all 128 examples in the three comparisons. Each recovered fit matched its own uninterrupted 5 + 3 control on all 16 losses, denominators, calls, gradient digests, BN digests and post-step model and optimizer digests. The final checkpoint tensors were also compared directly on CPU. The [reader](two-mac-081.md#read-the-numerical-audit) reported a difference at update one for the cross-device comparison, as expected.

**Budget.** With a one-second budget and two paired layouts, the original wheel once continued for 16 probe updates over 15.4 seconds of measurement and returned a complete plan. That plan was excluded. A timeout had shared an exception type with operating system errors, and the implementation depended on delivery of one alarm. The exact point at which the original alarm was lost was not established. The revision uses an independent elapsed-time check. On rerun, the state was `probe_budget`, no plan was published and fit refused to start. A deliberate training-link interruption instead exercised link retry.

**Preparation.** The same verified prefix used 128 metadata hits and zero content reads in each of the source, local replica and worker replica on repeat sync. A forced verification rehashed all 128 in each tree. A separate configuration without its own receipt failed before probing. The two replay endpoints returned 16 updates and one or two resource histories respectively. Both ranks used the recorded prepared interpreter. During one additional control, concurrent Python setup processes overlapped preflight. The check refused to start. The rerun passed after setup ended. No system application or service was stopped.

**Legacy tests.** All 294 original tests passed in the pinned environment. Running the unchanged 0.7.0rc4 tests against the new binary produced six errors in 129 cases. The 0.7.0rc5 suite produced seven errors and one failure in 137. Historical fixtures lack the meter, physical free byte or swap-in fields. Some bypass measured probe eligibility or expect older rollback timing and a different pressure transfer. Keep the new evidence requirements. Retest the application with current fixtures and readers. A passing introductory loop does not imply compatibility with those private internals.

## Historical evidence only

Earlier 0.8.0rc1 runs exhausted three 600-second budgets at 113, 115 and 113 probe updates, with no complete split comparison. All three were classified as link errors. The older 0.7.0rc4 six-layout exercise used 48 updates. Earlier probe timings do not supply a baseline for a later epoch.

Archived 0.8.1rc1 Build 1 logs show a 48-update three-device probe and an operator-stopped three-device fit. It recorded 60 updates, 76,800 images and a durable cursor of 64,000. After trials at steps 5 and 15 the runtime accepted the first change at step 10 and rolled the second back at 20. There is no complete epoch in that record. Prior elastic trials returned to the original pair at 160 and 248 after negative measured gains. A separate candidate interruption left cursor 112 unchanged. Successful admission, subsequent removal and readmission remain unverified. The two-Mac exercise cannot reproduce three-device membership.

The old detector, FashionMNIST and resident-runner results have different contracts. Historical DETR matching differences require checking the actual assignments even when a command returns zero. Use the [detector guide](05-detr.md) for per-image matching. The earlier COCO count issue and full COCO epoch, and a new YOLOS-Ti backward run, remain outside this two-Mac image-classification result.

## Diagnostic limits and reproducible evidence

The [case summary](pair-081.json), [prefix results](pair-081-prefix.csv) and [issue register](pair-081-issues.csv) separate the original wheel from the working revision. The next revision passed 305 tests. Adding the [epoch receipt reader](two-mac-081.md#export-a-completed-epoch) and counter checks brought the passing suite to 308. Use the exact package from the run when interpreting a receipt.

Two operator controls used the small prefix. A 16-second budget left one complete layout after 11 probe steps. The revision reported `probe_budget` and did not authorize a fit. A deliberately tight 20% **occupied** ceiling rejected both layouts on the M2 worker without forcing an allocation failure. The original diagnostic reported a training failure. After correction the same control returned `resource` and produced no selection. Keep the free floor **above 20%** on every node throughout. Restore the 60% occupied probe ceiling for the measured profiles.

One initial link drill missed its target when the command-line SQLite reader failed to open the live database. Exclude that attempt. The replacement observer used a read-only Python SQLite connection with the write-ahead log visible, verified the durable checkpoint and recorded the actual signal before checking recovery. Never use an immutable view of a live database.

## First full synchronization

The original wheel hashed 500,000 images (44,865,244,723 file bytes) in 112.2 seconds on the source. During the next local transfer there was no terminal output for over four minutes even though the staging directory grew. The revised [preparation command](01-commands.md) reports elapsed time during transfer and per-node environment setup. A simulated slow operation verified stderr output and shutdown on failure. A fast copy produced no waiting message. The suite passed 310 tests. The original copy ran to the verification stage without intervention. The timing of that copy belongs to the original wheel.

## Independent full epochs on Build 1

[Run summary](pair-081-epochs.csv) · [Probe trials, decisions and node counters](pair-081-epochs.json) · [Committed sample ranges and calls](pair-081-ledger.csv) · [Reproduce the checks](two-mac-081.md#full-epoch)

The original wheel ran the unmodified torchvision ResNet-50, FP32, 10,000 labels, cross entropy and SGD with seed 197. Each device read JPEGs locally, with zero loader workers. A recovered local archive was completed from the official source and checked before extraction. The data manifests, environment keys and wheel hashes matched. Each run had its own short probe with one warmup and three timed updates from offsets 0 and 250,000. The operator supplied candidate vectors. The framework selected among measured layouts.

| Solo | Selected microbatch | 50-step images/s | Full images/s | Training s | Fit process s | Outer command s | Last loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 Ultra | 320 | 193.39 | 189.95 | 2,632.28 | 2,645.04 | 2,645.68 | 8.98760 |
| M2 Ultra | 96 | 183.86 | 179.72 | 2,782.14 | 2,795.12 | 2,795.81 | 8.87509 |

Both independent solo fits ran concurrently, each on its own Mac. Each committed 390 updates of 1,280 images and a tail of 800. The reader checked all rank positions, loss denominators, call sizes and the SHA-256 of the final generation at step 391. M3 made 1,563 physical calls. M2 made 5,469. The M2 probe's raw rate at width 160 was 186.43 images/s. The balanced selector chose 96 at 186.15 images/s within its 1% tolerance. All ten solo layouts passed the probe ceiling.

Peak physical occupancy during fit was 18.80% on M3 and 39.23% on M2. The MPS driver peaked at 32.01 and 11.69 GiB, respectively. GPU samples averaged 84.2% and 94.1%. Neither solo run had a complete memory-bandwidth counter series. The faster M3 had lower sampled GPU use. Both recorded nominal thermal samples, zero compression and unchanged swap counters. Do not infer numerical equivalence from equal sample counts.

**Time accounting.** Training time ends with the last update. The fit process includes setup and final persistence. The outer time comes from `/usr/bin/time -p`. The active pipeline adds sync, environment, probe and report commands timed to whole seconds. A reported zero can mean a sub-second command. These costs exclude unrelated idle time, downloading, unpacking and creating the input directories. The first two-node sync took 959 seconds and is charged to the M3-led configuration only. For the M2 input path the operator made a separate directory of hard links to the verified immutable staged image files on that Mac. The M2 solo sync rehashed both trees in 268 seconds. The M3 solo sync reused 500,000 unchanged entries in each tree in 40 seconds. These are observed setup paths with different cache histories. Use the training and outer fit comparisons for like-for-like timing.

### M3 as coordinator

The initial preflight detected an unclassified Python interpreter in the last sample. Its origin is unknown. The process ended independently. A new run with identical options qualified all six layouts. The 12-second failed attempt is included in setup time. The balanced selector chose 736 + 544, with physical limits 368 + 136, at 326.46 images/s in the probe. The first 50 updates delivered 309.96 images/s. All 391 updates delivered 307.20 images/s. The tail split was 460 + 340. M3 contributed 287,270 images and M2 contributed 212,730.

Training took 1,627.60 seconds, or 61.73% greater throughput than the faster solo result. The outer fit took 1,642.73 seconds, a 37.91% time saving. Including the initial transfer and qualification, the observed active pipeline took 2,833.73 seconds. The cached M3 solo pipeline took 2,913.68 seconds, a difference of only 2.74%. The first-copy cost and uneven cache state matter to that comparison.

The average complete delivery gap was 170 ms and coordinator wait was 114 ms. At step 90 the runtime tried 690 + 590. Its comparison window showed a smaller gap (343 to 178 ms) but a slower step (4.082 to 4.237 seconds). After five updates it rolled back to 736 + 544. Accepted updates remained in the ledger. The layout change applied only to future work.

M3 and M2 reached 26.47% and 42.33% physical occupancy. The highest measured inactive values were 50.31 and 50.66 GiB. Swap counters held steady, pressure stayed normal and all available thermal readings were nominal. M3 reported a 43.25% high DRAM residency ratio. M2 reported 212.24 GB/s from a byte counter. These different units cannot establish a comparative memory bandwidth ranking. No physical limit was reached during this fit.

### M2 as coordinator

The reverse route used the same verified image bytes and environment key, with a new project receipt. All three trees reused 500,000 unchanged entries apiece. The operator reversed the original six candidate vectors to keep each device's proposed widths attached to the same hardware. All six passed. The new probe selected 640 + 640 with limits 160 + 320 at 251.24 images/s. The first 50 updates reached 253.09 images/s. The fit ended at 248.46 images/s over 500,000 images, with 250,200 read by M2 and 249,800 by M3. The last loss was 8.88354.

At step 5 the runtime tried 680 + 600 with the same widths. At step 10 it reverted to 640 + 640. The gap improved from 1.130 to 0.833 seconds. Step time rose from 4.727 to 4.779 seconds, outside the 1% allowance. Both directions exercised a live rollback for delivery imbalance. Neither accepted a persistent change, changed its microbatch limits during fit or hit a memory ceiling. There was no artificial memory exhaustion. The smaller diagnostic cap and regression fixtures cover other paths separately.

Peak physical occupancy was 38.25% on M2 and 21.54% on M3. The MPS driver peaked at 16.93 and 48.49 GiB. Sampled GPU use averaged 73.0% and 56.7%. M2 reported 223.95 GB/s and M3 reported a 37.19% high DRAM residency ratio. Thermal samples were nominal, swap counters were unchanged and physical free stayed above the floor. Inactive memory was recorded separately throughout. These observations cannot predict behavior under long-running high pressure.

### Which direction completed first?

| Coordinator | Training s | Fit process s | Outer command s | Active pipeline s | Throughput gain vs M3 solo | Mean delivery gap s | Mean coordinator wait s |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 | 1,627.60 | 1,641.92 | 1,642.73 | 2,833.73 | 61.73% | 0.170 | 0.114 |
| M2 | 2,012.42 | 2,026.63 | 2,027.36 | 2,382.36 | 30.80% | 1.284 | 1.284 |

The M3-led job was faster when training. The M2-led job reused the prepared pool, so its active pipeline was shorter. Compared with the fastest solo pipeline, the observed time savings were 2.74% and 18.24% respectively. The comparison has one uninterrupted fit per setup. It does not measure run-to-run variation or symmetric cold starts. Both full fits saved time on this workload. For other models, add a worker when measured savings over the intended number of updates cover setup, transfer and synchronization.

**Per-update means in seconds.** Weight send and gradient return are coordinator-side transport intervals. Gradient delivery includes the preceding work. Overlapping intervals must not be added to infer wall time.

| Coordinator | Rank | Loader wait | MPS forward | MPS backward | Weight send | Gradient return | Complete delivery |
|---|---|---:|---:|---:|---:|---:|---:|
| M3 | M3 | 1.390 | 0.844 | 1.632 | — | — | 3.897 |
| M3 | M2 | 1.026 | 0.637 | 1.340 | 0.230 | 0.599 | 3.955 |
| M2 | M2 | 1.342 | 0.690 | 1.513 | — | — | 3.582 |
| M2 | M3 | 1.200 | 0.731 | 1.410 | 0.633 | 0.677 | 4.866 |

The reverse route spent longer delivering weights to the worker. The M3 worker was also assigned more rows than the M2 worker in the other direction. Hardware, input membership, cache state and wire direction changed together. The data do not isolate a hardware bottleneck.

### Separate operator experiment

After all four complete runs the operator supplied seven layouts to a fresh M2-led probe. [Read the probe-only comparison](pair-081-manual.json). In this probe the original 640 + 640 control measured 253.27 images/s with a 1.185-second gap. The framework selected 704 + 576 at widths 141 + 288 with 277.74 images/s and a 0.619-second gap. At 800 + 480 the gap reached 0.208 seconds but throughput fell to 273.16 images/s. Neither alternative has a complete fit. Use candidate splits on both sides of equal shares when reversing roles. Choose by measured throughput and compare delivery among close alternatives.

### Audit limits

The four-run comparator checked the prepared workload, seed, environment, data manifest, initial model, effective batch, exact opposite roles, step boundaries, final slot and digest. Each fixed fit used a single uninterrupted process. The observations establish coverage and timing. Local training BN, floating-point reduction order and different physical batches can change loss trajectories. The 128-image interruption controls compare the same layout to itself. A different layout needs an independent numerical evaluation. No three-node admission, full three-node epoch or post-admission disconnect was run in the pair exercise.
