# RC2 Build 3 measurements on one and two Macs

These earlier runs used 0.8.1rc2 Build 3. See the [independent three-Mac study](rc2-build3-three-macs.md) for the same build and the [Public Preview](preview-081.md) for current installation and limits.

This M3-led study covered one and two Macs. The [independent Build 3 study](rc2-build3-three-macs.md) subsequently tested an all-M2 pool. The [earlier Build 2 study](rc2-acceptance.md) remains separate. Compare within each study.

## What the paired run gained

| Build 3 configuration | Training s | Images/s | Managed fit s | Fit images/s | First sync to finish |
|---|---:|---:|---:|---:|---:|
| A alone | 2629.74 | 190.13 | 2642.37 | 189.22 | ~47m54s |
| A and W1 | 1722.11 | 290.34 | 1736.40 | 287.95 | ~34m09s |

The pair gained **52.71% in training throughput** and 52.18% in managed fit throughput. Observed elapsed time from sync to completion fell by about 28.71%. Each topology ran one complete epoch. These results describe this inventory and workload. They do not establish accuracy or general scaling.

A was an M3 Ultra with 32 CPU cores, 80 GPU cores, 512 GiB and macOS 27.3. W1 was an M2 Ultra with 24 CPU cores, 76 GPU cores, 192 GiB and macOS 27.2.1. Both used fresh arm64 Python 3.11.9 environments, the same wheel and dependency lock, PyTorch 2.7.1 and torchvision 0.22.1. Native MPS canaries returned 4.0 with CPU fallback disabled. The operator supplied trusted SSH routes, existing data, a dependency mirror and a reviewed observer entry. The installed CLI generated the jobs and handled placement, training and recovery. Neither training run required a source checkout, helper launcher, scheduling service or language model.

Both runs used iNaturalist 2021 train_mini, FP32 ResNet-50 with 10,000 classes, SGD, seed 197 and effective batch 1,280. Each passed 391 updates, 390 × 1,280 + 800 images, ordered rank ranges, per-update loss denominators, physical calls and final checkpoint verification. Training continued past update 50. Each ledger had 26 checkpoint records, including consecutive saves at steps 274 and 275 for crossing 350,000 samples and reaching a periodic checkpoint. Last-update losses were 8.986337 and 8.990596.

| Build 3 wall time in seconds | Sync | Environment | Successful probe | Fit command |
|---|---:|---:|---:|---:|
| A alone | 46.31 | 0.20 | 183.53 | 2643.00 |
| A and W1 | 69.96 | 0.45 | 241.55 | 1737.19 |

Both profiles reused 500,000 trusted file fingerprints per existing replica. There were no failed attempts or planned manual waits during these full-epoch spans. The outer timestamps have one-second resolution. Installation, separate numerical tests and fault drills are outside the table.

## What the scheduler chose

Solo qualification selected 320 from three widths. All six pair layouts completed 48 probe updates in total. The pair selected 768 / 512 images and independent widths of 384 / 320. The resulting calls were 384+384 and 320+192. A trial following update 7 used 720 / 560 for five updates. After update 12 the scheduler restored the earlier split. All five trial updates remained committed. The last 800 images split 480 / 320.

Mean complete-gradient arrival spread was 0.463 s, mean coordinator wait 0.030 s and mean gradient merge 0.069 s. W1 accumulated 169.29 s waiting after delivery versus 11.64 s on A. A low coordinator wait can coexist with substantial idle time on a worker.

| Run and rank | Images | Calls | GPU mean | Process peak GiB | MPS tensor / driver peaks GiB | Min real free | Peak inactive GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo A | 500000 | 1563 | 84.67% | 34.41 | 26.22 / 32.01 | 80.99% | 46.89 |
| Pair A | 299760 | 782 | 80.61% | 76.90 | 31.63 / 66.67 | 71.12% | 54.88 |
| Pair W1 | 200240 | 781 | 65.93% | 68.70 | 26.40 / 62.67 | 42.92% | 46.70 |

Process, tensor and driver memory overlap. The solo fit had no dynamic balancing meter and lacked all 391 bandwidth intervals. In the pair A reported 40.59% high DRAM residency and W1 measured 273.46 GB/s. These units cannot be compared directly. No common bandwidth optimum was established.

The highest pair probe occupancy was 50.09%, below the 60% qualification limit. Real free stayed above 20% in all observations. Neither inactive nor speculative pages increased the budget. Pressure and thermal readings were normal and swap counters were stable. Default auto preflight found headroom. A solo CPU resample suppressed a duplicate cache request. No system purge occurred. W1 ran six job-scoped MPS cache cleanups near the target, totaling 2.24 s. The complete resource export held 528 solo snapshots and 691 pair snapshots. One paired node reading was pending at startup.

## Numerical evidence and limits

The original starter completed three paired updates. The audited prefix used 128 images and 16 updates. Same-layout pair repeats matched every audited update. The exact solo-versus-pair comparison returned 1. Ordered per-sample inputs and units agreed, while calls, grouped input hashes, loss, gradients, BatchNorm buffers, parameters and optimizer state differed from update 1.

All 12 [serial FP32 controls](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) passed. Each topology ran selected calls, matching 2+2+2+2 calls and a 2+2+2+1 tail under training BN and frozen statistics. The matched and tail serial reference hashes agreed on A. Every distributed update met both predefined norm bounds. Maximum absolute loss error was below 2.73 × 10⁻⁷.

Changing only the serial call boundaries from the common calls to each selected layout shifted training-BN loss by +0.0127120 and −0.0594310. With frozen statistics those shifts fell to +9.54 × 10⁻⁷ and zero. This isolates a first-update layout effect without any transport. It does not prove equal training trajectories, convergence or correctness for every Metal graph.

## Recovery and qualification failures

- A separate fixed pair drill interrupted only its dedicated training SSH child. One automatic link retry restored step 12 at cursor 96 after a recorded cursor of 104. All 16 committed updates matched the uninterrupted control exactly, including inputs, losses, gradients, BN, model and optimizer digests.
- Five adaptive pauses and the uninterrupted control each completed 80 updates and 960 visits. Pauses at steps 23, 25, 39 and 46 changed four to six physical batch decisions. Final model and optimizer differences were below 3.0 × 10⁻⁸ and 6.9 × 10⁻⁸. Pausing at 73 retained the physical trace. All step losses and the final tensors matched exactly. A separate offline check compared the saved tensors. The fixture has no BN.
- A manual 31-second prefix budget stopped after three layouts and 24 updates. Preparation, strict inspection and attempted fit each returned 1. A one-second budget produced no plan. Both diagnostic runs preserved JSON and HTML. Neither contributed to timing results.

The source regression suite passed 328 tests. The [independent Build 3 study](rc2-build3-three-macs.md) adds the three-rank controls, complete epochs, elastic trial reversal and fixed recovery. It leaves actual admission, removal, readmission, candidate loss and genuine pressure recovery open.
