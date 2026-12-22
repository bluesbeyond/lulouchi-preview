# RC2 acceptance appendix

**Build 2 historical results.** See the independent [Build 3 three-Mac](rc2-build3-three-macs.md) and [Build 3 paired](rc2-build3.md) runs. The [local candidate](rc2-build4.md) has separate tests.

## Scope and provenance

This historical record covers **0.8.1rc2 Build 2**. For the next experiment, see the [independent Build 3 report](rc2-build3-three-macs.md). The [current procedure](../three-mac-acceptance/README.md) uses the Public Preview.

A and W1 each used an M2 Ultra with 24 CPU cores, 60 GPU cores, 192 GiB and macOS 27.3. W2 used an M2 Max with 12 CPU cores, 38 GPU cores, 96 GiB and macOS 27.4. A coordinated both workers. All three used arm64 Python 3.11.9, torch 2.7.1, torchvision 0.22.1, cloudpickle 3.1.2, NumPy 2.2.6 and Pillow 11.3.0. Native MPS canaries returned 4.0. CPU fallback was disabled. The operator supplied SSH trust, the image tree and a local dependency mirror. The installed wheel provided job generation, placement, training and receipts.

## Whole-epoch comparison

The workload was iNaturalist 2021 train_mini, 500,000 images, FP32 ResNet-50 with a 10,000-class head, seed 197, SGD and effective batch 1,280. Each independent probe preceded one uninterrupted fit. All three ledgers have 390 updates of 1,280 plus 800 at positions [499200, 500000). Every denominator, committed position and final checkpoint was verified. At step 50 training continued in the same process. Rates here use the full epoch only.

| Macs | Training s | Images/s | Managed fit s | Fit images/s | Last loss |
|---|---:|---:|---:|---:|---:|
| A | 3023.59 | 165.37 | 3037.02 | 164.64 | 8.988480 |
| A + W1 | 2108.95 | 237.08 | 2123.71 | 235.44 | 9.020784 |
| A + W1 + W2 | 1885.85 | 265.13 | 1901.23 | 262.99 | 8.910124 |

The three-Mac training rate improved by 60.33% over one and 11.83% over two. The third Mac saved about 222 seconds of managed fit time. The pair finished first when counting the entire observed session. These single runs establish neither general scaling nor equal final accuracy.

| Macs | Sync s | Environment s | Successful probe s | Fit command s | Successful commands s | First sync to finish |
|---|---:|---:|---:|---:|---:|---:|
| One | 561.32 | 0.21 | 200.30 | 3037.71 | 3799.54 | 64m24s |
| Two | 531.82 | 0.48 | 282.32 | 2124.61 | 2939.23 | 50m16s |
| Three | 564.83 | 0.76 | 262.10 | 1902.09 | 2729.78 | 68m03s |

Elapsed spans include operator decisions and idle time. The third run included a failed 49.25 s probe and 86.91 + 0.77 s of alternate setup. About 897 s elapsed between failure and retry, including that setup. New replicas hashed 500,000 files. Existing trusted replicas reused 500,000 fingerprints and hashed zero. This was incremental preparation. Use `lulouchi prepare sync job-epoch-three.json --verify-content` when trust changes or a full content audit is required.

## Probe and dynamic placement

The first three-Mac epoch probe rejected all six layouts on W2 before a complete update. Minimum real free was 40.86%. On a 96 GiB Mac this left about 0.83 GiB above the 40% reserve at the minimum. The **last** reading left about 0.94 GiB. Its 36.07 GiB inactive and 1.50 GiB speculative pages provided no additional budget. Auto reported headroom. A manually reduced profile was synchronized and prepared only. At 64.95% minimum free the unmodified job qualified again. No system cache request occurred. The evidence cannot attribute recovery to cleanup.

| Trial | Shares A / W1 / W2 | Microbatches | Probe images/s | Coordinator wait s | Arrival spread s | W2 peak |
|---|---|---|---:|---:|---:|---:|
| 1 | 560 / 480 / 240 | 280 / 240 / 120 | 257.88 | 1.051 | 1.051 | 51.77% |
| 2 | 560 / 464 / 256 | 280 / 232 / 128 | 261.56 | 1.080 | 1.074 | 53.79% |
| 3 selected | 576 / 448 / 256 | 288 / 224 / 128 | 265.77 | 0.919 | 0.919 | 52.89% |
| 4 | 528 / 480 / 272 | 264 / 240 / 136 | 255.79 | 1.365 | 1.365 | 55.32% |
| 5 | 512 / 448 / 320 | 256 / 224 / 160 | 259.31 | 1.368 | 1.368 | 59.08% |
| 6 | 512 / 432 / 336 | 256 / 216 / 168 | 255.26 | 1.436 | 1.436 | 58.51% |

These rates describe selection only. The pair tried 800 / 480 after step 5 and reverted to 768 / 512 at 10. Three Macs tried 604 / 420 / 256 after step 5 and accepted at 10. Later trials at 15 and 66 reverted at 20 and 71. Stable physical calls were 288+288+28, 224+196 and 128+128. Rollback affected future placement. Committed updates remained in the ledger. No profile should hard-code this winner.

| Fit and rank | Images | Calls | GPU mean | DRAM GB/s | Process peak GiB | MPS tensor / driver peak GiB | Min real free |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo A | 500000 | 1563 | 91.53% | unavailable | 34.08 | 25.91 / 32.18 | 54.64% |
| Pair A | 300160 | 1177 | 85.35% | 236.63 | 32.28 | 21.11 / 26.51 | 56.76% |
| Pair W1 | 199840 | 2339 | 64.88% | 171.40 | 18.76 | 8.50 / 14.72 | 54.29% |
| Three A | 236007 | 1167 | 75.11% | 239.10 | 40.90 | 23.68 / 33.10 | 56.68% |
| Three W1 | 164073 | 782 | 48.61% | 237.49 | 56.00 | 18.27 / 48.00 | 45.34% |
| Three W2 | 99920 | 782 | 47.06% | 143.08 | 20.77 | 10.72 / 18.70 | 40.13% |

Whole-machine, process and MPS counters overlap on unified memory. Never add them. Per-update complete gradient spread rose from 0.478 to 0.605 s between pair and three. Coordinator wait rose from 0.478 s (8.86%) to 0.600 s (12.44%). Gradient merge rose from 0.068 to 0.134 s. Extra compute repaid the synchronization cost here. Check full receipt, memory and throughput together. GPU load alone would have favored the slowest topology.

## Issue ledger and retest criteria

The first column follows the independent Build 2 checklist. Each row distinguishes the historical observation from the Build 3 change and its acceptance requirement. Regression tests use synthetic cases. Reproduce the hardware paths with the [walkthrough](../three-mac-acceptance/README.md) and [Chapter 7](07-three-macs.md).

| ID and section | Observation and judgment | Action and evidence to retain |
|---|---|---|
| 01 §1 | SSH could not find python3.11. Login defaults differed. Environment. | Pin absolute paths, architecture and patch release. Check both non-interactive interpreters and managed environments. |
| 02 §1 | Reverse host trust failed, then authorization failed. Route succeeded. | Validate fingerprints separately from login. Fixed A needs outbound access. Reverse role remains unverified until authenticated. |
| 03 §2 | Missing handoff and unresolvable name. Distribution prerequisite. | Retrieve the exact three files through an authorized path. Verify two OK lines and installed build before starting. |
| 04 §4 | 120 s stopped at 44 of 48 steps, five completed layouts. Budget issue. | Generated three-Mac prefix defaults to 240 s. Confirm windows, last progress and a complete report. |
| 05 §4 | Earlier prepare all returned success despite timeout. Strict inspection caught it. | Incomplete qualification exits nonzero and cannot replace a usable plan. The historical operator retry used 180 s and completed 48 steps. Preserve both receipts. |
| 06 §§4,6 | Final losses differed across 16-step runs. Unresolved by repeatability alone. | Preserve the original loss and exact audits. Compare serial and distributed FP32 updates with selected, equal and tail calls. |
| 07 §5 | A mistyped wheel reached environment setup after sync. Operator error. | Check path, name and distribution metadata before sync. Recheck checksum in a new terminal. |
| 08 §5 | W2 entered trial at 22 and reverted at 28. Gain −5.02%, noise 3.09%. Valid performance rejection. | Keep thresholds fixed. 96 updates and 768 visits verified. Inspect membership flags. Admission, removal and re-entry need actual events. |
| 09 §7 | Control-C printed a traceback in live and replay views. CLI defect. | Stop the foreground viewer. Check concise exit and readable history without stopping training. |
| 10 §6 | Repeat was uninterrupted. Adaptive pause at 30 / 360 resumed through 80 / 960. Coverage limit. | Inspect durable retry events and compare each update to control. A real lost training link, crash and post-admission failures each need separate evidence. |
| 11 Ch 7 | Pair trial 3, 768 / 512 with 432 / 352 micros, rejected on A after 19 probe steps. Five other trials completed. | Read rejection_details for rank, phase, time, observed and limiting bytes where sampled. Keep eligible trials. |
| 12 Ch 7 | W2 preflight passed with little space. All six candidates failed. Correct guard, inadequate explanation. | Inspect minimum and startup margins separately, model plus gradient estimate and observed growth. Never infer reclaimability. |
| 13 Ch 7 | No selection left an empty redirected file. Reader defect. | Verify nonzero exit with parseable no_plan JSON, HTML, failure kind and retry instructions. |
| 14 Ch 7 | Original profile passed after natural recovery. Operator fallback was never trained. | Retry unchanged before attributing a gain. System reclaim and pressure-driven recovery need separate measurements. |
| 15 §§4,6 | Exact comparison diverged at update 1 in calls, loss, gradients, BN, model and optimizer. Same layout repeated exactly. | Keep mismatches visible. Check augmented inputs, global denominator and step count exactly. Use matched calls and frozen statistics to isolate causes. |
| 16 Ch 7 | Checkpoints at 0 and 50k crossings in addition to periodic and final saves. Documentation gap. | Inspect checkpoint_triggers. Steps 274 and 275 are independent triggers. The ledger still has 391 updates. |
| 17 §7 | Last 12 readings missed earlier activity. Solo DRAM absent. | Export all or a bounded time range. Preserve missing intervals, counter type and nulls. Historical missing counts cannot be reconstructed. |
| 18 §§6,7 | Four startup snapshots lacked complete coverage. All nodes reported within about a second. | Distinguish pending, first sampling error and offline after a reading. Check training receipts independently. |

### Limits of the evidence

The original audit showed no reported difference in per-row inputs or loss units. BN training statistics depend on physical groups and later updates can amplify small differences. A clean repeat on one layout cannot establish cross-layout correctness. A one-update reference test cannot prove long-run convergence. Stop on an unexplained mismatch under controlled conditions. Sampling cannot guarantee a physical floor between observations. Never use system purge, induced OOM or forced admission as a shortcut.
