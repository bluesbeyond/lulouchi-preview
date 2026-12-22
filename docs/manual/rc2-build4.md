# RC2 Build 4 candidate verification

**Historical candidate evidence.** The [0.8.1 release](preview-081.md) has a distinct wheel and no new full-epoch measurements. The [Build 3 three-Mac study](rc2-build3-three-macs.md) and the [eleven findings](rc2-build3-issues.md) provide context. No Build 4 full-epoch speedup has been measured.

## What was tested

Three local test packages were built in sequence before freezing this candidate. They share the same version and build number. **Identify each tested wheel by its digest.** Only the first row below is the delivery candidate. The other two are development measurements retained for traceability. They are not downloads.

| Scope | SHA-256 | Coverage |
|---|---|---|
| Candidate wheel | `216913c841a0f4393de6f2c9bc5307619ad7518770bf47455440ea6862e17ff4` | Fresh installation on both Macs, solo MPS fits, restart, controls, deadline tests, two-node preflight refusal |
| Earlier pair exercise | `1f45b96d7854b0eed3fa8c302ad32a83d7742e1009434819645057011f6d781f` | Solo and pair, exact repeat and restart, independent adaptive pause, timed-out pair |
| Later replay check | `7063f086b6c5f8a5387f9354dce611856e9239f7d100cd2b969c8c6e4df8212d` | Dual MPS replay, operator checks, cold start, two process-conflict receipts |
| Dependency lock without Lulouchi | `1c123efcca9aa3c36c616338a9ea7bc172fee264be2d9887568d076139b59cbb` | Common to the two candidate installations |

Comparing all wheel members against the delivery candidate, the pair exercise differed in `misc/replay_check.py`, `prepare/session.py`, `reports/inspect_run.py`, package metadata and RECORD. The later check differed in the latter two Python files and RECORD. The candidate reader verified the earlier pair fit, exact repeat and restart, layout comparisons and 80-update adaptive result. This tests reader compatibility only.

## How to repeat the checks

Follow [the current walkthrough](../three-mac-acceptance/README.md) in an empty directory. For one or two Macs use the corresponding job with the same input, wheel, interpreter, plan, seed and effective batch for the uninterrupted reference, repeat and manual restart. In [fixed recovery](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology) substitute `single` or `pair` for `three` and set the expected count accordingly. Adaptive recovery needs at least two nodes. Run [replay diagnostics](10-pair-check.md#check-gradient-replay) separately with an idle pair. Never train on a partial result.

The fixed coordinator A was an M3 Ultra with 512 GiB on macOS 27.3. W1 was an M2 Ultra with 192 GiB on macOS 27.2.1, reached over a verified bridge route. Each new arm64 venv used Python 3.11.9, torch 2.7.1, torchvision 0.22.1, NumPy 2.2.6, Pillow 11.3.0 and cloudpickle 3.1.2 from the same offline mirror. Cache mode stayed auto with MPS CPU fallback disabled. The operator supplied local paths and an existing, reviewed read-only viewer identity via the documented observer option. That viewer performed no training or scheduling. The installed CLI controlled training. All other work remained subject to the normal preflight checks.

## Delivery candidate

Both installations passed dependency, version, checksum and MPS canary checks. Both canaries returned 4.0. **Two-node admission was refused.** The final preflight and strict inspector returned 1. Minimum real free was 88.61% on A and 64.86% on W1. The preflight recorded `blocked_ranks=[1]` and `process_ranks=[1]` for concurrent work. Its cache status was busy. A standalone health check leaves workload capacity unknown. No worker training, process intervention or manual purge followed. A later, separate attempt to start the generated three-update example on A also stopped in preflight when another job arrived. The example remained unverified on this wheel.

### One Mac on MPS

The manifest verified 128 iNaturalist JPEGs across three classes. The job used unmodified ResNet-50 with a 10,000-class head, FP32, SGD, seed 197, logical batch 8 and per-update audit. The new probe ended with 100.3 s left. Its minimum measured real free was 89.40%, with a 252.91 GiB margin. No system request was needed.

| Role | Shard | Physical calls | Samples | Updates | Training s | Fit s | First sync to fit s | Final loss |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | 8 | 4+4 | 128 | 16 | 9.75 | 21.36 | 66.24 | 8.778059 |

The first-sync clock included the environment and probe. A clean repeat trained in 9.83 s. Both passed sample-position and checkpoint validation. The six one-update controls covered selected, common and uneven last calls with training and frozen BN. All passed with the existing absolute and relative tolerances of `1e-6` and `1e-5`. The selected-minus-common serial loss was +0.012712 with training BN and +0.000000954 with frozen statistics.

Control-C in a separate dedicated fit returned **130**, named the log and gave the checked step 12, cursor 96 and in-place command. The resumed job reached step 16, cursor 128. The clean repeat and restart both matched every audited update of the uninterrupted control, including inputs, calls, loss, gradients, BN buffers, parameters and optimizer state.

### Refusal and recovery guidance

- A new generated job with `--probe-seconds 1` exhausted its budget during setup, with zero completed layouts and `no_plan`.
- In a separate **operator diagnostic**, a 15 s single-Mac job used `probe.strategy=layouts` and additional microbatches 3, 2 and 1 for the same shard of 8, alongside the initial width of 4. Two layouts completed. The remaining queue triggered a budget warning. The result was `partial`. No fit followed.
- Both negative preparations and both strict inspections returned 1. Their JSON and HTML retained the failure and a zero remaining budget. Both dashboard data sources suppressed incomplete recommendations and retained the successful one. The dashboard scripts passed syntax checks. No visual browser test was performed.
- During development the original message suggested memory changes even for a busy machine. Candidate inspection of both original refused runs correctly localized process conflicts to rank 0 and rank 1 respectively, with no shortfall or advice to shrink the batch. The first temporary process exited without intervention. Its identity and purpose were not established. The successful retry used a fresh directory. That development run's first-sync clock included 13.58 s of failed probing and 70.18 s of unattributed gaps. A restart never proves what freed resources.

The single-threaded low-priority source suite passed **347 tests with zero skips**. This includes 19 targeted candidate tests and on-device MPS checks. Denied system requests, a second sampling window, swap changes, pressure-triggered decisions, corrupt checkpoints and incomplete cleanup measurements include synthetic cases. Real MPS updates with synthetic pressure input do not demonstrate genuine memory pressure. The new exporter also verified a retained Build 3 pair ledger of 391 updates and 500,000 samples. No new epoch was run.

## Development evidence only

### Earlier pair exercise

The same 128-image task ran from clean environments on both machines before unrelated work began. Each topology completed 16 audited updates with rank-position coverage and checked final checkpoints.

| Topology | Shards | Physical calls | Images by rank | Train s | Fit s | First sync to fit s | Final loss |
|---|---|---|---|---:|---:|---:|---:|
| A | 8 | 4+4 | 128 | 9.79 | 21.36 | 66.26 | 8.778059 |
| A + W1 | 6 / 2 | 3+3 / 2 | 96 / 32 | 18.46 | 31.24 | 112.24 | 5.024371 |

A spent 38.03% of the pair training window waiting for the last gradient. Mean full-gradient arrival spread was 0.439 s. This tiny audited exercise ran slower on two Macs. Use a complete epoch to evaluate speed.

All 12 same-call one-step controls passed. The largest gradient L2 error was 0.00045711 against a limit of 0.00283701. Exact cross-topology audit failed at update 1. Selected-minus-common serial loss with training BN changed by +0.012712 and −0.035941 respectively. With frozen statistics the absolute change was at most 9.54e-7. No long-run equivalence follows.

The fixed pair resumed from step 8, cursor 64 after Ctrl-C. It and a clean repeat matched all 16 updates of the uninterrupted pair. A separate adaptive job paused at step 72, cursor 864 with no active writer. It finished 960 visits in 80 updates with checkpoint slots 76 and 80. This exercise checked completion and cursor integrity only. A separate 31 s pair cutoff completed three layouts and failed strict qualification. This test exposed a partial recommendation on the resource panel, subsequently covered by both monitor checks.

### Replay and native MPS diagnostics

Both native MPS diagnostic invocations on the later replay package and the candidate's repeat on A returned exit 1. The three strided Smooth L1 variants, frozen channels-last BN, channels-last encoder, combined copy and cast, and trilinear resize failed. The mask reductions produced 16,909,312 for 16,909,311. See the [scoped workarounds](../../lulouchi/misc/mps-native.md). These platform findings remain open for the affected paths.

The CPU transport check covered eight rows, two Python audits and one SSH session. On two intermediate fresh installations the first replay diagnostic stopped with `awaiting_clean_updates` on the first forward. A new invocation passed on each. The recorded memory and thermal readings did not prove a capacity problem. The initial reports lacked the time between observations. A separate fresh-environment timing measured **2.65 s** for the first CPU AdamW construction. Slow initialization is a plausible contributor, with no definitive cause for those earlier gaps.

The revised checker accounts for CPU optimizer initialization before opening the measurement window. It performs no preconditioning update and leaves all safety thresholds intact. On the later replay installation this setup took **2.83 s** and the largest measured observation gap was **0.188 s**, below the unchanged 3 s limit. The first invocation verified retained and replayed 8-, 23- and 24-row cases, input and parameter gradients, buffers and AdamW state. Unsupported training BN replay was rejected and full-batch BN updated once. The diagnostic's audit showed no Python socket attempts or blocked calls. These results are specific to this small example.

## Remaining checks

The independent three-Mac run used Build 3. The following scenarios still need verification on the revised trainer.

Repeat [the complete procedure](../three-mac-acceptance/README.md) on three authorized Macs with this exact wheel. Keep the fresh full-epoch ledgers, all three clocks, layout controls and same-layout restart audits. Verify the second worker's resource receipts, independent allocations and any rollback. Repeat the separate elastic trial and authorized fixed link exercise. Report only observed membership changes. A refusal or no naturally occurring pressure event leaves the corresponding branch open. Do not force pressure, rotate unverified SSH roles or change safety and comparison gates.

The delivery candidate has no completed pair fit, new three-Mac measurements, role rotation, verified admission/removal/rejoin, candidate transport loss, genuine sustained pressure and restoration, real hard stop, successful system purge, or long-term validation accuracy study.
