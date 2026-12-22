# Lulouchi 0.8.1rc2

This chapter records historical candidates. Use the [0.8.1 Public Preview](preview-081.md) for new runs.

## Build 4 candidate

[Build 4](rc2-build4.md) was tested separately. Its training revisions are included in 0.8.1.

- A probe rechecks a physical reserve shortfall once before launching work. The second window skips the system request. A persistent deficit stops at zero updates with the missing GiB per node. Health, reserve and measured plan status are separate.
- The resource and training panels withdraw incomplete recommendations. Progress distinguishes estimated queued work from the remaining time limit. The fit panel shows calls, wait, complete gradient spread and reasons for a change.
- The [epoch report](07-three-macs.md#run-a-fixed-three-mac-full-epoch) exposes signed allocator changes and incomplete samples. An optional first-sync clock includes retries and unexplained gaps. Interrupted fits report the verified cursor and resume command.
- [Build 4 verification](rc2-build4.md) is independent of the [Build 3 evidence](rc2-build3-three-macs.md). Review all [eleven findings](rc2-build3-issues.md) and the [native MPS exceptions](../../lulouchi/misc/mps-native.md) before using another workload.

## Earlier Build 3 measurements

These measurements used the RC2 Build 3 wheel in fresh environments. Use the [current install instructions](01-commands.md#download-and-verify-the-release) for the Public Preview. Qualify the current workload again before training.

## Build 3 verification and qualification

The two Build 3 studies used different coordinators and hardware. Neither is a Build 4 performance measurement.

| Full epoch | One Mac | Two Macs | Three Macs | Interpretation |
|---|---:|---:|---:|---|
| [Build 3 M2 pool](rc2-build3-three-macs.md) | 167.47 | 235.95 | 262.36 | Three Macs gained 11.19% over two in training. First sync to finish took 64m56s versus 49m00s for two. |
| [Build 3 M3-led pair](rc2-build3.md) | 190.13 | 290.34 | Outside this pool | The pair gained 52.71% on the M3 Ultra and M2 Ultra pool. |
| [Build 2](rc2-acceptance.md) | 165.37 | 237.08 | 265.13 | Three Macs gained 11.83% over the pair on the earlier all-M2 pool. |

Rates are training images per second over 500,000 images. Compare only within a row. The M3-led study completed both 391-update ledgers, all 12 controlled updates and one verified training-link recovery. Exact cross-layout digests still diverged at update 1. The [numerical evidence](rc2-build3.md#numerical-evidence-and-limits) describes the role of physical calls and local BatchNorm.

Repeat qualification from an empty lab and retain separate receipts for every topology. Require the exact paired or three-Mac repeat and the [controlled layout audit](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) before interpreting cross-topology differences.

- A generated three-Mac short job now has 240 seconds. Incomplete preparation returns nonzero even if a candidate was measured. Inspect the JSON before retrying.
- The reporter distinguishes cache decisions from capacity. It exposes rank margins, observed limits, rejections and missing measurements. Real free must exceed 20%. The 60% occupied ceiling applies during qualification.
- Resource exports support time ranges and full history. Viewer startup distinguishes a pending reading from a lost stream. Membership and checkpoint reports separate trial reversal, actual retries and durable updates.
- The exact audit still records unequal states. The optional FP32 controls compare individual distributed updates against serial PyTorch, including the last seven images and both local and frozen BN statistics. This adds no dependency to the ordinary training loop.

## Three Macs from an installed wheel

The [complete procedure](../three-mac-acceptance/README.md) starts in an empty lab. Reuse `pool write` and the training runtime. `prepare init` creates the prefix jobs from that inventory. `prepare epoch` creates the full profile, `prepare elastic` checks the current plans, and `prepare recovery` provisions the pause exercise. `inspect` reads durable evidence locally. `train audit-block` executes a trusted MPS calculation on one Mac. These commands replace source-tree helpers in the training instructions.

The generated image jobs require native MPS on each replica, select pressure cleanup and keep auto preflight. Read actual cache decisions with `inspect preflight`. A headroom skip leaves system-wide purge effectiveness untested. An eligible request can affect other applications. No manual purge or privilege escalation is part of acceptance.

## What changes for a PyTorch user

- Continue using the original [training loop](01-commands.md#run-on-one-mac). The supplied pool and microbatch settings determine independent calls. Use a global objective on ordered outputs for cross-sample dependencies. Training BN still uses the local physical batches.
- Long transfers and environment setup report elapsed waits. Prepared fits report processed counts and checkpoints. A missed probe deadline is distinct from a broken training link. Memory-based exclusion has its own resource classification.
- A brief CPU spike can trigger resampling. A sustained value above 60% over both windows produces an advisory. Unknown processes, unsafe physical free memory, invalid telemetry, thermal stress or swap activity still require review. Use the default auto for the [two-Mac procedure](two-mac-081.md).
- With `training.audit_numerics=true`, compare inputs, merged gradients, BN, model and optimizer digests at each committed update. Compare an interrupted job with the same topology and call boundaries. Disable this audit for timing.
- The paired recovery example works without a third device. The [offline reader](two-mac-081.md#export-a-completed-epoch) checks the full ledger and final checkpoint. Keep private raw logs with the operator.

## Installed Build 2 checks on one and two Macs

The checked wheel has SHA-256 `4b53fdaf1b38ec3a2938865b5170481d29b62e913e9fd346fa767d42724e5c84`. Two Apple silicon Macs used separate Python 3.11.9 environments with PyTorch 2.7.1 and torchvision 0.22.1. Both reported native MPS. The operator supplied the trusted routes, the existing local images, an offline dependency mirror and an exact reviewed observer entry. Lulouchi generated the jobs and chose the layouts. The unmodified native starter completed three paired updates.

These **audited setup runs** used the same 128 iNaturalist images and 16 updates of eight. They include frequent checkpoints and numerical digest overhead.

| Layout | Physical calls on each rank | Committed images by rank | Training images/s | Training seconds | Fit process seconds |
| --- | --- | --- | ---: | ---: | ---: |
| One Mac | 4 + 4 | 128 | 12.96 | 9.88 | 21.58 |
| Two Macs | 3 + 2 and 2 + 1 | 80 and 48 | 6.24 | 20.53 | 33.32 |

The pair was slower. Its selected probe measured a mean complete gradient arrival gap of 0.516 s. Coordinator wait during the paired fit averaged 0.521 s per update. The two layout-matched paired fits agreed across all 16 committed input, loss, gradient, BN, model and optimizer audits. The solo and pair had identical per-example input digests but differed from the first update in physical calls, loss, gradients, BN buffers and model and optimizer state. Their last losses were 8.7781 and 1.7883. Local BN sees different physical groups. The comparison does not isolate a single cause.

Auto preflight reported `headroom` on both Macs. Neither made a system cache request. The deterministic paired recovery exercise paused at update 26, cursor 312, then resumed and verified 960 visits across 80 updates. It tried larger batches and reverted unqualified trials. Those decisions provide no evidence of a physical memory ceiling event. The uninterrupted and resumed checkpoints passed their own integrity checks. Their file digests differed. Tensor equality across those adaptive runs remains unverified.

The later [three-Mac record](rc2-acceptance.md) covers fixed training at scale and a rejected candidate trial. It did not exercise admission, removal, re-entry, system cache reclamation or sustained-pressure recovery.

## Evidence and limits

The [RC1 validation record](release-081.md) predates RC2. The [four complete epochs](release-081.md#independent-full-epochs-on-build-1) and the [extra reverse-role probe](release-081.md#separate-operator-experiment) used the original RC1 Build 1 wheel. See the separate Build 2 appendix for the later RC2 measurements.

Use the matching [diagnostics and scoped workarounds](../../lulouchi/misc/mps-native.md) for native MPS issues. Changing package versions does not correct Metal kernels. Cross-device loss drift, prolonged high-pressure operation, and three-node admission, removal and re-entry remain separate acceptance questions. A successful recovery establishes repeatability for its tested configuration.

## RC2 package verification

**Historical RC2 Build 1 only.** The results below predate the wheel-only procedure. Recheck each candidate independently.

The [verification record](pair-081rc2.json) and [per-update results](pair-081rc2-prefix.csv) refer to the wheel with SHA-256 `1342cdfd408f9924cb70ac16697bb23bc14cf9f38e3ca1a8f43b6c07e9ec4c76`. The source suite passed 310 tests. Both clean prepared environments used Python 3.11.9, torch 2.7.1 and torchvision 0.22.1. Installed package member hashes agreed. Both MPS doctor checks returned 4.0 with CPU fallback disabled.

All five fixed 128-image runs committed 16 updates and passed final checkpoint verification. The single-Mac control used two calls of four. A matched-boundary pair used one call of four on each Mac. The ordinary pair and its two recovery controls used 5 + 3 with local limits 3 + 2. For the interruptions the operator targeted only the job's training SSH or its coordinator at processed cursor 40 and durable cursor 32. The link retried automatically. The coordinator required the documented resume command. Both management checks succeeded. Only update five was recomputed. The committed per-example inputs, physical calls, losses, denominators, merged gradients, BN buffers, model and optimizer digests and final checkpoint tensors matched the uninterrupted pair.

The one-second diagnostic budget stopped qualification and the attempted fit was refused. In a separate diagnostic both layouts were rejected by rank 1 at a tighter 20% **occupied** limit. The run reported a resource error. Neither test issued a usable plan. Normal qualification retains a 60% ceiling and a separate hard floor above 20% real free memory.

The matched-boundary pair still differed in loss at the first update by about 4.77 × 10⁻⁷, despite equal per-example inputs. The native diagnostic exited 1 on each Mac with seven operator failures and a one-count mask discrepancy. Read the [scoped controls](../../lulouchi/misc/mps-native.md) before selecting a workaround. Neither a passing doctor check nor repeatable recovery establishes correctness for every MPS graph.
