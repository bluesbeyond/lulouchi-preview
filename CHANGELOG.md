# Changelog

## Unreleased

- Maintain the optional [Codex Skill](skills/lulouchi/SKILL.md) with the framework. Its version, build, command examples and handbook links are checked before packaging.
- Add a [joint release procedure](docs/releasing.md) for the wheel, named source archive, optional skill ZIP and shared checksum file. Training still works without Codex. The original 0.8.1 release files are unchanged.

## 0.8.1 Public Preview · Build 2

[GitHub release](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1) · [Install](docs/manual/01-commands.md#download-and-verify-the-release) · [Evidence and limitations](docs/manual/preview-081.md)

- Publish one self-contained snapshot with a public wheel, verified source archive, English handbook, [0.7 migration guide](docs/manual/upgrade-from-07.md) and [test feedback](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose). The training code is unchanged from the first 0.8.1 package.
- Carry forward the RC2 Build 4 trainer with the same memory and qualification limits. Explain process conflicts independently of memory shortfalls.
- Display independent call sizes, full-gradient timing, rollback causes and verified resume cursors. Suppress incomplete probe recommendations on both dashboards.
- Package the 0.8.1 version checks, compatible diagnostic reader and matching English handbook. Prior full epochs remain attributed to their original builds.

## 0.8.1rc2 Build 4 candidate · local verification only

- Recheck a probe reserve deficit once across all nodes with the second system request disabled. Preserve the signed gap, both cache decisions, failure stage and time budget.
- Show work estimates, withhold timed-out recommendations on both dashboards, and report verified interrupt cursors. Preserve existing qualification gates and per-rank physical widths.
- Export before and after allocator observations and timing, explain wait rollbacks and optionally measure first sync through fit. Separate missing counters and unattributed time.
- [New evidence for Build 3](docs/manual/rc2-build3-three-macs.md) covers the all-M2 pool, with 11.19% higher three-Mac throughput than the pair and a 956 s longer first run. See [candidate checks](docs/manual/rc2-build4.md) for the independent retest.

## 0.8.1rc2 Build 3

[Build 3 measurements](docs/manual/rc2-build3-three-macs.md) · [English manual](docs/manual/README.md) · [Three-Mac procedure](docs/three-mac-acceptance/README.md)

- Add native FP32 single-update controls for the audited prefix and preserve exact per-step comparisons.
- Raise generated three-Mac short budgets to 240 seconds. Stop on partial or missing plans, report portable evidence and validate the supplied wheel before sync.
- Report observed capacity, trial rollback, recovery events, checkpoint triggers, missing bandwidth and resource windows. Stop foreground monitors cleanly.
- [Build 3 full epochs](docs/manual/rc2-build3.md) measured 190.13 and 290.34 images/s on one and two Macs. Twelve controlled updates passed. Same-layout recovery matched exactly. Cross-layout numerical differences remain visible.
- The [Build 2 study](docs/manual/rc2-acceptance.md) and the later [Build 3 three-Mac run](docs/manual/rc2-build3-three-macs.md) have separate ledgers.

## 0.8.1rc2 Build 2

- Ship the [three-Mac procedure](docs/three-mac-acceptance/README.md) in the wheel. Reuse a standard pool with `prepare init`, generate full epoch, elastic and recovery jobs, then use the existing training commands.
- Check MPS CPU fallback on every generated prepared replica. Keep default auto cache decisions visible per node. Use pressure cleanup for these example profiles.
- Add `inspect` commands for preflight, probe and fit comparisons, recovery, checkpoints, numerical audits, resources and full epoch JSON/CSV. Move trusted local numerical block checks under `train audit-block`.
- Keep the 0.7-style Python loop and existing job files. The [Build 1 evidence](docs/manual/release-081rc2.md#rc2-package-verification) remains separate.

## 0.8.1rc2 Build 1

- Package the post-RC1 revisions in one matching wheel and source tree. Preserve the original loop, native MPS controls and independent measured layouts.
- Keep long transfers visible, distinguish resource exclusion from link failure, and check elapsed probe time even when an alarm is delayed.
- Compare full merged gradients and post-step state in optional audits. Verify exact physical calls, ordered ranges and the final checkpoint with the source tools.
- [RC2 scope](docs/manual/release-081rc2.md) · [Historical RC1 measurements](docs/manual/release-081.md)

## 0.8.1rc1

### Pair acceptance revisions after Build 1

- Check elapsed probe time with a monotonic deadline even if a native operation delays the alarm. Keep incomplete windows out of qualification and separate budget expiry from transport failures.
- Distinguish processed and durable counts in the fit terminal. Keep brief CPU spikes silent and report sustained load separately.
- Extend optional numerical auditing to whole gradients, per-example inputs and post-update states. Add a comparison command and a local physical-call control.
- Generate the adaptive recovery fixture from a prepared pair. Verify the exact image ledger, denominator, physical calls, tail and last generation in the four-run comparator.
- Report elapsed copy and environment waits on stderr. Export a verified per-step CSV and per-rank JSON for each uninterrupted epoch. [Four RC1 Build 1 epochs](docs/manual/release-081.md#independent-full-epochs-on-build-1) separate training rate from elapsed time and setup cost.
- [Read the evidence and limitations](docs/manual/release-081.md).

### Build 1

- Restore bounded trials of explicitly paired shard and microbatch layouts. Keep independent per-rank calibration, mandatory split qualification, complete-gradient timing, runtime balance and checkpoint recovery.
- Stream probe progress to stderr and the resource monitor. Record the last stage on timeout and distinguish a wall-time budget from a transport error.
- Reuse locally verified dataset digests across projects on the same workspace. Recheck code, changed files and new replicas. Use `prepare sync --verify-content` for a full read.
- Launch prepared elastic sessions with the prepared Python and code directory. Repeat all preflight checks once after an isolated bare interpreter sample. Record both windows.
- Add optional input digests, merged gradient norms and BN buffer digests for numerical comparisons. See the [issue register and compatibility checks](docs/manual/release-081.md).

- Distinguish active pages, disk cache, real free memory and MPS allocation. Add an automatic guarded preflight disk cache request with `--purge off`, an advisory CPU retry above 60% and a process summary for sustained load.

## 0.8.0rc1

### Build 5

Use the [rc1 wheel and matching examples](docs/manual/01-commands.md). Verify the new checksums in a fresh environment on each Mac. The refreshed tag replaces earlier rc1 snapshots.

- Account for MPS driver growth that precedes the free-page counter. A [per-Mac reserve](lulouchi/misc/runtime.md#when-driver-allocation-leads-free-page-counters) protects the allocator and the recovery decision.
- Keep the three-argument FashionMNIST and COCO verifier. Include [manual row placement](lulouchi/misc/sharding.md) in the same wheel. Existing training loops continue to use automatic placement.

- Include asynchronous readings through gradient merge and optimizer publication in the current prepared update. Keep per-rank stale guards and check the complete set of pressure readings. [Upgrade checks](docs/manual/rc1-acceptance.md).

- Report changed DETR assignments as a failed qualification. Add an explicit per-image matching option and document the pinned upstream packaging dependency.

### Build 4

Introduced [gradient replay and BN checks](docs/manual/10-pair-check.md#check-gradient-replay) and the [native MPS checklist](lulouchi/misc/mps-native.md).

- Add opt-in first-order gradient replay to the existing native pool. Recompute deterministic local blocks with their original ownership and route gradients through the existing autograd bridge. Keep the global objective in the user's loop.
- Reject training BN and other known stateful operations before replay. Compose prepared running statistics using verified counter deltas per layer. Preserve the full-batch BN option through selected-layer placement.
- Report every wave and per-rank block for selected layers. Count recomputations separately in the offline report. Add a [short MPS correctness check](docs/manual/10-pair-check.md#check-gradient-replay) for retained graphs, replay and BN placement.
- Include the [native MPS checklist](lulouchi/misc/mps-native.md) and device-local checks. Provide optional helpers for scoped Smooth L1 operands, CPU float64 conversion, FP32 volume resizing and explicit dense attention limits.

### Build 3

- Separate rank ownership from MPS forward sizes. A worker can forward 2 + 1 inside a three-row shard and send one response. The [native pool](docs/manual/09-global-batches.md) records the calls and reassembles the global batch. Existing wave limits retain their meaning.
- Optionally bind the physical memory guard to a PyTorch optimizer. Reduce the affected rank's future widths. Require measured item costs, current telemetry and healthy windows for restoration. Keep prepared targets separate from hard allocator limits. Re-run prepared probes after upgrading.
- Verify local forwards in [the two-Mac check](docs/manual/10-pair-check.md) and inspect measured MPS times and memory costs in the included arrival report. Record both per-rank calls and complete replies.
- Add [single-device layout checks](lulouchi/misc/runtime.md#single-mac-mps-checks) for frozen BatchNorm and post-gather loss operands. Keep kernel workarounds local to the affected model or loss.
- The package version stays 0.8.0rc1. This build introduced the numbered Build 3 downloads.

### Build 2

- Restore the 0.7 planner's use of complete gradient deliveries. Diagnose the earlier ready signal separately. Match both early and late arrivals within the throughput guard.
- Attribute probe limits to their ranks, preserve unaffected choices and recheck the combination. Bound independent microbatch trials by measured sizes, current headroom and the configured per-rank limits.
- Sample live tensors, driver peaks and supported DRAM counters around computation. Keep bytes and high-band residency separate. Previous qualification records require a fresh probe.
- Supply an [offline participation report and optional data selection](lulouchi/misc/selection.md) and a [short comparison workload](lulouchi/misc/arrival-check.md). [Migration from 0.7](docs/manual/11-version-history.md)
- The wheel build number for this earlier release is 2.

### Original build

- Keep a user-owned training loop and global loss with ordered autograd across multiple physical calls. Set `cluster.microbatch_limits` for per-rank sizes and optionally `cluster.plan_columns` for integer plans with local readers.
- Isolate remote shards from oversized backing storage. Optional `training.profile_steps` and `training.profile_layouts` report calls, waits, bytes and layout metadata. Both default to off.
- Track physical free, inactive, speculative and compressed pages per Mac. Keep process, live tensor and MPS driver readings separate. The native monitor uses a 20% free floor by default, rejects stale rounds and requires fresh evidence after a change. Legacy allocator targets also use real free pages. Explicit idle cache release can collect Python cycles within the job.
- Calibrate per-rank microbatches in bounded increments, reject unsafe tiers, then compare measured synchronous splits. Prepared balancing can retry a reduced size one item at a time and roll back on warnings or insufficient speedup. A restarted adaptive process discards pending promotions. Prepared fingerprints include the boot session and swap counters.
- Ship [pair setup and verification](docs/manual/10-pair-check.md) and [numerical and runtime troubleshooting](lulouchi/misc/README.md). Support Python 3.10 when hashing the three-Mac inspection records. Retain optional BF16 with FP32 as the default.

Install matching wheels on every rank. Requalify prepared jobs after changing the release, boot session, workload, hardware or precision. The [integration guide](docs/manual/09-global-batches.md) covers crossed groups, tail batches and retained graph memory. The archived benchmarks predate Build 4. Frozen BatchNorm backward and post-gather loss strides still require device-specific acceptance. No new matched full-epoch comparison accompanies this release.

## 0.7.0rc6 (2026-12-11)

- Add optional MPS BF16 autocast for script pools, selected-layer placement, prepared and adaptive training, and the bundled COCO examples. FP32 remains the default.
- Check BF16 capability on each participating Mac. Record the selected precision and qualify prepared batch plans separately for FP32 and BF16.

## 0.7.0rc5

- Require a matching measured shard probe before a prepared multi-Mac run. Surface candidate layouts and the selection in the resource and training views.
- Record transient memory warnings and trial small, reversible changes to shards or microbatches at update boundaries. Keep hard memory and thermal guards immediate.
- Preserve verified checkpoint generations, identify worker failures, and resume prepared runs with an auditable sample cursor.
- Show resource connectivity, the prepared Python environment, and the MPS test separately. Document two coordinator directions and matched full-epoch speed comparisons.
- Export qualified probe selections from the RC5 ledger with per-rank physical memory peaks and gradient arrival spread.
- Document separate Git and checksum-verified source archive installation routes and the measured iNaturalist profiles for both coordinators and the fixed three-Mac pool.

## 0.7.0rc4 — 2026-12-06

- Pin the installation and independent acceptance instructions to a GitHub release tag.
- Organize the documented hardware as Group A (two-Mac benchmarks) and Group B (three-Mac elasticity).
- Include BSD-3-Clause license metadata, retained third-party notices, source and data terms, and an attribution correction process.
- Carry forward the MPS training and recovery behavior and measured evidence from the prior acceptance candidate. The historical three-Mac traces and the new release's independent hardware acceptance have separate status.
