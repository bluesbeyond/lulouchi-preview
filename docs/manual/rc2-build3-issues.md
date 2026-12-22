# Eleven findings from the Build 3 handoff

[Measured outcomes](rc2-build3-three-macs.md) · [Build 4 verification](rc2-build4.md) · [Run from a clean lab](../three-mac-acceptance/README.md)

Evidence keys below are relative to the retained Build 3 evidence root. They are references for an authorized reviewer. Where a terminal observation has no native file, the operator account is explicitly identified. Commands assume the matching version's instructions, the indicated prepared job on A and a new output directory. Never stage a deliberate memory shortage. The [candidate record](rc2-build4.md#what-was-tested) separates each wheel by digest. The final pair preflight refused concurrent work. Pair training and recovery measurements below refer to the development package. Build 4 tests live in `tests/test_build4.py` alongside the earlier guard, balance, layout and recovery tests.

## 01. Healthy node with insufficient reserve

- **Evidence and reproduction.** `epoch/epoch-three-probe-preflight.json`, `epoch/epoch-three-probe.json`, `epoch/epoch-three.html` and the corresponding `epoch-three-retry` files. Run `lulouchi prepare probe job-epoch-three.json --run-dir runs/epoch-three-probe`, then `lulouchi inspect preflight runs/epoch-three-probe --expect-nodes 3` and `lulouchi inspect probe --require-complete runs/epoch-three-probe --expect-nodes 3 --html receipts/epoch-three.html`.
- **Observed and expected.** Exit 1 / 0 / 1. W2 was 2.26 GiB short, system request denied. Six rejections preceded any update. A user needed the actual deficit even when health passed. The same profile later qualified four layouts. The cause of the free-memory increase is unknown.
- **Disposition.** High confidence in a product reporting gap and an environmental capacity limit. [Preflight and recovery](../three-mac-acceptance/README.md#4-measure-the-sample-distribution-and-choose-a-topology) now separate health, reserve and qualification. A shortfall rechecks all ranks once without repeating the system request. A persistent shortfall exits before starting a replica. The original guard on each physical call remains.
- **Retest.** Synthetic denied request, persistent shortage, recovery, swap change and historical six-rejection HTML passed. Clean solo headroom passed. The pair exercise passed during development. A separate candidate preflight found a process conflict on W1. The inspector distinguished both original process conflicts from shortfalls without disclosing commands. A naturally blocked three-Mac launch and successful system reclamation remain open.

## 02. Stale build assertion

- **Evidence and reproduction.** Chapter 10 command in the Build 3 operator report, `native/SHA256SUMS-build3` and `native/replay.jsonl` start events. The old `"$PY" -I -B -c 'import lulouchi as l; assert (l.__version__, l.__build__) == ("0.8.1rc2", 1)'` raised AssertionError on Build 3. An exact check must name the supplied build.
- **Disposition.** Confirmed handbook defect. The [pair check](10-pair-check.md#check-existing-environments), [release installation](01-commands.md#download-and-verify-the-release) and [MPS diagnostics](../../lulouchi/misc/mps-native.md) identify the current Public Preview. The candidate tested during the revision was RC2 Build 4.
- **Retest.** Checked the exact assertion against package metadata and the installed CLI in a fresh environment. The source test rejects future drift.

## 03. Exact topology comparison fails

- **Evidence and reproduction.** `short/numerics-topologies.json`, `short/layouts.json`, `short/three-control.json`. Run `lulouchi inspect compare-audits runs/single-fit runs/pair-fit runs/three-fit --expect-samples 128 --expect-updates 16`. Exit 1 from update 1. A fixed repeat matched. Eighteen same-call one-step controls passed.
- **Disposition.** High confidence that local BN and call boundaries affect this workload. The cause of every long trajectory difference is unresolved. A valid comparison requires the same rows, calls, denominator and reference state. The [numerical audit](rc2-build3-three-macs.md#numerical-scope) retains the failed exact comparison and the unchanged tolerances. No aggregation defect was isolated.
- **Retest.** The earlier pair exercise reproduced the distinction. The final candidate passed its six solo controls. No three-Mac or long-term convergence assertion follows.

## 04. Repeated allocator trims

- **Evidence and reproduction.** `epoch/epoch-three/{steps.csv,summary.json}` and `windows/epoch-three-fit.json`. Use `lulouchi inspect epoch runs/epoch-three-fit --probe runs/epoch-three-retry-probe --output receipts/epoch-three`. W2 recorded 388 requests over 14.83 s with 202 updates below 40% free. Net savings were unavailable.
- **Disposition.** Confirmed reporting gap. [Chapter 8](08-recovery.md#read-a-cleanup-receipt) documents paired snapshots, signed driver/free changes, elapsed time, missing pairs and the longest sequence without a driver drop. These observations cannot establish causal benefit. Backoff and guard thresholds remain unchanged.
- **Retest.** Synthetic positive, zero, adverse and incomplete changes passed. No sustained pressure or hard stop was induced.

## 05. Wait-driven rollback

- **Evidence and reproduction.** Use the epoch export above for both topologies and `lulouchi inspect fixed runs/epoch-three-fit --expect-nodes 3`. See `epoch/epoch-{pair,three}/{steps.csv,summary.json}`. Wait used 8.73% / 15.77%. Both runs tried a change after step 5 and rolled back after step 10. The old export identified the trigger only.
- **Disposition.** Confirmed reporting gap. [Window medians](rc2-build3-three-macs.md#what-the-scheduler-saw) show step-time regressions beyond the gate despite better median arrival spread. The panel, terminal and reports distinguish physical calls, full replies, coordinator wait, trial, reason and conditions for another review. No claim of global optimality.
- **Retest.** Synthetic timing and safety rollbacks, stale evidence, per-rank growth and earlier ledger reading passed. A new live three-Mac trial is open.

## 06. Probe budget nearly exhausted

- **Evidence and reproduction.** `short/pair-probe.json`, `short/pair.html` and the operator's final progress observation. Run `lulouchi prepare probe job-pair.json --run-dir runs/pair-probe`. The 120 s job finished with only 4.4 s reported near the end. That observation is not a timeout.
- **Disposition.** High confidence in a feedback gap. The [walkthrough](../three-mac-acceptance/README.md#4-measure-the-sample-distribution-and-choose-a-topology) distinguishes estimated work and the measured remaining budget. Future refinements are excluded. A new short-budget run exposed a resource panel that still recommended a partial selection. Both panels now withhold that recommendation.
- **Retest.** Checked setup exhaustion, partial qualification and healthy completion separately. The strict check must exit nonzero for both failed paths. The original budget maximum and gain thresholds stand.

## 07. Non-interactive Python and reverse login

- **Evidence and reproduction.** Operator route checks and `native/native-ready.json`. Use the strict SSH and absolute Python checks in [steps 1–3](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs). A bare `python3.11 --version` failed in two shells. W2's reverse login stopped at host-key verification.
- **Disposition.** High confidence in environment and trust configuration. The absolute, same-patch arm64 interpreter worked. A fixed coordinator needs both outbound logins and valid reply routes. Rotation needs each additional direction authorized independently.
- **Retest.** The local pair's bound route, remote interpreter, wheel digest and locked packages matched. Reverse login for the historical W2 and rotation remain untested. No trust setting was changed.

## 08. Elastic startup node count

- **Evidence and reproduction.** `short/elastic-preflight.json`, `short/elastic-source.json`, `short/elastic.json`. The extra command `lulouchi inspect preflight runs/elastic-join --expect-nodes 3` found two. Expect two for the starting pair. Check three in the separate source qualification.
- **Disposition.** High confidence in an operator expectation and documentation gap. [Step 5](../three-mac-acceptance/README.md#5-admit-the-macbook-and-exercise-trial-rollback) and count errors explain the two scopes. The candidate trial reversed at −2.71% gain.
- **Retest.** Checked CLI parsing, membership semantics and the original event sequence. Admission, subsequent removal, rejoin and candidate loss require real events.

## 09. Operator interrupt and resource status

- **Evidence and reproduction.** `short/three-manual.json`, `short/numerics-manual.json`, `windows/three-manual.json`, `short/recovery{,-paused}.json`. In a dedicated run interrupt only the fit terminal after a durable checkpoint, then follow [step 6](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology). Monitor Control-C ends the viewer.
- **Disposition.** Confirmed supervisor feedback gap. Retain exit 130, the private log, digest-checked cursor and command for in-place resume. A pending first sample or an offline sample during teardown alone cannot prove training disconnection.
- **Retest.** Corrupt newest slot and wrong identity tested. Independent pair control, interrupt and exact resumed audit are in the [candidate record](rc2-build4.md). The delivery candidate resumed a solo fit from cursor 96 and matched all 16 updates. The fixed three-Mac link retry belongs to Build 3.

## 10. Missing counters and setup costs

- **Evidence and reproduction.** `epoch/epoch-comparison.json`, `epoch/epoch-single/summary.json` and the operator wall-time CSV. Use `lulouchi inspect compare-fit runs/epoch-single-fit runs/epoch-pair-fit runs/epoch-three-fit --expect-samples 500000 --expect-updates 391`. All 391 solo bandwidth intervals were missing. Native fit excluded setup.
- **Disposition.** Confirmed counter gap, cause unknown. The older timing definition was intentional. [Chapter 7](07-three-macs.md#run-a-fixed-three-mac-full-epoch) adds an opt-in first-sync clock with unsuccessful probes and unexplained gaps. Missing values stay unknown.
- **Retest.** Test coverage includes a failed probe, repeated sync and an incomplete series. The final solo and the development pair each recorded three clocks. No DRAM rate was inferred from another machine.

## 11. Restricted terminal

- **Evidence and reproduction.** Operator environment notes for `/sbin/route -n get 192.0.2.2` with the actual worker address and `sysctl vm.swapusage`. A restricted shell denied those reads. An authorized read succeeded. The native report does not record the shell policy.
- **Disposition.** High confidence in an execution environment limitation. [Step 1](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs) calls for an authorized ordinary terminal, without changing training privileges.
- **Retest.** Read-only route and swap checks worked for the available pair. No attempt to reproduce restrictions by changing security policy.
