# 7. Train on three Macs

Use [the step-by-step three-Mac walkthrough](../three-mac-acceptance/README.md) for **0.8.1 Build 2**. The coordinator contributes a local MPS replica. One verified SSH route leads to each worker. The wheel creates the job files, deploys the same workload and locked environment, measures layouts and checks the receipts. You do not need to edit a split, install a helper or clone the repository.

The [independent Build 3 study](rc2-build3-three-macs.md) measured 167.47, 235.95 and 262.36 training images/s. The pair finished the first run sooner. A [different Build 3 pool](rc2-build3.md) measured 190.13 and 290.34. Choose using a fresh measurement of your own complete job. No full epoch was measured on the 0.8.1 release wheel.

## Step 1. Verify both worker routes and prepare all three nodes

Complete [steps 1 through 4](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs). Verify the fixed run and [compare its audited repeat](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology) before a long job. Starting in `$LAB/demo`, keep `WHEEL`, `LOCK` and `INAT_TRAIN` from that procedure. A two-worker inventory generates one local job, one pair with W1, and one full job with W1 and W2.

### Run a fixed three-Mac full epoch

Use an extracted, complete [train_mini directory](../inaturalist/README.md). Check space for staging a second copy, model checkpoints, receipts and the environment on every node. Use a local source tree outside the managed store. Avoid cloud placeholders. Keep local readers on every Mac. A 128-file prefix cannot qualify the epoch.

~~~sh
cd "$LAB/demo"
lulouchi prepare epoch --topology three --images "$INAT_TRAIN"
lulouchi prepare sync job-epoch-three.json --start-clock
lulouchi prepare env job-epoch-three.json --wheel "$WHEEL" --requirements "$LOCK"
~~~

In a second terminal with the same environment and directory, start `lulouchi monitor job-epoch-three.json --database receipts/epoch-resources.sqlite3`. Keep the original terminal for training. Add `--wheelhouse` to the environment command for a complete offline mirror. Review the [preflight policy](01-commands.md#macos-memory-and-cache-controls) on all three devices. Leave the default auto in effect.

~~~sh
lulouchi prepare probe job-epoch-three.json --run-dir runs/epoch-three-probe
lulouchi inspect preflight runs/epoch-three-probe --expect-nodes 3
lulouchi inspect probe --require-complete runs/epoch-three-probe --expect-nodes 3 --html receipts/epoch-three.html > receipts/epoch-three-probe.json
open receipts/epoch-three.html
~~~

Read `runs/epoch-three-probe/probe-result.json`. A capacity failure requires fresh measurements. Check `margins`, `rejection_details` and `inspect preflight`. Keep the same profile for a retry after natural recovery. Use `lulouchi prepare probe job-epoch-three.json --run-dir runs/epoch-three-retry-probe` and substitute that directory everywhere below, including the epoch export. A profile with a reduced worker microbatch is a separate manual experiment. Do not label a prepared but unused configuration as a successful run.

If the first probe fails, run the following **only after** [reviewing preflight and recovering capacity](../three-mac-acceptance/README.md#4-measure-the-sample-distribution-and-choose-a-topology) on each node. Keep the first clock running. Do not add `--start-clock` on a retry.

~~~sh
lulouchi prepare probe job-epoch-three.json --run-dir runs/epoch-three-retry-probe
lulouchi inspect preflight runs/epoch-three-retry-probe --expect-nodes 3
lulouchi inspect probe --require-complete runs/epoch-three-retry-probe --expect-nodes 3 --html receipts/epoch-three-retry.html > receipts/epoch-three-retry-probe.json
~~~

Require a complete probe. Six candidate layouts use independent per-rank widths, two disjoint windows and the same logical batch. These are starting candidates. The fastest safe layout and the balanced selection can differ. Inspect candidate rejections and full-gradient arrival spread. Keep a 60% physical occupancy ceiling at qualification, real free above 20% throughout, and native MPS on every rank. Inactive pages never increase available capacity. After a restart or resource change run a new probe in a new directory. If qualification fails, preserve the cause. Record any operator-edited job separately.

~~~sh
/usr/bin/time -p lulouchi train fit job-epoch-three.json --run-dir runs/epoch-three-fit
lulouchi inspect preflight runs/epoch-three-fit --expect-nodes 3
lulouchi inspect fixed runs/epoch-three-fit --expect-nodes 3 --expect-samples 500000 --expect-updates 391 > receipts/epoch-three-fixed.json
lulouchi inspect epoch runs/epoch-three-fit --probe runs/epoch-three-probe --output receipts/epoch-three --expect-samples 500000
cat receipts/epoch-three/summary.json
tail -n 1 receipts/epoch-three/steps.csv
~~~

Verify FP32 ResNet-50, seed 197 and SGD. Require 390 updates of 1,280 images plus a final update of 800, exactly 500,000 committed positions, the correct denominator at every update and a matching final checkpoint. The full profile drops short-run audit overhead, restores multi-node dynamic balancing and saves at step zero, every 25 updates, each crossing of a 50,000-image boundary and the end. Coincident triggers share one save. Check `checkpoint_triggers` alongside the 391 committed updates. The 350,000-image crossing at step 274 and periodic step 275 are both valid. Record per-rank sample totals, calls, peak physical occupancy, tensor and driver peaks, cleanup receipts, swap, thermal history, compute, bandwidth if measured, return spread and coordinator wait. A missing counter means unknown. Read the balance events even if the initial layout won. No observed fallback leaves that branch unverified.

For comparable baselines, run the same sequence separately for `single` and `pair`. Replace `three` in the topology argument, config, directory and output names throughout. Require 1 and 2 nodes respectively. Run a new qualification for each topology. For a different coordinator, start at step 1 with its actual routes and a fresh lab. Retain input identity and the wheel. A full comparison on the same coordinator uses the following command.

~~~sh
lulouchi inspect compare-fit runs/epoch-single-fit runs/epoch-pair-fit runs/epoch-three-fit --expect-samples 500000 --expect-updates 391 > receipts/epoch-comparison.json
~~~

Compare images per training second and total fit elapsed time. Measure setup, transfer, qualification and complete command wall time separately. The fit clock excludes setup. The epoch exporter requires uninterrupted runs. Label retries separately and verify them with `inspect fixed`. Compare with the fastest measured solo and report any slowdown. See the [directional pair comparison](two-mac-081.md#export-a-completed-epoch).

**Three clocks.** On A, use `--start-clock` once on the first `prepare sync` or `prepare all` for each configuration. Finish one sequence at a time. Keep the same job through retries. The next successful fixed fit saves `timeline.json`. In `inspect compare-fit`, read each fit's `train_seconds`, `fit_seconds` and `timeline.sync_to_fit_s`. The last measures from the first sync stage through the end of the fit stage, including any failed probes and gaps. `stages` records the command stages, `failed_probe_s` their failed probe subtotal and `unattributed_gap_s` the residual time between commands. This can include operator work, checks, unrelated delays and CLI startup. It cannot identify the cause. A missing or inconsistent clock remains unknown. Time the external command separately when comparing terminal wall time.

**Read the trial.** In `inspect fixed` and the epoch JSON, compare `balance[].before` and `after` for median step time, rate at that median, per-rank full arrival, spread and coordinator wait. Check `tested_shards`, `tested_microbatches`, `decision_reasons` and `reassess`. The per-step CSV is authoritative for actual calls and tails. A wait trial needs more than 5% less median arrival spread with at most 1% step-time regression. A rejected combination stays excluded for that controller until a different trial succeeds or qualification starts afresh. Pressure and restoration have separate tests. Each rank keeps its own ceiling. A rollback changes future assignments only. See the [observed medians](rc2-build3-three-macs.md#what-the-scheduler-saw).

### RC5 fixed three-Mac result

Studio2 coordinated both the recorded pair and the fixed three-Mac epoch. The three-Mac probe measured six layouts and selected shards 512+432+336 with physical microbatches 256+216+168. The average physical peaks were 61.9%, 59.4% and 56.9% on the three ranks. The selected short probe measured 257.48 images/s with 1.210 s of coordinator wait.

| Topology | Training images/s | Fit command wall time | Last-update loss |
| --- | ---: | ---: | ---: |
| Two Macs | 219.82 | 2,290.50 s | 8.965106 |
| Three Macs | 248.51 | 2,028.31 s | 8.901502 |

Adding the MacBook raised whole-epoch throughput by 13.05% and saved 262.19 s (11.45%). The three-Mac run committed all 500,000 images over 391 updates. It rolled back two workload changes, at cursors 12,800 and 241,920, when the trial increased update time. The final sample ledger and checkpoint matched.

The Mac Studio setup used temporary supplemental cooling. The MacBook used its built-in cooling. The laptop's peak recorded internal CPU and GPU sensor readings were 98.4 °C and 102.9 °C, respectively. Its available macOS thermal-pressure samples were nominal. These are measurements from this setup. Use the ambient range and thermal-state actions in [Chapter 1](01-commands.md#heat-and-ventilation-under-sustained-mps-load) when deciding how to operate your Macs.

## Step 2. Start on two Macs and offer the MacBook

Use [step 5 of the walkthrough](../three-mac-acceptance/README.md#5-admit-the-macbook-and-exercise-trial-rollback). The fixed three-Mac run and the repeated-prefix candidate trial use different workloads and require separate plans. Recheck code, environment and device fingerprints for both the pair and the candidate. A rejected candidate is a valid measured result.

## Step 3. Exercise removal and return

Track the pool decision and committed positions. [Use the W2 membership control](../three-mac-acceptance/README.md#5-admit-the-macbook-and-exercise-trial-rollback) after admission and offer W2 again. Keep management access and the original pair intact. A pool toggle does not simulate a failed transfer. Follow [Chapter 8](08-recovery.md) for fixed-run recovery.
