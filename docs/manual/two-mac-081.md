# Two-Mac verification for 0.8.1

Start with [Chapter 1](01-commands.md) in a new local directory and the [128-image exercise](02-inaturalist.md) on both machines. Use your own verified worker and bind address. Run commands from outside the source tree. Keep the prepared objects separate from the input directories. All paths and run names below are local to the coordinator.

## Verify the environment

~~~sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
lulouchi --version
python -m pip check
lulouchi train doctor
lulouchi train preflight ../pool.toml --verify-idle --output preflight.json
~~~

In the paired case directory, `../pool.toml` is the native pool created in Chapter 2. Check normal pressure, thermal state, boot identity and swap counters on each machine. Measure free pages independently of inactive, speculative and compressed pages. Leave more than 20% physically free. A 60% probe ceiling is an upper bound per machine. Do not try to fill it. Use the prepared interpreter for each node after `prepare env`. Keep management SSH separate from training SSH.

A persistent Python history viewer blocked the first check in this exercise. The exact reviewed command and script digest were registered by the operator. See [reviewing a local observer](01-commands.md#reviewing-a-local-observer). A short CPU spike can prompt one additional sample window. Sustained utilization above 60% calls for review. Utilization alone does not veto a run.

## Prefix and recovery

Use `--audit-numerics` with `prepare init` in [Chapter 2](02-inaturalist.md). This fixes the measured layout for each short control and commits every four updates. If you completed the pair in Chapter 2, keep that control and use fresh run and output names. Keep these audited timings separate from production measurements.

~~~sh
cfg=job-pair.json
mode=pair
lulouchi prepare sync "$cfg"
lulouchi prepare env "$cfg" --wheel "$WHEEL" --requirements "$LOCK"
lulouchi prepare probe "$cfg" --run-dir "runs/$mode-probe"
lulouchi inspect probe --require-complete "runs/$mode-probe" --html "receipts/$mode-probe.html"
lulouchi train fit "$cfg" --run-dir "runs/$mode-fit"
lulouchi inspect fixed "runs/$mode-fit" --expect-nodes 2 --expect-samples 128 --expect-updates 16
~~~

Use `cfg=job-single.json`, `mode=single` and `--expect-nodes 1` for the solo control. Verify 16 consecutive updates of eight, the actual calls on each rank, final cursor and checkpoint hash. Check [recovery](08-recovery.md) on the same topology. A difference between two topologies with local training BN can begin at the first forward. Compare within a topology before investigating changes in microbatch membership.

## Full epoch

[See the four completed RC1 Build 1 fits](release-081.md#independent-full-epochs-on-build-1). Their workload and timing definitions match this procedure. The [additional M2-led short probe](release-081.md#separate-operator-experiment) illustrates a limitation of reversing the same candidate vectors. Include splits on both sides of equal shares and check each width against the new rank's limits. The operator controls which vectors may be tried. Lulouchi decides which measured plan qualifies and when to keep or roll back a trial.

Use the original iNaturalist 2021 train_mini with 500,000 local images. Verify the complete archive, the ordered manifest and 10,000 class labels. A partial download can provide a setup prefix only. The [full-epoch procedure](acceptance.md#compare-full-epochs) needs both solo runs and both coordinator directions. Always start a new probe after reversing the route. Keep the unmodified FP32 ResNet-50, cross entropy, SGD, seed 197 and 1,280 examples per update. Disable the optional numerical audit for timing.

~~~sh
lulouchi prepare epoch --images "$INAT_TRAIN" --topology single
lulouchi prepare epoch --images "$INAT_TRAIN" --topology pair
~~~

Review each generated layout before use. The suggested ratios are examples. Vary each rank's sample count, microbatch and number of calls independently. Record operator-proposed alternatives separately. Repeat the sync, env, probe, inspection and fit commands above with the corresponding epoch configuration and fresh names. Use offsets 0 and 250000, one warmup and three timed updates per window. Compare throughput first. Among measured safe layouts within 1%, inspect the full gradient delivery gap, coordinator wait and peak occupancy. Keep rejected layouts and reasons. Verify the first 50 steps and continue through the 800-image tail. The full ledger must contain 390 × 1,280 + 800, with no gaps or duplicates. Verify the final checkpoint against its manifest.

Report training time, fit process time and outer command time separately. Time first preparation, transfer, environment creation and qualification as well. Keep the source of each interval and record any warm caches or retries. Establish speedup only against the fastest completed solo run for the same metric. A partial fit, an interrupted fit and a probe cannot supply that baseline.

## Export a completed epoch

Use the installed `lulouchi inspect` commands from a clean directory. Keep the original verified environment for the measured run. The reader takes the corresponding probe directory and checks that the fit used the selected plan and the same data, code and environment. It rejects a recovered fit for the uninterrupted timing comparison. Keep all original receipts in a private directory.

~~~sh
lulouchi inspect epoch runs/epoch-single-fit \
  --probe runs/epoch-single-probe --output receipts/epoch-single --expect-samples 500000
~~~

Choose a fresh output directory per run. Review `summary.json` for ranks, probe trials, rejected ranks, committed checkpoint steps and balance events. Check `steps.csv` for every half-open range, physical call, loss, gradient delivery and coordinator wait. A change applies to the **next** update. The 800-image tail does not count as a downshift. Check each rank's `minimum_free_bytes` separately. The peak values may come from different samples. Process footprint, the MPS driver and live tensors overlap. Do not add them. A null bandwidth field means no complete series was available. A DRAM residency ratio has no byte unit. Request and response byte counts measure transport.

The installed reader runs after training. The operator records outer elapsed time independently with `/usr/bin/time -p` and records the durations of sync, environment setup and probing. The framework records training time, process time, step data and checkpoints. Include failed attempts when reporting first-use costs. Treat cached and cold preparation separately.

## Read the numerical audit

After qualifying both prefix jobs, run the [same-call controls](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) for single and pair. Use `lulouchi inspect compare-layouts runs/single-control runs/pair-control`. Save both the exact comparison and the tolerance report. Never interpret the frozen statistics control as a change to the production model.

Use the revised wheel on all participating devices and `training.audit_numerics=true` for every compared job. Check the package digest. An older recording contains gradient norms but cannot provide the newer whole-gradient and post-update digests. Use the original script for timing controls. Run these examples with locally generated, trusted configurations and matching prepared code only.

~~~sh
lulouchi inspect compare-audits \
  runs/pair-fit runs/link-retry runs/manual-resume --expect-samples 128
lulouchi inspect compare-audits \
  runs/single-fit runs/pair-fit --expect-samples 128
~~~

The first directory is the reference. The command verifies complete ledgers and checkpoint manifests, then reports the first step where each field differs. A mismatch exits 1. A run with incompatible work or missing evidence raises an error. For the dense image exercise this covers example order after augmentation, physical calls, per-call inputs, sample denominator, loss, merged gradient norm and bytes, BN state, model and optimizer state. Row digests need a batch dimension on every tensor leaf. Hashes are private diagnostic data. Keep the original receipts offline. The additional copies and hashing change throughput.

This optional command executes the model referenced by the session. Only use a trusted local session. For an independent calculation of the second half of the first update, prepare the same image exercise locally on each host. Check free memory, thermal state and the MPS canary first. Use each trusted local session's own code and image paths. This optional diagnostic executes one forward and backward on the local device. It never opens a worker connection or calls an optimizer.

~~~sh
lulouchi train audit-block runs/pair-fit/session.json --start 4 --count 4
~~~

Compare model and input digests first. The command reports a summed loss and scales the backward pass by the original global denominator. To compare with the first step of a 4 + 4 job, add the two corresponding local sums and divide by eight. Changing physical batches changes the BN statistics. Small differences can also appear on identical batches computed on different devices.
