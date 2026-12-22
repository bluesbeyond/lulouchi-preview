# Independent acceptance from the release

Use the same [0.8.1 Build 2 wheel from GitHub](01-commands.md#download-and-verify-the-release) on every Mac. Record the supplied commit and SHA-256. Use an empty directory outside the checkout. Follow the [three-Mac procedure](../three-mac-acceptance/README.md) with the default auto preflight. Keep the [0.7 upgrade checks](rc1-acceptance.md) separate.

| Stage | How to accept it | Record locally |
| --- | --- | --- |
| Checkout and installation | Verify the same wheel on every Mac. Run `pip check`, `train doctor` and the [installed import check](10-pair-check.md#check-existing-environments). | Source commit, wheel checksum, Python and package versions |
| Optional manual placement | On two idle Macs, run the [six-image example](../../lulouchi/misc/sharding.md). Check one full-batch update and the actual physical forwards. | Output, loss, gradient and update checks |
| Native MPS | On each idle Mac, check the [MPS fixtures and controls](../../lulouchi/misc/mps-native.md#check-each-mac-independently) with CPU fallback disabled. Recheck affected shapes on the actual model. | Build, PyTorch and macOS versions, exit code, per-case status and any local workaround |
| Gradient replay (two Macs) | Follow the [replay check](10-pair-check.md#check-gradient-replay). Compare retained and replayed graphs with a single-Mac reference over 8, 23 and 24 rows. | Six comparisons, physical calls and recomputed blocks, BatchNorm checks and process audits |
| Starter and dashboard replay | The starter records three committed updates and shows update 3 in replay. | Starter CLI receipt and a redacted replay capture |
| Same dataset on one and two Macs | Follow [Chapter 2](02-inaturalist.md). Match all source hashes. Complete the real short probe and then 128 images in 16 updates per topology. | Dataset checksum, chosen shards and microbatches, counts, loss, elapsed time and checkpoint digest |
| Fixed three Macs (when available) | Follow [Group B setup](../three-mac-acceptance/README.md). Two verified direct worker routes are active. The fixed three-node job completes the same 128 images and 16 updates. | Two route checks, probe evidence, ledger and resource capture |
| Membership and recovery (when available) | With a qualified candidate, follow [Chapter 7](07-three-macs.md) for trial, removal and possible readmission. If the candidate is admitted, test the candidate-link interruption in a separate run. Follow [Chapter 8](08-recovery.md) for checkpointed recovery. | Trial verdict and reason, pre/post event cursor, continuous committed ranges, checkpoint digest, and any stage the configuration could not exercise |

Exercise the cases sequentially. The prepared iNaturalist path is the documented fixed three-Mac and elastic acceptance. The bundled FashionMNIST and LR-ASPP examples accept one or two shares. The [three-Mac COCO comparison](coco-fixed-pool-results.md) used a test build with a generalized fixed-pool planner. The resident DETR and YOLOS runners accept one remote peer. Run both single-Mac baselines and the documented pair for those cases, and record three-Mac resident support as outside this build.

A slower candidate may be rejected by design. Mark any admission-dependent drill as unexercised in that case. A checkpoint or ledger mismatch fails the corresponding drill. Performance acceptance is separate from setup acceptance. For a speed claim, compare the same workload with the fastest measured single machine and label short-window timings separately from whole-job timings. [Interpreting results](appendix.md)

For reproducibility, retain the settings and any command deviations. If you use material beyond the linked release and upstream sources, record where it came from. Remove host names, addresses, user paths and credentials from shared logs. See the [machine profiles](machine-groups.md) and [issue reporting guidance](../../CONTRIBUTING.md).

## Verify a native training loop

Start with the [CPU pair check](10-pair-check.md). Compare ordered results, global loss, input and parameter gradients and one optimizer update against the same single-process reference. Include a short final batch.

For an eight-row batch, compare `shard_weights = [5, 3]` and `rank_microbatches = [5, 2]` with an unsplit reference. Confirm the local calls are `[[5], [2, 1]]`. Put a valid comparison across the rank boundary and compute one loss over all eight outputs. Separately compare the earlier `microbatch_limits` mode at `[7, 5]` and `[14, 10]` for both 24 and 23 rows. The [native call guide](09-global-batches.md) explains how to read the trace.

For `training.gradient_replay = true`, compare each rank's captured and recomputed calls after backward. Read `recomputed_calls` and `recomputed_rows` in the [offline report](../../lulouchi/misc/selection.md#audit-a-run-offline). Missing receipts leave counts unknown. Count each sample and optimizer update once. The synthetic replay check uses independent forwards and frozen BatchNorm. Verify any training-time BatchNorm over the whole batch [at the layer boundary](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch).

Keep CPU transport, MPS arithmetic and recovery results separate. A completed short pair check can leave pressure rollback and sustained load untested. Follow the [layout checklist](09-global-batches.md#isolate-stride-failures) for hardware-specific failures. Record frozen BatchNorm backward and a sliced loss input as separate cases. Leave untested device paths open.

## Qualify the full epoch layout

Start with the [generated pair](02-inaturalist.md#step-5-run-the-same-setup-on-two-macs). Use the full extracted training directory in `INAT_TRAIN`. The installed generator creates a separate 1,280-image profile with the short-run audit removed. Use a fresh qualification on every topology. The [three-Mac profile](07-three-macs.md#run-a-fixed-three-mac-full-epoch) follows the same sequence.

~~~sh
export INAT_TRAIN=/absolute/path/to/train_mini
lulouchi prepare epoch --topology pair --images "$INAT_TRAIN"
lulouchi prepare sync job-epoch-pair.json
lulouchi prepare env job-epoch-pair.json --wheel "$WHEEL" --requirements "$LOCK"
~~~

Run each command after the previous one succeeds. Check the sync receipt for 500,000 files and the same content hash on every rank. Open the [resource monitor](http://127.0.0.1:8791/) in a second terminal with `python -m lulouchi monitor job-epoch-pair.json --port 8791`. Check each worker's prepared Python, real MPS self-test, available memory and thermal pressure before loading the candidates. Plan for heat during repeated high-load probes, especially on a laptop. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

~~~sh
lulouchi prepare probe job-epoch-pair.json --run-dir runs/epoch-pair-probe
lulouchi inspect probe --require-complete runs/epoch-pair-probe \
  --html receipts/epoch-pair-probe.html > receipts/epoch-pair-probe.json
~~~

### Choose the probe scope

The prepared probe holds the effective batch, model, precision and ordered data windows fixed. Either strategy resets the optimizer and model for each window. A window has one warmup and three timed updates. The budget starts after preflight, before worker setup. Command wall time also includes preflight and shutdown.

- `auto` is the default. With two or more distinct supplied splits and zero refinements it measures the paired layouts below. Otherwise it uses independent calibration.
- `layouts` tests the initial shards with their initial microbatches and each distinct supplied pair exactly as written. Set `refinements` to zero to limit the search to that table. For the earlier bounded refinement workflow, select `layouts` explicitly and allow up to eight additional measured proposals with `refinements`. Each layout finishes all windows before the next starts. An unsafe or incomplete layout cannot qualify. Fit starts with the winning sizes and cannot restore a wider unqualified microbatch.
- `calibrate` selects per-Mac microbatches independently before comparing splits. Use this strategy when exploring physical call sizes. Its initial workload is four updates per calibration vector per window, plus subsequent split comparisons. Check the plan on stderr. Smaller candidate lists or a shorter representative workload can make the comparison fit the 600 s maximum.

Watch `probe-progress` in the ledger or the resource monitor and the terminal for the current stage, trial, window, update, elapsed time and remaining budget at the last reading. A timed-out selection can use only fully measured safe layouts. A multi-Mac job must have two distinct safe splits unless the logical batch equals the rank count. Review `probe-timeout`, `probe-rejection` and `shard_probe.timed_out`. A timeout without sufficient evidence produces no plan. Start the next probe in a new directory.

### Independent calibration

In `calibrate` mode the probe first measures each node's microbatch at fixed shard boundaries. The lowest candidate sizes form a common reference. Each challenger varies one node and keeps its peers at that reference. Each window starts from the same model state and optimizer, discards one warmup update and times three updates. Two windows run candidate sizes in reverse order. `training.microbatches` gives the starting sizes and `training.micro_limits` caps exploration on each machine. Explicit `probe.candidates` contribute microbatch sizes to this first stage and shard layouts to the second. Use disjoint `probe.sample_offsets` to cover different image sizes.

The probe also tries a smaller size at two thirds of the starting size, rounded down to at least one. It multiplies successive sizes by 1.5 and rounds up when exploring larger sizes. It stops at the smaller of the node limit and its shard. Inspect `physical_calls` in `probe-step` to verify actual sizes including tails. A ceiling rejection excludes that size and larger candidates for the changed rank, including an earlier larger result if the reverse pass finds a lower limit. Incomplete physical counters stop calibration. A timeout can retain complete layouts only when the required comparisons exist. Review `probe-timeout` and the selection's `timed_out` flag.

For each node the probe compares samples per second of loader wait, coordinator-side input preparation when applicable, forward and backward. All trial windows must support a gain before replacing a size on speed. The default local tie margin is 1%. An explicit `probe.min_gain` replaces it. Among comparable near ties prefer lower observed driver use relative to the allocator budget, then lower comparable memory-controller cost, synchronized MPS time per sample and physical occupancy. A lower GPU busy percentage can still deliver the same work sooner. Review the selected costs, actual calls and measured sizes per rank.

Each rank reads local counters around the first forward through the final synchronized backward. This includes intervening loader waits. Byte counters give whole-host DRAM bytes per local sample and bytes per second. When only high-band residency is available, the signal is the mean fraction of controller time in labeled bands of at least 256 GB/s. Keep unlike units separate. The new per-step signal requires complete measurements. For older sampled intervals the reader requires at least 80% non-overlapping coverage per window. Background CPU covers observable persistent processes outside the training tree and needs 80% coverage per window. Compare overlapping CPU interquartile ranges for instrumented windows. Missing hardware data stays unknown.

The configured `training.physical_memory_target` acts as a ceiling for every rank, including warmup. At 60%, a 192 GiB Mac has a 115.2 GiB ceiling. The probe uses physical capacity minus real free pages. It rejects a layout at or below 20% real free on any Mac, even without an explicit target. The separate `system_peak_bytes` estimate discounts inactive pages. The MPS driver reading is separate. A normal-pressure ceiling crossing rejects that trial. Swap growth, serious thermal pressure and device failures retain their existing protection paths.

The second stage combines the chosen sizes and measures synchronous throughput on competing splits. Before moving rows, the selector compares the combined layout with completed, background-compatible trials at the same boundaries. It can reuse a closer result without another sweep. The local choices in `micro_selection` can therefore differ from the final `microbatches`. If the combined microbatches cross the ceiling, the affected ranks return to their measured reference and the combination is measured again. An unidentified failure uses the common reference. If the reference fails, the probe stops. Shards smaller than the selected microbatch run at their actual size.

### Choose the measured layout in either mode

The default `probe.selection` is `"balanced"`. For the RC4 speed preference use `"throughput"`. For the RC5 proximity preference use `"memory_and_arrival"` with a configured ceiling. This prioritizes the smallest mean arrival spread among safe layouts whose mean physical peaks are within five percentage points below the ceiling on every rank. It falls back to the fastest safe layout if that band is empty. The upper half of the old tolerance band cannot override a ceiling. All three choices honor positive `min_gain` and the memory checks.

With `balanced`, among layouts within 1% of the fastest eligible rate, prefer the smallest mean within-step spread between controller completion and complete worker receipts. `rank_wait_s` uses the last delivery as its reference. `ready_wait_s` uses the earlier status messages. `delivery_offset_s` is signed relative to the controller. Positive values mean a later reply. Coordinator blocking and gradient-ready times are separate diagnostics. An explicit positive `min_gain` requires a challenger to clear the original throughput range first. Inspect `micro-trials`, `micro-selection`, `probe-rejection` and `trials` in the run SQLite log. `selection.json` contains the measured layout used by fit. A multi-node fit requires distinct measured shard layouts when the effective batch allows it.

If a worker exits with `Existing system memory use is above the training target`, read its log and check true free pages, inactive and speculative pages, compression, pressure and swap on that Mac. Hashing an existing dataset can leave many file-backed pages in memory. Release unused job-owned buffers only at an idle boundary and remeasure. The inactive count alone cannot tell you what macOS can reclaim. Verify that the node has working headroom before restarting the probe with the same target. Keep this setup delay in the operator log and outside the measured fit time.

A fresh probe is required after a boot, swap-counter, device or matched configuration change. Check background load again if other jobs have changed since qualification. Historical profiles describe their own jobs and cannot certify current headroom.

Once the qualified layout is visible in the probe panel, use the same job configuration for the fit.

~~~sh
/usr/bin/time -p lulouchi train fit job-epoch-pair.json --run-dir runs/epoch-pair-fit
lulouchi inspect fixed runs/epoch-pair-fit --expect-nodes 2 --expect-samples 500000 --expect-updates 391
lulouchi train monitor --run-dir runs/epoch-pair-fit --mode replay
~~~

## Distinguish a budget cutoff from a failed link

A time budget covers setup after preflight, loader warmup and measurement. The deadline is checked before and after native calls. In-flight device work and cleanup can delay return to the terminal. Inspect `probe-timeout`, the last `probe-progress` row, and the final state. A short budget cannot establish a transport failure. For a failed qualification, use a fresh run directory, fewer paired layouts or a larger budget up to 600 seconds. A multi-Mac fit at batch 1,280 requires at least two distinct measured safe splits. A partially observed window has no standing. Preserve the rejected trials. A completed partial selection reports its cutoff explicitly.

The revised fit prints processed images and the current layout on the first update and every fifth update. A separate checkpoint message gives the durable cursor. After a restart the first count can fall back to the durable one. The reader reports mean physical peaks and maximum occupancy separately. Use the latter to verify the ceiling.

## Compare full epochs

Use the same complete training manifest, initial seed, workload, effective batch, loader configuration and environment throughout the comparison. Repeat the short probe with each Mac as coordinator. Keep each direction's selected plan, then start its own fresh epoch. For new single-Mac baselines, prepare a matching full job with zero workers, a one-element shard of `[1280]` and microbatches sized for the device. If the only topology under test is a third node added to an already measured pair, compare to the existing pair on the same workload and coordinator. The tutorial prefix remains a separate installation check.

After bringing the four run directories together, use the installed reader from any directory. Retain each run's SQLite files, session, timing and checkpoint generations.

~~~sh
lulouchi inspect compare-epochs \
  --solo-a "$SOLO_A" --solo-b "$SOLO_B" --pair-a "$PAIR_A" --pair-b "$PAIR_B" \
  --expect-samples 500000
~~~

Report training throughput and whole-run elapsed time against the fastest applicable single-Mac figure for the two pair directions. Record the `real` time from `time -p` as command wall time and the replay's training duration separately. Keep the physical-memory GiB by rank, final loss, exact committed coverage and verified checkpoint digest. SQLite copies should include the committed WAL, so take a SQLite backup while a recorder still has the file open. For ResNet training, consider rank-local BatchNorm statistics when comparing final loss across partitions. [RC5 full-epoch evidence](appendix.md#rc5-inaturalist-full-epochs)


## RC2 controls

For 0.8.1 follow [the clean lab procedure](../three-mac-acceptance/README.md) and keep new results separate from the [RC2 candidate checks](rc2-build4.md), the [Build 3 pair](rc2-build3.md), [Build 3 three-Mac appendix](rc2-build3-three-macs.md), [rank CSV](rc2-build3-ranks.csv) and [eleven findings](rc2-build3-issues.md). Record explicit pass, failure or unobserved status for each claim. Preserve first failures alongside retries.

Record the [18 issue dispositions and independent baseline](rc2-acceptance.md). Keep fresh probe, fit, numerical and recovery files for this wheel. Check [equal-call numerical controls](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects), full resource intervals, real transport events and qualification failures separately. Carry forward untriggered cases as unverified.
