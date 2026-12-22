# 8. Balance load and recover a prepared run

## Dynamic balancing and checkpoint recovery

For the RC2 epoch, inspect every checkpoint reason in [Chapter 7](07-three-macs.md). A balance rollback changes the next layout. It never rewinds committed training for a throughput decision. Verify a real link retry using the recovery ledger and an [uninterrupted reference](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology). An adaptive pause exercises another path.

Prepared multi-Mac fits enable dynamic balancing by default. Keep the effective batch and model fixed. The resource monitor shows the short probe that qualified the initial plan. The training view records each warning and each trial, acceptance or rollback.

- The soft warning line is five percentage points above the configured physical memory target, capped at 75% occupancy. With no explicit target, the soft line is 65%. A single quickly cleared warning is recorded. By default, three warning updates in a window of five, or 15 seconds of sustained readings above the line, can trigger a trial. The recovery line is two percentage points below the soft line.
- The coordinator tries a small shift from the pressured or late rank to a rank with observed headroom. It can reduce the pressured rank's microbatch if a shift cannot help. It compares coordinator wait, gradient arrival, transport time, update throughput and memory on the next window. With a rollback, later updates use the prior layout and already committed updates stay in the ledger.
- Real physical free at or below 20%, critical macOS pressure, a change to either swap counter, MPS allocation failures and severe thermal states remain hard stops. Read `coordinator.log` and `worker-N.log` for the failed node and reason.

## Prepared MPS memory guards since Build 3

The probe checks the physical target per Mac. The allocator uses the hard reserve at startup. For example, a Mac with 100 GiB of physical memory, 45 GiB genuinely free and a 60% target has 5 GiB of planning margin and 25 GiB to the hard floor. The driver budget can grow by at most that 25 GiB above its initial allocation. Metal's recommended working set, a positive environment limit and `training.mps_limit_bytes` can each lower the cap. Inactive pages give no additional headroom. Check the running job's measurements throughout the fit because other processes also use physical memory.

A normal-pressure probe can reject a candidate and test a smaller layout. A hard stop in any sample takes precedence. If an unchanged rank crosses its ceiling during the independent sweep, its reference has failed. Resolve the pressure and probe again. If a combined candidate identifies the over-limit ranks, retry just those ranks at their reference microbatches and measure the whole group again. An anonymous limit requires a fresh measurement of the full reference. New fits require current probe evidence. An MPS allocation failure stops the prepared run without replaying an update.

During fit, the receiving rank needs a complete window with nominal thermal state and spare physical and allocator capacity. The controller uses the highest observed per-item cost and the smallest margins in that window to check the proposed number of items. Missing evidence blocks an increase. The same checks apply to moving rows between shards and adding one item to a rank's physical microbatch. While testing a change, the coordinator rolls back the next layout if the receiver loses either margin, leaves nominal thermal state or trips its warning line.

A timed-out probe cannot extend the selected limits. A plateau on one rank leaves other ranks eligible. During a microbatch increase a system pressure warning on either rank causes rollback. A peer's brief soft occupancy warning alone does not. Persistent warnings take priority.

Compare full gradient delivery times, including early replies. A shift for wait must reduce the median delivery spread by more than 5% and keep median step time within 1% of the prior time. An increase may also qualify with a step time below 99% of the previous median and no wider spread. The profile records MPS allocation, controller traffic where available, and synchronized compute time separately. A stale or missing rank stops the decision. Compare `trial`, `accept` and `rollback` records with the [offline reader](../../lulouchi/misc/selection.md). The [native monitor](01-code.md#follow-changing-unified-memory-use-in-a-native-pool) exposes a separate opt-in policy for user-owned loops.

A boot or resource-identity change requires requalification. Verify current conditions before resuming a matching checkpoint. A probe from an earlier machine session cannot establish spare capacity today.

After a thermal stop, record the affected node's sensor readings and thermal pressure, then let it cool and verify normal thermal pressure before resuming. For a lower-load layout, run a fresh probe and start a new run. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

For a prepared run, the checkpoint manifest records two verified generations. The default interval is 25 updates. Use `training.checkpoint_steps` to change it. A temporary link failure retries once by default, controlled by `training.link_retries`. To resume after an operator stop or a resolved resource failure, reuse the same configuration and run directory.

~~~sh
lulouchi train fit job-pair.json --run-dir runs/pair-fit --resume
lulouchi train monitor --run-dir runs/pair-fit --mode replay
~~~

Compare the displayed completed and durable cursors. Recovery restores the durable cursor, moves the volatile tail to the discarded streams and recomputes those exact sample ranges. Verify the final checkpoint digest and one continuous sequence of committed ranges. Preserve the run directory, including the `fit-checkpoints` subdirectory.

To exercise the automatic link retry, use a small prepared pair and set `training.checkpoint_steps` to 4. Wait for the dashboard to show a nonzero verified checkpoint. Interrupt the dedicated worker SSH process for that job and keep the management session open. Confirm the worker can still be reached, then check the `link_retry` and `resume` events and final ledger. For a manual drill, stop the fit from its terminal and run the documented resume command.

## RC5 physical run evidence

- With 192-2 coordinating, the 500,000-image run tried shifting the split from 768+512 to 800+480 at cursor 6,400. It retained that split at cursor 12,800 after coordinator wait fell from 0.586 to 0.273 s in the comparison windows. Two later trials, 830+450 and 750+530, rolled back to 800+480 at cursors 37,120 and 359,680. The latter trial reduced the arrival gap but raised update time and triggered soft memory pressure. The coordinator's recorded peak returned to 60.9%.
- With 192-1 coordinating, the trial shifted 768+512 to 720+560 at cursor 284,160. Coordinator wait rose to 0.636 s and the update took longer. The fit returned to 768+512 at cursor 290,560. In both epochs the next committed update began at the published cursor and the ledger reached 500,000.
- In the separate 128-image hardware drill, only the worker's training SSH connection was interrupted. The management connection remained available. The interrupted fit had reached cursor 40 and the latest verified checkpoint was at cursor 32. Automatic retry reopened at 32, discarded the volatile tail and recomputed it. The restored fit committed 128 samples in 16 updates with one contiguous sample ledger and a verified final checkpoint.

## Adaptive starter

The option creates an adaptive training workload with framework-owned checkpoints. This drill uses a deterministic starter so you can verify sample order and loss without downloading data. A supervised child owns the live MPS session.

~~~sh
cd "$LAB"
lulouchi train init recovery --mps-recovery
cd recovery
lulouchi train adaptive adaptive.json --run-dir runs/first
lulouchi train adaptive adaptive.json --run-dir runs/first --status
lulouchi train monitor --run-dir runs/first --mode replay
~~~

The example finishes three updates and 17 samples. To repeat with the pair, insert the verified worker in `pool.toml` and use a new run directory. The same configuration and run directory are required for manual resume. If you extend the exercise, set a larger reproducible sample count in the workload as well as in `adaptive.json`.

- When a participant crosses the optional soft pressure threshold, the framework releases unused MPS cache and resamples the pool at the update boundary.
- If pressure persists, the supervisor restarts from a verified checkpoint at the same physical microbatch. Repeated pressure at the same checkpoint can lower the microbatch by one candidate. An MPS allocation failure enters the existing OOM path immediately. A hard resource failure stops safely.
- Each retry is logged with the checkpoint cursor and selected physical batch. At a fixed effective batch, the workload's update membership and number of committed updates are preserved.

A restarted adaptive process drops incomplete timing windows and pending increases. It needs new observations to try a larger size. A failed or incomplete measurement during a trial returns to the previous size.

The earlier Group A acceptance injected a soft warning on a real MPS worker by replacing the reported pressure in the test harness. It left the devices at normal load. The pair reopened at sample 8 and kept the physical batch limit of 8. The two full forwards processed 8 samples each; the tail processed one. The maximum matched loss difference against the single-machine run was 0.00000003.

![Recovery replay from the Group A two-Mac test](images/08-recovery.png)

## Exercise recovery with a prepared pair

For three Macs, use the [pause and resume procedure](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology). The wheel generates both the workload and the topology-specific pools.

From a [prepared pair directory](two-mac-081.md#prefix-and-recovery), use the revised source example. The original Build 1 generator always tried to open `job-elastic-source.json`, even for a two-Mac job. Use the pair's own sync and environment receipts. This creates a separate deterministic adaptive workload with 960 observations, 80 updates and no image input.

~~~sh
lulouchi prepare recovery --topology pair
lulouchi train preflight pool-recovery-pair.json --output receipts/recovery-preflight.json
lulouchi train adaptive job-recovery-pair.json --run-dir runs/recovery-control
lulouchi inspect adaptive runs/recovery-control --expect-samples 960 --expect-updates 80
~~~

Use the reviewed observer mapping from Chapter 1 on the standalone preflight if required. The adaptive command has no purge option. For an independent interruption use a fresh run name, stop only that job's supervisor after durable step 8 and run the identical command with the same interrupted directory to resume. Inspect both generations and compare all committed ranges and losses. The separate prepared image exercise uses `train fit --resume`. Never interrupt the management connection.

On the original Build 1 pair, separate training-link and coordinator interruptions at 40 images restored cursor 32. Both discarded just update 5, recomputed it and finished 16 updates. All committed losses, input digests, merged gradient norms and 53-layer BN digests matched the uninterrupted run. The final model and optimizer tensors matched exactly. A file digest checks integrity. A gradient norm cannot verify each gradient element.

The revised pair generator also completed the independent adaptive control. Interrupting the supervisor at 96 and resuming produced the same 80 losses, physical batch sequence, final model and optimizer as the uninterrupted 960-observation run. The run tried a larger physical batch and reverted it. This exercise measures recovery on a deterministic fixture. It does not measure image throughput.

## Read a cleanup receipt

Use `lulouchi inspect epoch` from [Chapter 7](07-three-macs.md#run-a-fixed-three-mac-full-epoch). In each rank's `cleanup_observations.events`, inspect step, physical call, trigger, elapsed seconds and the before/after snapshots. Driver drop is before minus after. Free change is after minus before. The totals add only complete signed observations. Missing pairs break the consecutive count. `longest_no_driver_drop` counts successive requests with unchanged or higher driver bytes, even across steps. A driver's decrease does not guarantee a rise in physical free. `net_benefit_bytes` stays unknown without a controlled experiment. Historical reports may lack these snapshots.

A 60% probe ceiling leaves 40% free for qualification. For a prepared pressure-policy fit the early local trim is armed at 57%, target cleanup can repeat above 60%, and the soft line is 65%. With the default five-update window, three warnings or 15 seconds of sustained pressure can trigger a local response. Each Mac must keep strictly more than 20% real free throughout. A hard guard, a swap change or missing telemetry needs investigation. Renew qualification after reboot or changed resources. Do not force a purge, count inactive pages, or disable a guard.

## Recover a prepared fit after Control-C

[Follow the fixed recovery exercise](../three-mac-acceptance/README.md#6-checkpoint-recovery-on-a-fixed-topology). Read exit 130, the durable cursor and the exact quoted resume command. Verify the writer has stopped. Resume only in the original directory using the same job and environment. A newer live cursor may include uncommitted work. The supervisor can check a previous intact slot when the newest digest fails. Restore verifies the payload and identity again. Keep the coordinator log and evidence of both attempts. Stopping a monitor leaves training alone.
