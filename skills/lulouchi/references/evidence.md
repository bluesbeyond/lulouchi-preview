# Read Lulouchi evidence without launching training

## Choose the reader

If the user gives a table or an exported report, start with that. For trusted local run directories from the matching build use only the reader relevant to the question. Resolve paths inside the requested workspace. Use the absolute Python of the trusted installation and pass paths as literal arguments. These examples assume `PY` and the relevant directory variables are already defined by the operator.

~~~sh
"$PY" -I -B -m lulouchi inspect preflight "$RUN"
"$PY" -I -B -m lulouchi inspect probe --require-complete "$PROBE"
"$PY" -I -B -m lulouchi inspect fixed "$FIT"
"$PY" -I -B -m lulouchi inspect compare-fit "$BASELINE" "$CANDIDATE"
~~~

Inspect status, structured output and exit code together. Some reports include file paths or model identifiers. Summarize the required fields instead of pasting raw output. Do not run an embedded retry or resume string. A single JSON file from `inspect` is already a summary. Passing it back as a raw run directory can fail. Use `inspect fixed` for completed prepared fixed fits, `inspect elastic` for changing membership and `inspect adaptive` for adaptive runs. For a native loop use its own optimizer ledger and, if enabled, `model.last_batch` or pool records. A forward, an RPC, a replayed block and a committed step have different meanings.

## Memory and qualification

Use the **final** window for each rank. Keep initial readings for context. Check the process conflict, cache decision, free memory margin and measured plan separately. A zero exit from `inspect preflight` can coexist with `ready=true` and `reserve_status=shortfall`. A healthy Mac can still lack the requested reserve.

Read `probe_margin.remaining_bytes` first. With physical memory T, actual free F and configured occupancy ceiling c, all in bytes except the fraction c, the reserve is `max(floor(T / 5) + 1, ceil(T × (1 − c)))`. A separate explicit free requirement can be stricter. The shortfall is `max(0, reserve − F)`. Divide once by 2³⁰ for GiB. For 100 GiB total, 38 GiB free and a 60% probe ceiling, the missing reserve is 2 GiB even with 20 GiB inactive. This is an example. Use the actual configured target.

Keep **more than 20%** real free on every Mac. Do not add inactive or speculative pages to free, infer a leak, or add overlapping system, process, MPS tensor and driver counts. The default `--purge auto` may request a system disk-cache reset once per eligible preflight. It may be skipped or denied. A new measurement decides. Respect an explicit `off`. In-job allocator cleanup does not establish physical memory reclaimed.

A reboot, changed resources, stale or missing telemetry, swap change or excessive thermal pressure invalidates a capacity inference. Do not grow a batch on old readings. For `partial`, timeout, `no_plan`, nonzero exit, contradictory status or missing required evidence, withhold the plan even if a candidate was selected. In 0.8.1 Build 2, `selection.shard_probe.timed_out` can leave `plan_qualified=true` next to `partial=true`. The partial flag and a failed `--require-complete` check rule out using that plan. A probe budget cutoff alone does not prove SSH loss. Explain the blocker and propose a fresh probe directory after the cause is addressed. Do not launch a retry. Wait for capacity or adjust only the affected job within its existing limits. A global memory deficit alone does not prove that reducing a microbatch would let preflight pass.

## Where time went

Confirm equal model, sample coverage, order, precision, effective batch and update counts. Compare time windows with the same endpoints. State whether the result is a probe, short run or full epoch. Never extrapolate a brief trial into a measured epoch.

- Compute images/s as committed training images divided by training seconds. Relative throughput change is `(candidate rate / baseline rate − 1) × 100%`. Give elapsed-time change separately. State which setup, failed attempts, validation and waits the elapsed timer includes. `inspect compare-fit` covers the fit subprocess including retries. Sync, environment setup and probes are excluded. To report first-run time, ask for the full timeline if absent.
- Compare each rank's shard and actual physical calls. Inspect complete gradient return on the coordinator clock, the arrival spread and the time the coordinator actually waited. These are distinct from GPU busy time. Missing bandwidth measurements stay unknown. An extra Mac can raise throughput and still delay the first result.
- Use measured rejection and rollback reasons. A smaller arrival gap alone cannot establish a faster update. For numerical drift check matching inputs and physical BatchNorm partitions before attributing it to transport.

## After an interruption

Find the durable checkpoint and its sample cursor. Count committed ranges once. Overlapping attempts alone cannot prove duplicate optimizer updates. For a fixed fit [recovery](https://github.com/bluesbeyond/lulouchi-preview/blob/v0.8.1/docs/manual/08-recovery.md#recover-a-prepared-fit-after-control-c) needs the same job, environment and original run directory, a stopped writer and a verified slot. A partial probe instead needs a fresh directory. Never manufacture a cursor or claim a successful resume without the post-resume record.
