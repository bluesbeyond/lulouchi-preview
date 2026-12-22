# 10. Set up and verify a pair

Use two trusted Apple silicon Macs, native Python 3.10 or 3.11 with the same patch version, and [verified OpenSSH access](01-commands.md#pair-a-worker-and-check-the-route). The commands run in Terminal with ordinary Python and SSH. The check uses synthetic inputs. You can run it locally without a model service, dataset or pretrained weights. Keep the two workspaces outside synced folders and the receipts private.

## One setup command

Start from [the installed 0.8.1 release](01-commands.md#install-and-verify). Keep `LAB`, `BASE_PY`, `WHEEL` and the wheel digest receipt from Chapter 1. If both environments already exist, go directly to [the environment checks](#check-existing-environments). Use a new pair workspace and replace the SSH alias, base interpreter and worker directory with your own. The command installs the same file into both environments.

~~~sh
umask 077
export WORKER=training-worker
SETUP_PY="$LAB/.venv/bin/python"
DIGEST=$(awk 'NR==1 {print $1}' "$LAB/receipts/wheel.sha256")
test "${#DIGEST}" = 64 || exit 1
export LAB="$LAB/pair"
mkdir "$LAB" || exit 1
cd "$LAB" || exit 1
"$SETUP_PY" -I -B -m lulouchi.pair_setup --host "$WORKER" \
  --worker-python /absolute/base/bin/python3.11 \
  --root "$LAB" --worker-root /absolute/local/pair-081 \
  --wheel "$WHEEL" --sha256 "$DIGEST" \
  --pool "$LAB/pool.json" >"$LAB/setup.json" || exit 1
~~~

Setup verifies the wheel digest, creates or checks both environments, installs matching packages and runs an ordered CPU forward and backward over SSH. It writes `pool.json` only after success and refuses to overwrite it. A 5 + 3 test split checks a pair across the boundary. The generated pool records the worker and uses equal shares by default.

Pair setup defaults to PyTorch 2.12.0, cloudpickle 3.1.2 and NumPy 1.26.4. This pair check uses its own environments. The prepared examples in Chapter 1 retain their separate PyTorch 2.7.1 lock. For offline setup, add `--requirements FILE` with one `name==version` per line including transitive dependencies, `--wheelhouse /absolute/wheels` and, if paths differ, `--worker-wheelhouse /absolute/worker/wheels`. Otherwise installation can use the package index. To select a controller interface, add `--bind-address ADDRESS` to setup and each standalone pair or arrival check.

## Check existing environments

For a pair from the walkthrough, set `PY="$LAB/.venv/bin/python"`, `WORKER="$WORKER1"` and `REMOTE_PY="$PY1"` and skip the two receipt lookups. Use the same version assertion on A and through strict SSH on W1. Include `--bind-address "$SOURCE1"` in the transport and replay checks.

Leave the source directory. Use the installed interpreters from the receipts for every remaining command. The isolated Python flag `-I` avoids importing a checkout from the current directory. The package version alone cannot distinguish builds.

~~~sh
cd "$LAB" || exit 1
PY=$("$BASE_PY" -I -B -c 'import json; print(json.load(open("setup.json"))["python"])')
REMOTE_PY=$("$PY" -I -B -c 'import json; print(json.load(open("pool.json"))["cluster"]["workers"][0]["python"])')
"$PY" -I -B -c 'import lulouchi as l; assert (l.__version__, l.__build__) == ("0.8.1", 2); print(l.__file__)'
"$PY" -I -B -m pip check
"$PY" -I -B -c 'from lulouchi.misc.sharding import manual_forward'
~~~

The generated pool is ready for ordinary native calls. For a separate check of a fixed row assignment on two idle Macs, run the [synthetic handwritten digit example](../../lulouchi/misc/sharding.md#run-the-check).

For an existing pair, set `PY` and `REMOTE_PY` to the absolute environment interpreters. To repeat the CPU check and retain its audit, use a new capture.

~~~sh
"$PY" -I -B -m lulouchi.pair_check --host "$WORKER" --python "$REMOTE_PY" \
  2>"$LAB/cpu.jsonl" &&
"$PY" -I -B -m lulouchi.pair_report "$LAB/cpu.jsonl"
~~~

Expect eight rows, two Python audits and one SSH session. This establishes transport and input gradients. The next step exercises Metal.

## Check gradient replay

Use the installed interpreters from the preceding step. The checker needs two idle Macs and no training data. First run [the standalone checks](../../lulouchi/misc/mps-native.md) in each environment with MPS fallback off. Review each failed case and any applicable workaround. Then start the following short comparison from the controller.

~~~sh
"$PY" -I -B -m lulouchi.misc.replay_check --host "$WORKER" --python "$REMOTE_PY" \
  2>"$LAB/replay.jsonl" || exit 1
~~~

Run only while both Macs are idle. If `memory_or_thermal_guard` stops a run, retain that JSONL separately and read both ranks' last `memory_action_reason`. An `awaiting_clean_updates` hold can follow a gap in monitoring. Compare `observation_gap_s` with `max_age_s` separately from the age of the latest reply. The checker records the first CPU AdamW construction in `optimizer_setup` before opening the pool. That setup performs no forward or update. Each measured case still creates and steps its own optimizer. Review current free pages, pressure, thermal state and swap before a new invocation. Do not bypass a hold or treat a subsequent pass as evidence of the first failure's cause. In separate processes use the [native MPS checks](../../lulouchi/misc/mps-native.md) on each Mac to isolate backend failures from cross-machine differences. Use the same optional `--bind-address ADDRESS` as in setup. The checker opens two successive SSH sessions and writes JSON lines to stderr. Look for six `verified` events covering 8, 23 and 24 rows, each with retained and replayed graphs compared against the same single-Mac initialization. Each comparison checks ordered outputs, one global objective, input and parameter gradients, frozen buffers and a single AdamW update including optimizer state. `training_bn_rejected` verifies that the running buffers stayed unchanged. `training_bn_verified` checks the original full-batch training BN with the downstream Linear distributed. Expect `complete` plus two worker audits and one controller audit with no blocked calls or Python socket attempts. Review errors and exit status before using the results.

This is a short FP32 correctness check. It cannot establish peak memory savings, high-pressure stability, throughput or general Metal kernel correctness. The [native guide](09-global-batches.md#replay-an-independent-encoder) explains the opt-in contract.

### Two-Mac verification before packaging

**Historical 0.8.0rc1 Build 4.** Read the [0.8.1 release scope](preview-081.md) and [RC2 Build 4 verification record](rc2-build4.md) separately. Two fresh environments used the older validation wheel. Only documentation changed during release packaging. Its public checksum file belongs only to 0.8.0rc1. Both passed dependency checks and matched all 104 package files. The controller was an M3 Ultra with macOS 27.3 and the worker an M2 Ultra with macOS 27.2.1. Both ran PyTorch 2.12.0 with MPS fallback disabled. These results describe a short synthetic correctness run only.

| Logical rows | Controller blocks | Worker blocks | Verified comparisons to single-Mac MPS |
| --- | --- | --- | --- |
| 8 | 5 | 2 + 1 | Retained graph and replay |
| 23 | 7 + 6 | 5 + 5 | Retained graph and replay |
| 24 | 7 + 7 | 5 + 5 | Retained graph and replay |

Each replay used the original physical blocks. Across all six comparisons, outputs, loss, updated parameters and frozen buffers matched exactly. Maximum absolute differences were below 9.32e-10 for input gradients, 2.99e-8 for parameter gradients and 3.73e-9 for AdamW state. Replaying training BN was rejected with unchanged buffers. When only the downstream Linear was distributed, the full eight-row BN updated once and the compared outputs, loss, gradients and buffers matched exactly. The prepared rank-local BN merge has separate synthetic regression coverage. This run did not exercise distributed SyncBN.

There were 29 in-process memory samples per rank. Both reported stable pressure decisions, nominal thermal state and unchanged swap counters. The standalone training check used two successive SSH sessions. The controller and both workers recorded zero Python socket attempts and zero blocked operations. No model service was required.

**Separate native checks returned exit 1 on both Macs.** Seven cases per device exposed five issues. Three Smooth L1 layout combinations failed, frozen channels-last BN failed in backward, the channels-last encoder gave a wrong input gradient, the combined FP64 copy and cast failed, and the mask count was high by one on all three reductions. The [local controls and workarounds](../../lulouchi/misc/mps-native.md) passed. Both resize paths and the three sampled linear shapes matched. The M2 retained its conservative 24,576-row cap. These observations leave the failing native paths open. No full epoch, sustained pressure trial, bandwidth comparison or replay memory saving was established.

## Run the starter on both GPUs

Only proceed on idle, ventilated machines. Read the [operating guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load) and stop on competition or an unsafe reading. Run each command after the previous one succeeds. The doctor checks the controller. Preflight samples both Macs and performs an MPS calculation on each. Resolve any block before proceeding.

~~~sh
"$PY" -I -B -m lulouchi train doctor
"$PY" -I -B -m lulouchi train preflight "$LAB/pool.json" --verify-idle --output "$LAB/preflight.json"
"$PY" -I -B -m lulouchi train status "$LAB/pool.json"
"$PY" -I -B -m lulouchi train init "$LAB/starter"
"$PY" -I -B -m lulouchi train run --run-dir "$LAB/runs/pair" \
  "$LAB/pool.json" "$LAB/starter/train.py"
~~~

Check for two MPS nodes and three updates. The starter uses the selected `pool.json`. Its own default `starter/pool.toml` has no worker. To inspect the recording, run `"$PY" -I -B -m lulouchi train monitor --run-dir "$LAB/runs/pair" --mode replay`. Stop the viewer before measuring.

For [your own training loop](01-code.md), wrap the independent model once with `parallelize(model)`. Keep the global loss and optimizer in your script. The launcher passes the pool configuration to the script. An explicit path in Python overrides that selection. `open_pool` also needs a model factory. For offline evidence enable `training.profile_steps` and record committed updates with `record_step`. [Read calls and waits](09-global-batches.md#read-the-evidence)

## Optional bounded device check

This standalone check first repeats CPU verification, then runs a synthetic MPS load for ten seconds, finishing at an update boundary. `--steps 0` requests zero additional updates. The 0.65 non-free target applies only to this check.

~~~sh
"$PY" -I -B -m lulouchi.pair_check --host "$WORKER" --python "$REMOTE_PY" \
  --stress-seconds 10 --steps 0 --target 0.65 2>"$LAB/device.jsonl" &&
"$PY" -I -B -m lulouchi.pair_report "$LAB/device.jsonl" --steps 0
~~~

Check for positive `stress_updates`, zero `measured_updates`, three Python audits and two SSH sessions. Compare each rank’s free pages, inactive pages and MPS driver bytes before and after process-local cache release. Inactive pages never count as actual free memory.

## Compare 50 native updates separately

Start with the small CPU reference. The device comparison needs at least 128 GiB of RAM per Mac, at least 64 GiB and 55% genuinely free, plus 16 GiB of allocator headroom. Recheck both hosts before continuing.

~~~sh
"$PY" -I -B -m lulouchi.misc.knee_check --cpu-only
"$PY" -I -B -m lulouchi.misc.knee_check --host "$WORKER" --python "$REMOTE_PY" \
  2>"$LAB/knee.jsonl" &&
"$PY" -I -B -m lulouchi.misc.knee_report "$LAB/knee.jsonl" >"$LAB/knee-summary.json"
~~~

The current build uses native `rank_microbatches` to limit each Mac’s physical calls without rewriting the model. All candidates keep the same 5 + 3 assignment and ordered global loss. Caps `[5, 2]` produce `[5]` and `[2, 1]`. Check `physical_calls`. Five candidates run in both orders, with one warmup and four timed updates per window. That gives 50 updates, 40 timed. The [arrival report](../../lulouchi/misc/arrival-check.md) compares complete worker replies to local completion, separately from time blocked at joins. This test cannot qualify another workload or replace a [prepared probe](acceptance.md#qualify-the-full-epoch-layout).

Keep each attempt separate and investigate incomplete runs. The audit hook checks Python network and process events in the verifier processes. Native code, SSH configuration and unrelated applications require separate observation. No system cleanup is involved.

[Placement and recovery](08-recovery.md) · [Global losses and diagnostics](09-global-batches.md) · [Version history](11-version-history.md)
