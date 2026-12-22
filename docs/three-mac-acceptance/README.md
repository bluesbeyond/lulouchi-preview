# Train on three Macs with Lulouchi 0.8.1

**You can complete this walkthrough in macOS Terminal without Codex.** A is the coordinator. B and C are workers W1 and W2. A runs a local replica too. Start with three trusted, idle Apple silicon Macs, two direct links and a native Python 3.11 interpreter of the same patch version on each Mac. The reference environment uses Python 3.11.9.

Use the handbook in the [v0.8.1 release bundle](../manual/01-commands.md#download-and-verify-the-release). The [independent RC2 Build 3 measurements](../manual/rc2-build3-three-macs.md) describe a previous run. Start in a new, empty directory outside sync services. The installed wheel contains the workload, job generator and receipt readers. You need no source checkout, helper script, notebook, external scheduler or AI service. The generated `workload/model.py` is the ordinary PyTorch model, data and optimizer definition. Leave it unchanged for acceptance. The application never calculates rank offsets. To train your own model, see [the Python integration guide](../manual/01-code.md) and [the native loop below](#use-an-existing-pytorch-loop).

**What remains your decision.** You own sample meaning, the loss and which forwards can run independently. Each rank may use a different number of physical calls. Local training BatchNorm sees those smaller calls. The logical optimizer batch, ordering and denominator can agree while outputs, gradients and running buffers differ. Use the [layout controls](#separate-batchnorm-and-partition-effects) before interpreting a topology change.

**Already have Thunderbolt 4 or USB4?** Check the actual routes below. No Thunderbolt 5 or RDMA is required. For a small synthetic run first, see the [quickstart](../manual/lulouchi-skill.md) or [中文快速入门](../manual/lulouchi-skill.zh-CN.md).

## 1. Turn on and pair the three Macs

Use separate management access. Keep the machines powered, cooled and awake. Check the following on **each** Mac before starting. Confirm the local account has a private, writable workspace outside all sync services. Leave unrelated processes and macOS settings alone. A restricted terminal can block route or swap reads with `Operation not permitted`. Repeat the read in an authorized ordinary Terminal. Leave system policy, indexing, sync and other applications alone. Incomplete telemetry cannot establish readiness.

~~~sh
hostname
sw_vers
uname -m
system_profiler SPHardwareDataType SPDisplaysDataType
command -v python3.11
sysctl -n hw.memsize kern.memorystatus_vm_pressure_level
/sbin/ifconfig bridge0
pmset -g therm
vm_stat
sysctl vm.swapusage
df -h "$HOME"
~~~

Keep hardware output private. Confirm arm64, the selected interface and addresses, normal memory pressure, stable swap, and **more than 20% real free** on each Mac. Count `Pages free` times the page size printed by `vm_stat`. Keep inactive, speculative and compressed pages separate. The preflight repeats measurements and checks MPS. A brief CPU spike can prompt one more window. Persistent CPU above 60% is advisory. Unknown Python workloads can block a run independently of CPU usage.

Enable Remote Login for the intended accounts through the owner. Verify each host key on a trusted channel before accepting it. Use existing keys for noninteractive SSH. On A, replace these documentation addresses and the two account names. Each source is A's address on the route to that worker. The addresses can share a source on a single bridge.

~~~sh
export IFACE=bridge0
export WORKER1=worker@192.0.2.2
export SOURCE1=192.0.2.1
export WORKER2=worker@192.0.2.3
export SOURCE2=192.0.2.1
/sbin/route -n get 192.0.2.2
/sbin/route -n get 192.0.2.3
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE1" "$WORKER1" hostname
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE2" "$WORKER2" hostname
~~~

Replace the IPs in the route commands too. Require the selected interface for both. On B and C run `/sbin/route -n get 192.0.2.1` with the matching A address. Verify a return login on each worker with `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b WORKER_IP account@A_IP hostname` before rotating roles. A fixed job initiates both connections from A. No B-to-C connection is needed. Stop if any route or identity is unexpected.

A return route, a verified host key and permission to log in are separate checks. For a host-key failure, authenticate the fingerprint through a trusted channel. For a public-key denial, have the owner authorize the intended account before switching roles. Never disable strict checking. A failed reverse login rules out rotating that role, even if replies to the fixed coordinator arrive. Record separate outcomes for A → W1 and A → W2 with reply routes (fixed), and every intended replacement coordinator → its workers (rotation). A reverse host-key failure leaves subsequent account authentication unknown.

On **each Mac**, set `BASE_PY` to the absolute path of the same arm64 Python 3.11 patch release. In a non-interactive SSH session the login shell's PATH may be absent. If `python3.11` is missing there, check the absolute executable and architecture, then check the actual venv as in step 3. Do not change system Python.

~~~sh
export BASE_PY=/absolute/path/to/python3.11
"$BASE_PY" --version
"$BASE_PY" -c 'import platform, sys; print(platform.machine(), sys.executable)'
~~~

## 2. Install and check MPS

Use the same [verified 0.8.1 bundle](../manual/01-commands.md#download-and-verify-the-release) on each Mac. Set `BUNDLE` to its actual directory. Keep the matching archive for provenance. In a new terminal restore the variables and activate the venv again. Run the following in **three local terminals**, once per Mac. Stop on any error.

~~~sh
umask 077
export BUNDLE="$HOME/workspace/0.8.1"
export LAB="$HOME/workspace/lulouchi-081"
export WHEEL="$BUNDLE/lulouchi-0.8.1-2-py3-none-any.whl"
export LOCK="$LAB/requirements.lock"
export SHARED=/Users/Shared/lulouchi-081/objects
export PYTORCH_ENABLE_MPS_FALLBACK=0
unset PYTHONPATH
(cd "$BUNDLE" && for asset in lulouchi-0.8.1-2-py3-none-any.whl lulouchi-0.8.1-source.tar.gz; do
  awk -v f="$asset" '$2 == f {print}' SHA256SUMS | shasum -a 256 -c - || exit 1
done) || exit 1
mkdir -p "$HOME/workspace"
mkdir "$LAB" && cd "$LAB" || exit 1
mkdir -p "$SHARED" && test -w "$SHARED" || exit 1
"$BASE_PY" -m venv "$LAB/.venv"
source "$LAB/.venv/bin/activate"
python -m pip install "$WHEEL" torch==2.7.1 torchvision==0.22.1 cloudpickle==3.1.2 numpy==2.2.6 pillow==11.3.0
python -m pip check
python -m pip freeze --exclude lulouchi > "$LOCK"
shasum -a 256 "$WHEEL" "$LOCK"
command -v python
lulouchi --version
lulouchi train doctor
lulouchi prepare workspace "$LAB"
~~~

Both supplied files must report `OK`. Check `lulouchi 0.8.1 (Build 2)`, matching wheel and lock hashes, Python versions, `arm64` and the MPS canary result `4.0`. A new virtual environment avoids importing an earlier installation. Keep the worker Python paths printed by `command -v python`. Only use paths owned by the training account, including the parent of `SHARED`. That path must be identical on each machine and local to each disk. Select a new location if it exists under another account.

If `python3.11` was absent from PATH, continue using the verified absolute path in `BASE_PY`. Run `command -v python` only after activation.

For an offline installation use `--no-index --find-links /absolute/wheelhouse` with pip and add `--wheelhouse /absolute/wheelhouse` to every `prepare all` or `prepare env` below. The mirrored dependency wheels must exist on **each** Mac at that path. The prepared jobs provision separate managed environments from A's wheel and exact lock. The remote account must also have MPS CPU fallback disabled for noninteractive SSH. The generated jobs refuse a replica reporting enabled fallback. Before staging, run [native diagnostics](../../lulouchi/misc/mps-native.md#check-each-mac-independently) on each idle Mac. Exit 1 requires reviewing the failed operator and its control. Exit 2 or no usable report stops qualification. Keep reports private.

## 3. Download data and generate the jobs

Continue on **A** in the same shell, keeping the route variables from step 1. Use each worker's absolute interpreter path from step 2. Replace the account placeholders. Check both interpreters through the actual routes. If using a custom OpenSSH config, use `-F` on the route checks and `--ssh-config /absolute/config` on `prepare init`.

~~~sh
cd "$LAB"
export PY1=/Users/worker/workspace/lulouchi-081/.venv/bin/python
export PY2=/Users/worker/workspace/lulouchi-081/.venv/bin/python
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE1" "$WORKER1" "$PY1" --version
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE2" "$WORKER2" "$PY2" --version
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE1" "$WORKER1" "PYTORCH_ENABLE_MPS_FALLBACK=0 $PY1 -m lulouchi train doctor"
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE2" "$WORKER2" "PYTORCH_ENABLE_MPS_FALLBACK=0 $PY2 -m lulouchi train doctor"
lulouchi pool write pool.toml --worker W1 "$WORKER1" "$SOURCE1" "$PY1" --worker W2 "$WORKER2" "$SOURCE2" "$PY2"
lulouchi pool list pool.toml
~~~

Expect `local, W1, W2` in that order. To try the [ordinary PyTorch entry point](#use-an-existing-pytorch-loop) first, run that section now and return to `cd "$LAB"` here before generating the jobs. Use an existing [iNaturalist 2021 train_mini](../inaturalist/README.md) root containing class directories. Keep the source outside `SHARED` and the new case. For a prefix alone you can replace `--images "$INAT_TRAIN"` with `--archive /absolute/train_mini.tar.gz` or explicitly `--download`. Use the same source for all comparisons. An archive prefix can differ from the sorted directory prefix.

~~~sh
export INAT_TRAIN=/absolute/path/to/train_mini
lulouchi prepare workspace "$INAT_TRAIN" --scan
lulouchi prepare init demo --pool pool.toml --images "$INAT_TRAIN" --workspace "$SHARED" --interface "$IFACE" --audit-numerics
cd "$LAB/demo"
shasum -a 256 -c prefix-sha256.txt
~~~

Check 128 successful entries. The same files feed `job-single.json`, `job-pair.json`, `job-three.json` and the separate repeated-data `job-elastic-source.json`. The first three use FP32 ResNet-50, a 10,000-class head, seed 197, SGD, effective batch 8, and checkpoints every four updates. Auditing fixes the chosen layout during each numerical control. Each node reads its own staged copy. No manual split or extra launcher is needed.

## 4. Measure the sample distribution and choose a topology

Run one line at a time on A. Wait for success and read the receipts before continuing. `prepare all` runs sync, environment setup and a fresh workload probe. Each probe and fit has its own preflight. Leave cache policy at the **default auto**. Each Mac has a 60% physical occupancy ceiling during qualification. Leave unused memory free. The `--require-complete` option stops the procedure when a probe reaches its deadline with only partial results.

~~~sh
lulouchi prepare all job-single.json --wheel "$WHEEL" --requirements "$LOCK" --start-clock --run-dir runs/single-probe
lulouchi inspect preflight runs/single-probe --expect-nodes 1
lulouchi inspect probe --require-complete runs/single-probe --expect-nodes 1 --html receipts/single.html > receipts/single-probe.json
lulouchi train fit job-single.json --run-dir runs/single-fit
lulouchi inspect preflight runs/single-fit --expect-nodes 1
lulouchi inspect fixed runs/single-fit --expect-nodes 1 --expect-samples 128 --expect-updates 16 > receipts/single-fit.json
~~~

~~~sh
lulouchi prepare all job-pair.json --wheel "$WHEEL" --requirements "$LOCK" --start-clock --run-dir runs/pair-probe
lulouchi inspect preflight runs/pair-probe --expect-nodes 2
lulouchi inspect probe --require-complete runs/pair-probe --expect-nodes 2 --html receipts/pair.html > receipts/pair-probe.json
lulouchi train fit job-pair.json --run-dir runs/pair-fit
lulouchi inspect preflight runs/pair-fit --expect-nodes 2
lulouchi inspect fixed runs/pair-fit --expect-nodes 2 --expect-samples 128 --expect-updates 16 > receipts/pair-fit.json
~~~

~~~sh
lulouchi prepare all job-three.json --wheel "$WHEEL" --requirements "$LOCK" --start-clock --run-dir runs/three-probe
lulouchi inspect preflight runs/three-probe --expect-nodes 3
lulouchi inspect probe --require-complete runs/three-probe --expect-nodes 3 --html receipts/three.html > receipts/three-probe.json
lulouchi train fit job-three.json --run-dir runs/three-fit
lulouchi inspect preflight runs/three-fit --expect-nodes 3
lulouchi inspect fixed runs/three-fit --expect-nodes 3 --expect-samples 128 --expect-updates 16 > receipts/three-fit.json
cat receipts/three-fit.json
~~~

The generated single and pair short budgets are 120 seconds. The three-Mac and elastic-source budgets are 240 seconds. Use `--probe-seconds` at initialization to request a different short budget, up to 600 seconds. Full epochs use 600 seconds. Follow stage, layout, window, completed steps and remaining seconds on stderr. Sync, environment setup and preflight take additional time.

**Read the progress line on A.** `completed_steps` counts measured updates including warmups. `pending_steps` counts work still queued. `eta_s` estimates seconds at the observed pace, including window overhead. It is absent before an update. Read `eta_scope` beside it. A layouts queue excludes future refinements. Adaptive calibration projects only its current window. A warning at 90% of the remaining budget is advisory. `remaining_s` is the actual budget at the last observation. Keep the directory even on timeout. Do not trust a partial selection.

| Probe status | Next action |
|---|---|
| `complete` | Review the measured winner and strict inspection. |
| `complete_with_rejections` | Read `rejection_details` and check the eligible measured layouts before fitting. |
| `partial` | The deadline cut off qualification. Keep the diagnostic selection. The command fails and a fresh probe must qualify the job. |
| `no_plan` | Read the failure kind, timing, last progress, rejected ranks and retry advice. Inspection writes JSON and optional HTML then exits nonzero. |

Read `probe-result.json` inside the probe directory. For a failed command that never started a probe, check the terminal error first. Preflight `probe_margin` uses minimum physical free minus the reserve. Setup `margins` use a new reading and an estimate for model parameters and gradients alone. Actual incremental usage also depends on activations, optimizer, loaders, other apps and MPS cache. For a measured ceiling event, compare growth and excess bytes with the limit and timestamp. Wait for safe free memory. Never count inactive or speculative pages as additional capacity.

**Read three separate decisions.** `ready` describes process and system health. `reserve_status` compares each rank's minimum real free with the probe reserve, where `unconfirmed` still requires measurement and `unknown` means no margin evidence. A shortfall triggers one fresh window across the pool with a second cache request disabled. A persistent shortfall stops before replica setup and reports zero completed steps. `plan_qualified` requires a completed eligible selection. A fresh margin can still fail during a physical call. A historical Build 3 failure can contain six separate rejections even though it completed zero updates.

**After a refusal on A**, read both windows, the affected rank, deficit in GiB, cache decision and remaining time in the terminal, `inspect preflight` and the failed probe report. `permission_denied` records a refused system request. A later increase in free bytes has no established cause. Wait for actual free memory and stable counters. Confirm conditions on each Mac with step 1, then use the new directory below if the same data, code and environment remain prepared. This starts a new guarded measurement. Repeating sync checks files and cannot establish memory recovery.

~~~sh
lulouchi prepare probe job-three.json --run-dir runs/three-retry-probe
lulouchi inspect preflight runs/three-retry-probe --expect-nodes 3
lulouchi inspect probe --require-complete runs/three-retry-probe --expect-nodes 3 --html receipts/three-retry.html > receipts/three-retry.json
~~~

Only follow this retry branch after a failure. Substitute its directory in subsequent comparisons and keep the original refusal.

Check the JSON files and the [live view](#7-record-and-capture-the-whole-run). Require `ready: true`, `partial: false`, fallback `false` on each participating rank, 128 committed samples, 16 updates, a positive contribution from each rank and `checkpoint_verified: true`. A rank's microbatch caps a physical call. Its calls, including the remainder, add up to its shard. The shards together account for the logical update. Inspect the selected and rejected candidates, each rank's compute and complete gradient arrival times, coordinator wait and memory.

**Read cache decisions.** A healthy `headroom` decision skips the system request even when inactive memory is large. `busy`, `guard` and `insufficient_cache_evidence` also skip it. Inspect `attempted`, `before`, `after` and `free_change_bytes` when a request occurs. A denial is a recorded outcome. A second sampling window disables a duplicate request. Check the first window as well. Never run a manual purge or escalate permissions. See [the exact policy and job-local pressure cleanup](../manual/01-commands.md#macos-memory-and-cache-controls).

**If a command fails**, keep its run directory, read `coordinator.log` and inspect the preflight receipt if present. An unknown Python process can block startup even when free memory is plentiful. In the final sampling window, `blocked_ranks` lists nodes that failed health checks and `process_ranks` identifies process conflicts. Check `shortfall_ranks` separately. Shrinking a microbatch cannot resolve a process conflict. Keep the failed attempt. Read the recorded role, confirm the process has exited or ask the owner what it does. A Python process reading from standard input can be doing real work. Wait for competing work to finish or follow the [reviewed read-only observer procedure](../manual/01-commands.md#reviewing-a-local-observer). Reissue `lulouchi prepare probe job-three.json --run-dir runs/three-retry-probe` after a transient problem if sync and env succeeded. Use the new probe path for all later comparisons. Repeat `prepare all` after changing data, code, interpreter or machines. Reprobe after a reboot or material resource change. Keep operator experiments separate. A partial selection cannot establish a topology comparison. If a progress report shows a real budget cutoff while links and memory were healthy, increase only the job's `probe.seconds` in a separate copy, up to 600. Repeat preparation and qualification and label the result an operator retry. A transport failure calls for route and worker checks instead.

### Separate BatchNorm and partition effects

Keep the original three 16-update fits. First compare their exact audits. Save the JSON even when this command returns 1. Check the exit code before moving on.

~~~sh
lulouchi inspect compare-audits runs/single-fit runs/pair-fit runs/three-fit --expect-samples 128 --expect-updates 16 > receipts/numerics-topologies.json
~~~

Exact equality is required for the same-layout repeat in step 6. Across different physical calls, BatchNorm uses local statistics. A difference at update 1 warrants investigation. First verify ordered augmented inputs and loss units. Then run these additional controls on A with the same prepared jobs. They use native MPS and the trusted tutorial only. Retain the original reports separately.

~~~sh
lulouchi train audit-layout job-single.json --run-dir runs/single-control > receipts/single-control.json
lulouchi train audit-layout job-pair.json --run-dir runs/pair-control > receipts/pair-control.json
lulouchi train audit-layout job-three.json --run-dir runs/three-control > receipts/three-control.json
lulouchi inspect compare-layouts runs/single-control runs/pair-control runs/three-control > receipts/layouts.json
~~~

With two Macs, omit the three-Mac command and path. Each diagnostic restarts the model and optimizer for each case. It compares one real distributed update with direct serial PyTorch calls on the coordinator using the same examples, cross-entropy, global denominator and SGD. It exercises the selected layout, a common 2+2+2+2 and a 2+2+2+1 tail at positions [121,128), first with training BN and then with running statistics frozen and affine gradients enabled. Frozen BN is a diagnostic only. Recompute on a fresh run if a machine or boot changes.

Require exact inputs, physical calls, units, discrete buffers and one update. For loss and each family of floating tensors (gradients, BN buffers, model parameters and optimizer state), both the L2 and maximum absolute errors must be at most `1e-6 + 1e-5 × corresponding reference norm`. These fixed FP32 checks allow rounding in reassociated sums while bounding both total and largest error. They are local to one update. The multi-run reader also checks identical serial states for matched calls on A. Review selected-minus-matched serial loss with each BN mode. If changing the layout alone changes serial loss, the effect exists without network transport. A controlled mismatch blocks acceptance. Inspect each run's `audit.json` and keep tolerances fixed. These controls do not prove equal trajectories or validation accuracy. A first-step exact mismatch remains a failed exact comparison even when all the controls pass. Check inputs and the global denominator before interpreting local BN or reduction order. Compare multiple seeds, learning curves and held-out metrics separately for convergence. See the [measured controls](../manual/rc2-build3-three-macs.md#numerical-scope).

### Measure the overhead before claiming speedup

~~~sh
lulouchi inspect compare runs/single-probe runs/pair-probe runs/three-probe --html receipts/topologies.html > receipts/topologies.json
lulouchi inspect compare-fit runs/single-fit runs/pair-fit runs/three-fit --expect-samples 128 --expect-updates 16 > receipts/short-fits.json
open receipts/topologies.html
~~~

The short-probe rule promotes a larger topology only if its lower observed rate beats the current winner's upper rate by more than 5%. Review training time and total fit time separately. These audited short runs only check setup. Cross-topology loss can change with local training BatchNorm, physical call boundaries, reductions and MPS kernels. A trajectory difference deserves investigation. Use the same ranks and calls for an exact recovery comparison.

## 5. Admit the MacBook and exercise trial rollback

This separate exercise starts with the qualified pair. W2 can be any supported third Mac. The candidate workload repeats the 128 images. It needs a fresh three-device probe of that workload as well as step 4's pair plan. Keep A and W1 online throughout.

~~~sh
lulouchi prepare all job-elastic-source.json --wheel "$WHEEL" --requirements "$LOCK" --run-dir runs/elastic-source-probe
lulouchi inspect probe --require-complete runs/elastic-source-probe --expect-nodes 3 > receipts/elastic-source.json
lulouchi prepare elastic
lulouchi pool set pool-elastic.json W2 off
lulouchi train elastic job-elastic.json --run-dir runs/elastic-join
~~~

Here `off` excludes **W2 from membership**. It does not change cache policy. In a second Terminal on A, activate the venv, change to the same case directory and inspect the running job. Wait for `waiting` before offering W2.

~~~sh
export LAB="$HOME/workspace/lulouchi-081"
source "$LAB/.venv/bin/activate"
export PYTORCH_ENABLE_MPS_FALLBACK=0
cd "$LAB/demo"
lulouchi inspect preflight runs/elastic-join --expect-nodes 2
lulouchi inspect elastic runs/elastic-join
~~~

Wait for startup and the `waiting` event before offering W2. The initial preflight covers A and W1 only. Expect two there even when the separate source qualification involved three. Confirm W2 via `probing`, `probe_ready` and the actual trial in `inspect elastic`. A trial or a performance reversal alone leaves admission, removal and readmission open. When the pair is waiting, run this in the second terminal on A.

~~~sh
lulouchi pool set pool-elastic.json W2 auto
~~~

Watch for `probing`, `probe_ready` and `trial`. The candidate must earn admission. Record `admitted`, `reverted` or `skipped`, gain, noise and the next sample. After admission, while enough steps remain, issue `lulouchi pool set pool-elastic.json W2 off`. Observe the return to the pair at an update boundary. Use `lulouchi pool set pool-elastic.json W2 auto` again to offer re-entry. An offer does not prove re-entry. If the run ends early, repeat with a fresh run directory. Keep the management and baseline training links connected.

~~~sh
lulouchi inspect elastic runs/elastic-join --expect-samples 768 --expect-updates 96 > receipts/elastic.json
~~~

Read `membership` in the elastic receipt. Require explicit admission, subsequent removal and a later admission for a return claim. A measured reversal and a retried lost candidate have separate flags. Keep any branch without the corresponding event unverified.

These are 768 sample visits. Count committed updates once. Successful trial updates stay committed even when throughput leads to rejection. A candidate transport failure before commitment may retry the same range. Verify the recorded phase, contributing rank counts and cursor. Operator removal does not prove transport fault recovery. If the candidate was refused, leave removal and readmission unverified.

### Archived three-Mac view

These views illustrate earlier runs. They provide no measurement of this wheel.

![Historical candidate trial](images/archive-trial.png)
![Historical admission decision](images/archive-admission.png)

## 6. Checkpoint recovery on a fixed topology

For the image workload, use the completed `three-fit` as a control. Keep the same job, dataset, interpreter, probe and topology. In a **new** run use `lulouchi train fit job-three.json --run-dir runs/three-repeat`. If a real interruption occurs after a durable checkpoint, wait for automatic retries to finish. If the coordinator exited, restore the original connections and run `lulouchi train fit job-three.json --run-dir runs/three-repeat --resume`. Never launch a second writer on the same directory. For a clean repeat, let the fit finish without interruption.

~~~sh
lulouchi inspect fixed runs/three-repeat --expect-nodes 3 --expect-samples 128 --expect-updates 16
lulouchi inspect compare-audits runs/three-fit runs/three-repeat --expect-samples 128 --expect-updates 16 > receipts/numerics.json
~~~

The comparison returns nonzero for missing data or mismatched audits. Inspect the first differing update for row inputs, calls, loss, gradients, BN buffers, parameters and optimizer. Check `recovery` for actual retries. A clean repeat verifies repeatability only. See [numerical diagnostics](../manual/two-mac-081.md#read-the-numerical-audit) before drawing conclusions about MPS.

For a **separate manual recovery** on A, start the first command below. Only for a planned interruption, press Control-C after a confirmed checkpoint. Wait for the writer to exit. Read the exit status immediately with `echo $?`. Build 4 reports 130, the private log and the most recent checksum-valid step and cursor it could find. If no verified generation exists, stop and investigate. Preserve the folder. Run the second command only after that check. The restore checks the original identity and state, discards volatile work and may replay it. Compare the full committed sequence against the uninterrupted control.

~~~sh
lulouchi train fit job-three.json --run-dir runs/three-manual
lulouchi train fit job-three.json --run-dir runs/three-manual --resume
lulouchi inspect fixed runs/three-manual --expect-nodes 3 --expect-samples 128 --expect-updates 16 > receipts/three-manual.json
lulouchi inspect compare-audits runs/three-fit runs/three-manual --expect-samples 128 --expect-updates 16 > receipts/numerics-manual.json
~~~

For an authorized link drill only, use a separate disposable repeat. Keep the management shell independent. After a durable checkpoint, identify the specific training SSH child by its PID, parent coordinator PID, worker command and dedicated connection. If identification is ambiguous or the connection is shared, skip the drill. Interrupt only that child. Keep networking, management connections and unrelated processes intact. Require a recorded link retry or explicit resume, a contiguous ledger and matching per-update audits against the uninterrupted control. An ordinary repeat provides no fault evidence.

For a controlled pause without cutting a link, use the separate adaptive fixture. It reads the worker interpreters prepared for `job-three.json`. In Terminal A run the following.

~~~sh
lulouchi prepare recovery --topology three
lulouchi train preflight pool-recovery-three.json --output receipts/recovery-preflight.json
lulouchi inspect preflight receipts/recovery-preflight.json --expect-nodes 3
lulouchi train adaptive job-recovery-three.json --run-dir runs/recovery
~~~

In the second terminal in the same directory, request a pause while training is active. Prepare the pause command before launching the job. On fast hardware, the fixture may finish within seconds. You can send the pause as soon as the session is active, before reading status.

~~~sh
lulouchi train adaptive job-recovery-three.json --run-dir runs/recovery --status
lulouchi train adaptive job-recovery-three.json --run-dir runs/recovery --pause
lulouchi train adaptive job-recovery-three.json --run-dir runs/recovery --status
~~~

Wait for `paused` and for the first command to exit. Resume from the same directory in Terminal A. If you see `No active trainer owns this run` followed by `complete`, the request arrived too late. Start another run in a fresh directory. A valid exercise has a `paused` event, an intermediate cursor and an inactive writer before resume.

~~~sh
lulouchi train adaptive job-recovery-three.json --run-dir runs/recovery
lulouchi inspect adaptive runs/recovery --expect-samples 960 --expect-updates 80 > receipts/recovery.json
~~~

Check the event, durable position, effective batch 12 and retained checkpoint hashes. Each digest validates its own file. Re-qualification after a pause can change timing, batch decisions and checkpoint metadata. A valid ledger alone cannot establish equal optimizer tensors across separate runs. This fixture has its own memory controls. Its standalone preflight uses auto. The adaptive command has no purge option. A pause does not establish a crash or pressure fallback result.

## 7. Record and capture the whole run

In another Terminal activate the same venv and change to `"$LAB/demo"` as in step 5. For a live resource view, wait for environment preparation, then run `lulouchi monitor job-three.json --database receipts/resources.sqlite3`. To observe a probe from its start, split `prepare all` into `prepare sync`, `prepare env` and `prepare probe` as in [Chapter 7](../manual/07-three-macs.md#run-a-fixed-three-mac-full-epoch). For training open `lulouchi train monitor --run-dir runs/three-fit --mode auto` once the directory exists. Stop just the foreground monitor with Control-C. Read its stored resources with `lulouchi inspect resources receipts/resources.sqlite3`. The training view also supports `--mode replay` after completion.

For a complete history use the job database. The default is the last 12 samples. `--limit N` selects the last N inside the requested window. Supply a timezone for inclusive `--since` and exclusive `--until`. Replace the example timestamps with your run's UTC bounds.

~~~sh
lulouchi inspect resources runs/three-fit/resources.sqlite3 --all > receipts/three-resources.json
lulouchi inspect resources runs/three-fit/resources.sqlite3 --all --since 2026-01-01T12:00:00Z --until 2026-01-01T13:00:00Z > receipts/three-window.json
~~~

A pending node has no first sample yet. A sampling error or an offline stream requires follow-up. An older sample with no evidence may show unknown. Confirm link failures in the training ledger. `physical_free_bytes` counts real free pages. The legacy `memory_available` includes inactive pages. Missing counters are not zero. Check `bandwidth_status` and missing intervals in epoch exports. DRAM residency is a fraction, never a byte rate. Control-C in the monitor terminal stops that display only. A `pending` startup or an `offline` sample during shutdown cannot by itself confirm lost training work.

For production-scale timing, continue with [the 500,000-image epoch](../manual/07-three-macs.md#run-a-fixed-three-mac-full-epoch). Preserve commands, return codes, commit, wheel and input checksums, node order, all preflights, probe decisions, timing, audits and checkpoints privately. Keep automatic decisions separate from manual changes. Never publish raw logs, host identifiers, credentials, paths, data or weights.

## Use an existing PyTorch loop

For the smallest native example, start from step 3's wheel-equipped `pool.toml` on A. Only the generated training program and model are application code. The training script keeps a normal optimizer, loss and update. If a reviewed observer is running, use the [exact mapping](../manual/01-commands.md#reviewing-a-local-observer) with `--observers` on standalone preflights here and in step 6. Use the same pattern with your own entry point and [`parallelize`](../manual/01-code.md). Verify the two workers and the local replica in the status output.

~~~sh
cd "$LAB"
lulouchi train init native
cd native
lulouchi train preflight ../pool.toml --output native-preflight.json
lulouchi train status ../pool.toml
lulouchi train run --run-dir runs/native ../pool.toml train.py
lulouchi train monitor --run-dir runs/native --mode replay
~~~

Use `../pool.toml` throughout. The starter's own `pool.toml` initially selects only the coordinator. Check for three recorded updates. This route keeps the user's loop. Prepared dataset probes and automatic checkpoint recovery apply to the prepared workflows above.

## What this walkthrough tests about the framework

| Question | Evidence |
| --- | --- |
| Did all three Macs contribute? | Three native MPS reports, ordered positive rank counts, physical calls and return times in committed steps |
| Was the system cache request eligible? | Per-node `disk_cache` decision, attempts and measured change in each preflight |
| Was work balanced? | Full gradient arrivals and wait alongside throughput, MPS memory, traffic and compute |
| Did a candidate help? | Baseline and trial rates, admission decision, observed membership and next committed sample |
| Did recovery preserve an update? | Durable generation, continuous committed intervals, matching same-layout audit and actual recovery event |
| What remains unknown? | Unobserved pressure, transport failure, re-entry, missing counters or any incomplete comparison |
