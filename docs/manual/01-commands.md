# 1. Install, configure and operate Lulouchi

**For three Macs, follow the [wheel-only walkthrough](../three-mac-acceptance/README.md) in order.** It includes the install, route checks, job creation, qualification, training, monitoring and receipts. The source sections below are optional for that path.

Install **0.8.1 Build 2** on each Mac. [Download and verify the release](#download-and-verify-the-release) before setup.

## Before installing on each Mac

Keep jobs, checkpoints, virtual environments and datasets on local storage. Use `~/workspace/lulouchi-081-lab` for the lab. If you omit `prepare.workspace` or the example's `--workspace`, the managed data and environments go in `~/workspace/lulouchi/objects`. The coordinator expands this to an absolute path. Set an explicit local directory writable at the same absolute path across all Macs when home directories differ. A directory shared by name here is a separate local copy on each Mac.

1. Check folder locations before a long job. Keep the job outside Desktop, Documents, iCloud Drive and third-party sync folders. If necessary, pause transfers in the provider yourself. On each Mac, open System Settings → your name → iCloud → Drive. Review [Desktop & Documents Folders](https://support.apple.com/en-us/109344). Turning off this switch leaves existing files in iCloud Drive and creates new local folders. Check local copies and job paths first. [Keep Downloaded](https://support.apple.com/en-gb/guide/mac-help/mchl1a02d711/27/mac/27) makes a file available locally while sync continues. Avoid moving or deleting synchronized originals.
2. If Spotlight competes with training, open System Settings → Spotlight → Search Privacy and consider adding only the job cache. Excluded files disappear from search. Remove the entry later if desired. [Apple's Spotlight instructions](https://support.apple.com/en-ng/guide/mac-help/mchl1bb43b84/mac).
3. After installing the wheel, check the specific input directories on each Mac. The commands below leave system preferences and services unchanged.

~~~sh
lulouchi prepare workspace "$LAB"
lulouchi prepare workspace "$INAT_TRAIN" --scan  # after setting INAT_TRAIN
~~~

The default is a location hint. A path cannot establish whether an account is syncing. The optional scan visits metadata, skips symlinks and stops at dataless directories. It reports lower bounds on placeholder counts and logical file bytes. A detected placeholder returns an error. Check skipped targets separately. To create a new empty directory explicitly use `lulouchi prepare workspace --create-local "$HOME/workspace/my-case"`. The command refuses an existing destination and never migrates files.

Ordinary local job receipts stay in `.lulouchi/<job>` beside the config. With a config in a known sync location, the framework warns and defaults to `~/workspace/lulouchi/.jobs/<id>` for receipts, default probes and monitor data. Reprepare in a local directory if necessary. Explicit job and output paths remain your responsibility. The iNaturalist generator checks its working directory before creating files.

## What the framework does

For an existing project, the [code integration guide](01-code.md) traces the Python wrapper, prepared workload adapter, gradient exchange and update boundary. The [examples index](../../examples/README.md) links each runnable case to the original model source.

Lulouchi runs on Apple silicon with native Python, PyTorch and MPS. The coordinator starts workers in their own virtual environments over OpenSSH. Gradients travel over dedicated SSH streams. A local Python process serves the monitoring pages.

Once installed and supplied with local data, the Macs can run the training job on their own. You do not need an AI service, external scheduler or another distributed training framework.

| Task | Command | What is written or changed |
|---|---|---|
| Verify the interpreter and the GPU | `lulouchi train doctor` | Python, PyTorch and a real MPS calculation |
| Check native MPS on each idle Mac | `python -I -B -m lulouchi.misc.mps_native` | [Single-device checks and local workarounds](../../lulouchi/misc/mps-native.md#check-each-mac-independently) |
| Verify gradient replay on two idle Macs | `python -I -B -m lulouchi.misc.replay_check --host "$WORKER" --python "$REMOTE_PY"` | [Compare retained and replayed graphs against single-Mac MPS](10-pair-check.md#check-gradient-replay) |
| Build jobs from a pool | `lulouchi prepare init demo --pool pool.toml --images "$INAT_TRAIN"` | Matched prefix, workload, job files and receipts directory |
| Inspect a prepared job | `lulouchi inspect preflight runs/three-probe --expect-nodes 3` | Per-Mac memory, MPS canary and guarded cache decisions |
| Isolate numerical changes | `lulouchi train audit-layout job-pair.json --run-dir runs/pair-control` | Use the qualified audited prefix and [compare the controls](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) |
| Read the full resource window | `lulouchi inspect resources runs/pair-fit/resources.sqlite3 --all` | Unavailable counters remain missing |
| Check a completed fit | `lulouchi inspect fixed runs/three-fit --expect-nodes 3 --expect-samples 128 --expect-updates 16` | Committed ranges, per-rank calls and final checkpoint verification |
| Create a small training project | `lulouchi train init first-run` | A model, a pool config and a normal Python training script |
| Check the selected pool | `lulouchi train status pool.toml` | A receipt listing the actual participants |
| Run an existing script | `lulouchi train run --run-dir runs/first pool.toml train.py` | Session and metrics if the script calls `record_step` |
| Stage a prepared case | `lulouchi prepare sync job.json` | Verified code and dataset copies in the local workspaces |
| Install matched prepared environments | `lulouchi prepare env job.json --wheel "$WHEEL" --requirements "$LOCK"` | Environment identity and interpreter per worker |
| Measure starting allocations | `lulouchi prepare probe job.json --run-dir runs/probe` | Measured paired layouts or independent calibration with throughput and complete gradient waits. [Selection policy](acceptance.md#qualify-the-full-epoch-layout) |
| Train from the selected allocation | `lulouchi train fit job.json --run-dir runs/fit` | Committed updates, resources and the final checkpoint |
| Use checkpointed physical-batch adjustment | `lulouchi train adaptive adaptive.json --run-dir runs/adaptive` | Verified checkpoints, sample ledger and recovery events |
| Start with two prepared ranks and offer the MacBook | `lulouchi train elastic job-elastic.json --run-dir runs/elastic` | Probe, trial, acceptance, removal and fallback records |
| Verify distributed work offline | `python -m lulouchi.misc.contribution runs/fit` | [Read actual calls, replies and waits](../../lulouchi/misc/selection.md#audit-a-run-offline) |
| View a recorded run | `lulouchi train monitor --run-dir runs/fit --mode replay` | Local browser views for the archived data |

An effective batch is the sample set used by one optimizer update. Each node's shard is its share of that set. A physical microbatch is the number of samples actually presented to that node in one forward and backward pass. Several microbatches can contribute to the same update. Keep the same effective batch and sample sequence across a performance comparison. Use the probe to choose physical sizes for the specific workload and devices.

## Repeat a sync

Use a local, trusted, read-only dataset while preparing a run. The first `lulouchi prepare sync job.json` reads the whole source, checks each new transfer and writes a content digest. A workspace created before Build 3 has no per-file cache. Its first new sync also reads the data once. If the job, code and data are unchanged and an existing matching sync receipt is still valid, run `prepare env` for the new wheel and repeat `prepare probe` directly. Neither command rescans the images.

New projects and changed worker sets need their own `prepare sync`. Reuse the same absolute workspace and dataset root. Each Mac rechecks the tree, including names, links and file attributes. The local `.verification` cache saves payload reads for unchanged files with matching device, inode, mode, size, modification and change times. New or changed files are hashed. Code and freshly transferred replicas are always verified in full. A modified published copy fails verification. Use a clean workspace for a damaged copy. Avoid changing a tree during a scan.

Use `lulouchi prepare sync job.json --verify-content` for an independent full byte check, after moving data between trust domains, or on a filesystem with unreliable metadata. The flag also works on `prepare all`. Progress goes to stderr. Inspect `.lulouchi/job/sync.json` under `verification.dataset` for files, bytes, hashed and reused counts on the source and each node. Keep receipts, paths and process IDs private.

The revised command prints file and byte counts during hashing. During a blocking copy or environment setup it prints a waiting message to stderr every 15 seconds with elapsed time. This message means the call has not returned. It cannot confirm that bytes are moving or that SSH is healthy. Avoid launching another copy to the same directory. Check the command exit status and the verified receipt before continuing. A failed transfer leaves the previous receipt in place. An old receipt alone cannot confirm that the new command succeeded.

## Reviewing a local observer

When a Python process blocks preflight, first identify its owner, function and resource use. Leave unrelated applications running. A bare interpreter seen in just one interior sample can trigger one fresh sampling window. Persistent processes require review. Only register a known passive observer after checking its script and the entire command. Keep this file private because it contains local paths and arguments.

~~~json
{
  "local": [{
    "command": "/absolute/venv/bin/python /absolute/viewer.py --read-only",
    "script": "/absolute/viewer.py",
    "sha256": "<64 lowercase hexadecimal digits from shasum -a 256>"
  }]
}
~~~

Save this mapping as `observers.json`. Run `lulouchi train preflight pair.toml --observers observers.json --output reviewed.json`. For a new case pass `--observers /absolute/observers.json` to `prepare init`. It applies only reviewed entries for participating nodes. For an existing prepared job put the same mapping under `training.preflight.observer_commands` before sync. Use the worker's configured name for a remote observer. Recheck it after changing coordinators. A different command or changed script must be reviewed again. Do not add a generic interpreter, a training process or a command containing secrets. Keep `require_quiet` enabled for this check.


## Before an unattended run

Check the configured route, readable data and prepared Python on every Mac. Start the monitor with the same job file after `prepare env` so its MPS check runs in that environment. A system Python without Torch cannot substitute for the prepared interpreter. Keep the laptop ventilated. Wait for other compute jobs to finish.

`lulouchi train preflight pool.json --output preflight.json` takes three samples four seconds apart by default. Normal memory pressure, unchanged swap counters, requested headroom and over 20% real free remain required. Serious or critical thermal pressure stops the check. Build 3 jobs created with `prepare init` keep the quiet check enabled. Legacy examples that explicitly set `require_quiet=false` can record unrelated processes without blocking on that check. An unidentified bare interpreter in one interior sample can trigger one fresh whole-pool window. A persistent process conflict or changed swap counter still blocks a quiet run.

The default check observes aggregate CPU. Above 60% it waits briefly and repeats the full check once. Sustained load above 60% in the repeat window prints a list of persistent CPU consumers when available. Process percentages refer to one CPU core. Defer the run if the sustained load would bias an acceptance result. CPU and GPU utilization alone never block training. The historical `--verify-idle` switch adds the old diagnostics for comparing records. The old 15% CPU and 10% GPU thresholds only appear in those diagnostics. The thermal and memory checks still apply.

Use a local directory such as `$HOME/workspace/lulouchi-081-lab` on each Mac. Keep the dataset, virtual environments and working directories outside Desktop, Documents and iCloud Drive. A dataless placeholder stops preparation before its contents are read. Download the files deliberately before repeating sync. [Apple on iCloud Drive](https://support.apple.com/en-us/109344). For persistent indexing, use System Settings → Spotlight → Search Privacy to exclude the local job cache if appropriate. This changes which files appear in search. [Apple on Spotlight exclusions](https://support.apple.com/en-ng/guide/mac-help/mchl1bb43b84/mac). Lulouchi leaves these settings and other processes alone.

## macOS memory and cache controls

**How much memory is available?** Lulouchi checks each Mac separately. If macOS reports 30 GiB free and 20 GiB inactive, the job starts its calculation with 30 GiB. Some inactive pages still hold data that another app may use. Speculative pages can hold data that macOS read ahead. Either may become free later. Lulouchi waits for a new measurement before using that space.

Every Mac must keep **more than 20%** of physical memory free. Your job may ask for more. For example, a 60% occupancy ceiling requires a 40% reserve before the probe can grow. A successful health check alone cannot qualify that workload.

**What happens with the default setting?** Each Mac runs a small MPS check and releases that process’s unused MPS cache. The default `--purge auto` can also request a system disk cache reset once during preflight. Other apps may slow down while their caches refill. It never runs inside an optimizer update.

A Mac qualifies for that request only when all of these checks pass.

- The last two free readings are at or below the requested reserve. The reserve is the higher of the explicit free requirement and the space left by the occupancy ceiling. Without a ceiling, the latter defaults to 25%.
- Real free memory stays above 20%, pressure is normal, swap is stable and there is no unrecognized Python process.
- Inactive pages and file-backed pages each cover at least 1 GiB or 1% of capacity, whichever is larger. These counts can overlap. They are never added together.

The system may deny `/usr/sbin/purge`. Lulouchi does not request elevated privileges. The command cannot release live tensors or guarantee that a specific page will become free. The next reading decides whether the job can start. A second check of the pool does not issue another cache request.

**How do I check the result?** Leave the default in place for the walkthrough. Run `lulouchi inspect preflight RUN_DIR` for each probe and fit. For a standalone check, pass the JSON path. A blocked job returns a nonzero status. In `preflight.json`, look for `nodes`, `disk_cache` and, if a second window was needed, `previous_window`. A skip is normal when enough memory is already free. If capacity is still short, wait or qualify the affected Mac with a smaller limit in a new run directory.

To leave the system disk cache alone, pass `--purge off` to `train preflight`, `prepare probe`, `prepare all`, `train fit` (including resume) or `train elastic`. Repeat it for each invocation, or set `training.preflight.purge` to `"off"` in the prepared job before generating the session. Command-line options take precedence. Native Python pools run this preflight only with `training.preflight.enabled = true`. The independent adaptive runner has its own policy.

During training the job can synchronize MPS, release unused allocator memory and collect unreferenced Python objects when a physical memory target is crossed. Check `mps_cleanup` for before and after values. Release your own consumed prefetch entries. See `man 8 purge` and `man 1 vm_stat` on macOS for the system counters and command.

Jobs created by `prepare init` select `training.mps_cleanup = "pressure"`. With their 60% occupancy target, the replica can release its own unused cache on approach at 57% before a physical call. That early action rearms below 55%. Exceeding the target triggers a separate release and recheck. This job-local path works independently of the preflight disk policy. See [memory guards](08-recovery.md#prepared-mps-memory-guards-since-build-3).

A probe that lacks reserve rechecks the whole pool once. Only the final window controls this early refusal. Review the earlier cache outcome too. The same rule does not turn the 60% probe ceiling into a fit stop. For this profile the fit warning line is 65%. Never count inactive or speculative pages as free. A local allocator release may lower driver bytes while unrelated allocations consume free pages. See [what the receipt measures](08-recovery.md#read-a-cleanup-receipt).

Use `Pages free` from `vm_stat`. For Mach counters subtract speculative pages from `free_count` once, as documented by [Apple's VM statistics definitions](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h). The dashboard lists active, inactive, speculative, compressed, wired, purgeable and file-backed values. These are overlapping views. MPS tensors, driver allocations and process footprint overlap too. [Activity Monitor](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac) also accounts for pressure, cache, wired pages and swap activity. Never infer spare capacity from an active percentage.

One observed setup used [asitop](https://github.com/tlkh/asitop/blob/main/asitop/utils.py) 0.0.24 with [psutil 5.9.6](https://github.com/giampaolo/psutil/blob/release-5.9.6/psutil/_psosx.py). Its displayed used value subtracts available memory. That version computes available as inactive plus Mach free before removing speculative pages from the separate free field. At the same instant, total minus real free therefore exceeds the displayed used value by inactive plus speculative bytes, before rounding. Other versions may calculate this differently. This gap alone cannot establish a leak or reclaimable capacity.

## Heat and ventilation under sustained MPS load

High-load MPS probes and long GPU training runs can generate considerable heat, especially on a MacBook. Use a firm, stable surface with good airflow. Keep vents clear and keep the laptop off bedding, cushions and other soft surfaces. Keep liquids, moisture and anything that can create condensation away from the enclosure and vents. Apple specifies an ambient operating range of **10–35 °C (50–95 °F)** for Mac laptops. The specifications for the M2 Max MacBook Pro and the M2 Ultra Mac Studio give the same range. This is the temperature of the air around the computer. Check the operating requirements for your exact model. [Apple laptop temperature and ventilation guidance](https://support.apple.com/en-us/102336) · [MacBook Pro specifications](https://support.apple.com/en-gb/111838) · [Mac Studio specifications](https://support.apple.com/en-ie/111835) · [Mac Studio safety guide](https://support.apple.com/en-nz/guide/mac-studio/apd9b8f7aa11/mac)

Check each node before a high-load probe and watch its internal GPU and CPU sensor trends during the fit. Apple advises reducing CPU and GPU work at macOS thermal state `serious` and minimizing activity at `critical` so the device can cool. Stop the fit from its terminal if thermal pressure reaches these levels or macOS issues a temperature warning. Check airflow and room temperature before resuming from a verified checkpoint. [Apple thermal states](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum) · [Checkpoint and thermal recovery](08-recovery.md)

### Interpret preflight and probe output

Inspect each rank's minimum free margin above the probe reserve. A negative value means the target was exceeded during sampling. Check the final minimum after any second window. `headroom` describes the disk cache decision. `ready` covers the sampled preflight. Neither proves the next model fits. During setup the model plus gradient estimate excludes activations, loaders, optimizer and caches. Unified memory can overlap. Only a complete measured plan qualifies a job. See the [retry procedure](../three-mac-acceptance/README.md#4-measure-the-sample-distribution-and-choose-a-topology).

## Download and verify the release

Use the three named assets on the [0.8.1 Public Preview release page](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1). You can download them in your browser or run these commands on each Mac. No GitHub account is required.

~~~sh
umask 077
export BUNDLE="$HOME/workspace/0.8.1"
mkdir -p "$HOME/workspace"
mkdir "$BUNDLE" || exit 1
base=https://github.com/bluesbeyond/lulouchi-preview/releases/download/v0.8.1
for file in lulouchi-0.8.1-2-py3-none-any.whl lulouchi-0.8.1-source.tar.gz SHA256SUMS
do
  curl -fL "$base/$file" -o "$BUNDLE/$file" || exit 1
done
~~~

If you downloaded the three files yourself, set `BUNDLE` to their directory (for example, `export BUNDLE="$HOME/Downloads"`). Use a new folder if the example path is already in use. GitHub also generates two generic source downloads. The commands below verify the wheel and the specifically named source archive. Training never needs a separate skill download.

~~~sh
shasum -a 256 "$BUNDLE/SHA256SUMS"
(cd "$BUNDLE" && for asset in lulouchi-0.8.1-2-py3-none-any.whl lulouchi-0.8.1-source.tar.gz; do
  awk -v f="$asset" '$2 == f {print}' SHA256SUMS | shasum -a 256 -c - || exit 1
done) || exit 1
tar -xzOf "$BUNDLE/lulouchi-0.8.1-source.tar.gz" lulouchi-0.8.1/RELEASE_COMMIT
~~~

Compare the first hash and the final commit with the release notes. Both files must report `OK`. Stop on a mismatch. Use the same verified wheel on every Mac.

For the [three-Mac exercise](../three-mac-acceptance/README.md#2-install-and-check-mps), return to its installation section. For the starter, [create your lab](#create-a-lab-and-obtain-the-release-source) first. Use the [supplied wheel](#use-the-supplied-wheel) and [install and verify](#install-and-verify). Extract the archive only if you need the source examples.

## Create a lab and obtain the release source

Use a new directory on each Mac. Keep the same local path for the wheelhouse and the prepared object directory. Change the suffix if the lab already exists. Set RELEASE_DOWNLOADS to the local directory containing the wheel, the source archive and the supplied checksum file.

~~~sh
umask 077
export LAB="$HOME/workspace/lulouchi-081-lab"
export RELEASE_DOWNLOADS="$BUNDLE"
mkdir -p "$HOME/workspace"
mkdir "$LAB" && cd "$LAB" || exit 1
mkdir receipts
export PYTORCH_ENABLE_MPS_FALLBACK=0
(cd "$RELEASE_DOWNLOADS" && for asset in lulouchi-0.8.1-2-py3-none-any.whl lulouchi-0.8.1-source.tar.gz; do
  awk -v f="$asset" '$2 == f {print}' SHA256SUMS | shasum -a 256 -c - || exit 1
done) || exit 1
~~~

### Git clone

For an optional source checkout, use the public preview repository at tag `v0.8.1` and check the exact revision against `RELEASE_COMMIT` in the verified source archive. Set `SOURCE` to the checkout or use [the source archive](#source-archive). For training with the supplied package, go straight to [the wheel](#use-the-supplied-wheel).

## Build the release wheel

This step is optional. To use the [supplied wheel](#use-the-supplied-wheel), skip the local build.

~~~sh
test -f "$SOURCE/lulouchi/misc/sharding.py" || exit 1
python3.11 -m pip wheel --no-deps --no-cache-dir "$SOURCE" -w "$LAB/dist" || exit 1
export WHEEL="$LAB/dist/lulouchi-0.8.1-2-py3-none-any.whl"
shasum -a 256 "$WHEEL" > "$LAB/receipts/wheel.sha256" || exit 1
~~~

Continue to [install and verify](#install-and-verify) for the tutorial environment or [set up a pair](10-pair-check.md#one-setup-command) using the same wheel. Use fresh environments to avoid importing another version.

### Source archive

When entering this section directly from a prepared exercise, use its fresh directory as `LAB` and run `mkdir -p "$LAB/receipts"` first. Obtain `lulouchi-0.8.1-source.tar.gz` and `SHA256SUMS` from the verified download directory. Set `RELEASE_DOWNLOADS` to their directory. Stop if the checksum check fails.

~~~sh
export RELEASE_DOWNLOADS="${RELEASE_DOWNLOADS:-$HOME/Downloads}"
archive="lulouchi-0.8.1-source.tar.gz"
(
  cd "$RELEASE_DOWNLOADS" &&
  awk -v asset="$archive" '$2 == asset {print; found=1} END {exit !found}' SHA256SUMS |
    shasum -a 256 -c -
) &&
tar -xzf "$RELEASE_DOWNLOADS/$archive" -C "$LAB" &&
export SOURCE="$LAB/lulouchi-0.8.1" &&
grep -Eq '^[a-f0-9]{40}$' "$SOURCE/RELEASE_COMMIT" &&
cp "$SOURCE/RELEASE_COMMIT" "$LAB/receipts/source-commit.txt" || exit 1
~~~

The checksum-verified archive carries the Git commit in `RELEASE_COMMIT`. Keep the recorded commit with your run.

### Use the supplied wheel

Obtain `lulouchi-0.8.1-2-py3-none-any.whl` and `SHA256SUMS` from the same package directory. The installation block uses the verified wheel when `WHEEL` is set. Skip this section only when building your own wheel from the verified 0.8.1 source.

~~~sh
export RELEASE_DOWNLOADS="${RELEASE_DOWNLOADS:-$HOME/Downloads}"
asset="lulouchi-0.8.1-2-py3-none-any.whl"
(
  cd "$RELEASE_DOWNLOADS" &&
  awk -v f="$asset" '$2 == f {print; found=1} END {exit !found}' SHA256SUMS |
    shasum -a 256 -c -
) || exit 1
export WHEEL="$RELEASE_DOWNLOADS/$asset"
mkdir -p "$LAB/receipts" && shasum -a 256 "$WHEEL" > "$LAB/receipts/wheel.sha256" || exit 1
~~~

Stop on a missing hash or mismatch. Retain the verified wheel for every participating Mac.


## Install and verify

~~~sh
# Use the installed absolute path if python3.11 is absent from PATH.
export BASE_PY="${BASE_PY:-$(command -v python3.11)}"
test -x "$BASE_PY" && "$BASE_PY" --version || exit 1
"$BASE_PY" -m venv "$LAB/.venv"
source "$LAB/.venv/bin/activate"
test -f "$WHEEL" || exit 1
# For a complete offline mirror set PIP_NO_INDEX=1 and PIP_FIND_LINKS="$LAB/wheelhouse" first.
python -m pip install "$WHEEL" torch==2.7.1 torchvision==0.22.1 cloudpickle==3.1.2 numpy==2.2.6 pillow==11.3.0
python -m pip check
export LOCK="$LAB/requirements.lock"
python -m pip freeze --exclude lulouchi > "$LOCK"
shasum -a 256 "$WHEEL" > "$LAB/receipts/wheel.sha256"
lulouchi --version
lulouchi prepare init --help
lulouchi inspect --help
lulouchi train doctor
~~~

The version check should print `lulouchi 0.8.1 (Build 2)`. A fresh environment avoids reusing an earlier build with the same version. Verify that `pip check` reports no broken requirements and that `train doctor` completes the MPS calculation. A successful CPU import alone does not establish MPS readiness. To set up an offline worker, put a wheelhouse with the exact locked dependencies at the same absolute location on each Mac and pass `--wheelhouse /your/path` to `prepare env`.

The screenshot illustrates an earlier release. Check the version printed by your own interpreter.

![Clean installation and MPS receipts in a terminal](images/01-install.png)

## Run on one Mac

If you already have a 0.7 project, activate the new environment and use your existing project directory. Skip `train init` and choose a fresh run directory. For a fresh project, run the following commands.

~~~sh
cd "$LAB"
lulouchi train init first-run
cd first-run
lulouchi train status pool.toml
mkdir -p receipts
set -o pipefail
lulouchi train run --run-dir runs/single pool.toml train.py 2>&1 | tee receipts/single.log
lulouchi train monitor --run-dir runs/single --mode replay
~~~

The starter prints three updates with one active MPS node. In the browser use [the training page](http://127.0.0.1:8794/training) and [the resource replay](http://127.0.0.1:8794/resources). Stop the viewer with Control-C. Closing the browser has no effect on training. Use `--mode live` for an active recorded run and `--mode auto` for the live-to-replay transition. The archive stays in the run directory.

To run a real workload from your own project, use its model as the factory for a prepared job. Declare the sample and loss contract. Preserve the original forward, targets, loss denominators and optimizer. If your Python script owns the full loop, use `train run` and record updates with `record_step`; select the managed `train adaptive` entry when you want the framework to own checkpoint/retry and physical-batch decisions.

## Pair a worker and check the route

In System Settings → General → Sharing on the worker, enable Remote Login for the training account. Verify the worker's SSH fingerprint in its own terminal using `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. From the coordinator, use the verified account and add your public key through your usual SSH pairing process. Give each worker a stable alias in your SSH config. Use `BatchMode` to detect a route or authentication problem before training. [SSH on macOS](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac) · [Thunderbolt networking](https://support.apple.com/guide/mac-help/connect-two-mac-computers-ip-thunderbolt-mchld53dd2f5/mac)

~~~sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes training-worker   'uname -m; command -v python3.11'
/sbin/route -n get WORKER_IP
~~~

Substitute the literal bridge address for `WORKER_IP`. For link-local IPv6, use `/sbin/route -n get -inet6 'fe80::2%bridge0'` with the worker's actual address and the coordinator's interface. In shell arguments and prepared-job JSON, write the scope with one percent sign. OpenSSH configuration can use an escaped `%%` inside `HostName`. For a prepared job use a literal worker IP (optionally prefixed with the SSH user and @), a literal coordinator IP in `bind_address` and the absolute worker Python path printed above. SSH aliases work for native pools and the pair checker. For plain `train run`, install the locked PyTorch and Lulouchi wheel on the worker and substitute the absolute worker environment interpreter in `pool.toml`. Start with this config pattern and preserve your single-node copy.

~~~toml
[model]
file = "model.py"
factory = "build_model"

[cluster]
workers = [{name = "Worker", host = "training-worker", python = "/absolute/venv/bin/python"}]
~~~

For the starter, changing only the existing `workers` line is enough. Leave the model, loader, loss and optimizer in place. From the same project directory, verify two nodes and use a new run directory.

~~~sh
lulouchi train status pool.toml
lulouchi train run --run-dir runs/pair pool.toml train.py
~~~

The 0.7.0rc4 starter ran unchanged with the earlier **0.8.0rc1 Build 4** wheel on one and two Macs using PyTorch 2.12.0. Each update used 17 inputs. Both runs printed losses of 1.146004, 1.084124 and 1.028566. The original tutorial environment with Python 3.11.9 and PyTorch 2.7.1 also passed the single-Mac check. These historical results are separate from the [0.8.1 checks](preview-081.md). Recheck workload-specific data, checkpoints and capacity with the [prepared workflow](02-inaturalist.md).

## Inspect or pause a run

~~~sh
lulouchi train adaptive adaptive.json --run-dir runs/adaptive --status
lulouchi train adaptive adaptive.json --run-dir runs/adaptive --pause
lulouchi train adaptive adaptive.json --run-dir runs/adaptive
lulouchi train monitor --run-dir runs/adaptive --mode replay
~~~

The pause waits for a completed update and checkpoint. Run the original command with the same configuration and directory to resume. For a new experiment, start in a new run directory. A typical layout is shown below.

~~~text
lulouchi-lab/
  source/              Git checkout
  .venv/               local interpreter and tools
  dist/                release wheel
  requirements.lock    matched dependency versions
  receipts/            Git commit and wheel digest
  first-run/           model, pool and Python script
    runs/single/       training.sqlite3 and resources.sqlite3
~~~

Save raw logs, dataset/weight checksums and checkpoints locally. When sharing a screenshot, hide account names, absolute account-directory paths, addresses and credentials. A terminal with a neutral prompt such as `PROMPT='lab $ '; RPROMPT=''` is convenient. Live collection samples the system. A replay can also show per-step measurements from a case such as wall time and MPS memory. Missing measurements remain empty.

## Qualify backend numerics with `misc`

Run the [native MPS checker](../../lulouchi/misc/mps-native.md#check-each-mac-independently) in a fresh process on each idle Mac, using that Mac's training interpreter. Keep one report per device and build. Exit 1 identifies a discrepancy even if its local workaround passed. Exit 2 or a missing report leaves the check unresolved. Review the affected operator and its input gradients before selecting a physical size. For a deterministic native encoder, the [two-Mac replay check](10-pair-check.md#check-gradient-replay) separately verifies the global objective and optimizer state.

For a prepared job, enable only the compatibility checks relevant to your workload. Run `lulouchi prepare env` from the coordinator to check every configured worker. A segmentation workload can use the following TOML setting.

~~~toml
[misc]
checks = ["mps_mask_count"]
~~~

For JSON, use `"misc": {"checks": ["mps_mask_count"]}`. Replace the list entry with `mps_linear_rows` for long matrix-reduction workloads, or list both when a workload uses both. The results are recorded under each node's `misc` field in the prepared environment receipt. Review them again when changing the device, OS or runtime. Use the stored compatibility decision to qualify the real physical microbatch before timing.

| Check | What it finds | Workload response |
| --- | --- | --- |
| `mps_mask_count` | Some MPS integer counts disagree with the expected valid pixel count. Both tested Macs reported 16,909,312 for a mask with 16,909,311 valid pixels. | The segmentation adapter counts the CPU mask exactly, compares it to the registered denominator before the optimizer step, and stops that update on mismatch. |
| `mps_linear_rows` | Some MPS versions return incorrect linear gradients at large reduction lengths despite an accurate forward loss. | The YOLOS example applies the qualified row bound to its actual token count. Adjust the physical microbatch, keep the configured effective batch, and compare full-model gradients against CPU again. |

These setup checks record backend behavior. The case adapter owns the concrete counting or microbatch mitigation. A passing synthetic fixture complements the matching, loss and gradient checks on actual model inputs. Keep the original model graph and loss coefficients. Withdraw timings recorded with a failed numerical check. [Detailed compatibility notes](../../lulouchi/misc/README.md)

The introductory iNaturalist case records background processes while still checking headroom, memory pressure, swap and MPS readiness. For controlled performance measurements use the default strict process check or the separate `lulouchi train preflight pool.toml --verify-idle` check. Its receipt helps explain whether a machine was ready to serve as an isolated benchmark.
