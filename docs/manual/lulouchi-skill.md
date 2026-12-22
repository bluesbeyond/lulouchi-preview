# Train on two or three Macs with PyTorch

[简体中文](lulouchi-skill.zh-CN.md) · [Full handbook](README.md) · [Optional Codex Skill](#optional-codex-skill)

**You can set up, run and monitor a multi-Mac job entirely in Terminal.** Use PyTorch, Lulouchi and trusted Secure Shell (SSH) connections. You can complete every training step without Codex, an AI service or an external scheduler.

This example starts with a Mac Studio and adds one or two MacBooks. The Studio coordinates the job and trains too. Each Mac runs a model replica on its own GPU using PyTorch’s Metal Performance Shaders (MPS) backend. Each replica must fit in that Mac’s memory. Different chips and memory sizes are fine.

**No Thunderbolt 5 or Remote Direct Memory Access (RDMA) is required.** We have used [Thunderbolt 4 and USB4](machine-groups.md#group-b--three-mac-elasticity-group). Check the actual network route to each worker. A faster link alone cannot guarantee a faster job.

## 1. Start on one Mac

On **each Mac**, follow [Chapter 1](01-commands.md#download-and-verify-the-release) to verify the [GitHub release](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1), create a local Python environment and install the same wheel and dependencies. Run `lulouchi --version` and `lulouchi train doctor`. Expect `lulouchi 0.8.1 (Build 2)` and a successful MPS calculation on each machine.

On the **coordinator**, activate that environment. In a fresh local directory outside cloud storage, run one command at a time. Stop if a command fails. The starter generates its own data. If you already have a training loop, you can [skip the starter](#3-keep-your-pytorch-loop).

~~~sh
lulouchi train init first-run && cd first-run
lulouchi train status pool.toml
lulouchi train run --run-dir runs/single pool.toml train.py
~~~

Look for one entry on the `MPS nodes:` line and three updates ending at `step=3`. Each update uses 17 synthetic examples. Keep `pool.toml` for the single-Mac baseline.

## 2. Add workers without editing train.py

[Verify SSH access](01-commands.md#pair-a-worker-and-check-the-route) to each worker first. Stay in `first-run` on the coordinator. Set these variables in that shell using your [verified routes and environments](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs).

| Worker 1 | Worker 2 | Value |
|---|---|---|
| `WORKER1` | `WORKER2` | Worker SSH destination, such as `user@worker-ip` |
| `SOURCE1` | `SOURCE2` | Source IP on the **coordinator** for that connection |
| `PY1` | `PY2` | Absolute path to Python in the **worker’s** virtual environment |

For two Macs, replace all three example values below with your own. For three Macs, also set `WORKER2`, `SOURCE2` and `PY2` for the second worker.

~~~sh
export WORKER1=worker@192.0.2.2
export SOURCE1=192.0.2.1
export PY1=/absolute/path/to/worker-venv/bin/python
~~~

Choose the matching setup below. `pool write` creates a new file and refuses to overwrite an existing one. `pool list` reads the static configuration. `train status` opens the connections and checks the selected nodes.

### Two Macs

~~~sh
lulouchi pool write pair.toml --worker W1 "$WORKER1" "$SOURCE1" "$PY1"
lulouchi pool list pair.toml
lulouchi train status pair.toml
~~~

Check that the list shows `local` and `W1` and that both nodes respond. Then run the same script.

~~~sh
lulouchi train run --run-dir runs/pair pair.toml train.py
~~~

### Three Macs

~~~sh
lulouchi pool write three.toml \
  --worker W1 "$WORKER1" "$SOURCE1" "$PY1" \
  --worker W2 "$WORKER2" "$SOURCE2" "$PY2"
lulouchi pool list three.toml
lulouchi train status three.toml
~~~

Expect `local`, `W1` and `W2`. After all three respond, run the starter.

~~~sh
lulouchi train run --run-dir runs/three three.toml train.py
~~~

These two pool files omit a model factory, so `train status` checks an identity model. The actual starter should print the expected participants and finish three updates. Check capacity separately for your own model. Use a fresh run directory for each retry.

[Inspect a saved run](01-commands.md#inspect-or-pause-a-run) or follow the [full three-Mac walkthrough](../three-mac-acceptance/README.md) for data preparation, capacity checks, training and recovery.

## 3. Keep your PyTorch loop

You choose the data, sample grouping, loss and optimizer. For a model that processes rows independently, [wrap the encoder](01-code.md#path-a-wrap-a-normal-model-in-a-user-owned-python-loop). Lulouchi assigns rows to each Mac, gathers outputs in order and returns gradients. Your loss can still compare all 17 outputs in one call. The starter already uses this wrapper. A custom script needs to integrate it or another supported interface.

Training BatchNorm uses the samples in each physical forward call. To preserve full-batch statistics, [split only supported independent layers](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch). Keep labels, optimizer groups, the tail batch and the loss denominator intact. Optional gradient replay requires deterministic code without side effects.

## 4. Read a prepared job’s results

For [prepared jobs](02-inaturalist.md), use the directory from your probe and the directories from two training runs with fixed groups of Macs. The starter above creates a different kind of run record.

~~~sh
lulouchi inspect preflight runs/pair-probe
lulouchi inspect probe --require-complete runs/pair-probe
lulouchi inspect compare-fit runs/single-fit runs/pair-fit
~~~

- **Is there enough memory?** Suppose an 80 GiB worker has 27 GiB free and 28 GiB inactive. A probe capped at 60% occupancy needs 32 GiB free, leaving a 5 GiB shortfall. Count pages only after macOS frees them. Every Mac must keep more than 20% free. The system can skip or deny an automatic disk cache request. [Memory policy](01-commands.md#macos-memory-and-cache-controls)
- **Did the probe finish?** In Build 2 a timed-out trial can leave `plan_qualified=true` alongside `partial=true`. Discard a partial plan or one that fails the strict check. A timeout alone cannot establish SSH failure.
- **Which run finished first?** `compare-fit` excludes sync, setup and probes. Compare the entire timeline for each run. A third Mac can improve training throughput and still delay the first result. [Historical example](rc2-build3-three-macs.md)

## Optional Codex Skill

If you use Codex, you can ask it to plan the setup, review a small code change or explain a saved report. Install the skill only where you use Codex. The workers need just their training environments.

Review the [skill files on GitHub](../../skills/lulouchi/SKILL.md). Paste both lines together into **Codex**. They identify the repository, the version to install and the skill folder.

~~~text
$skill-installer Install the Lulouchi skill from GitHub using these arguments
--repo bluesbeyond/lulouchi-preview --ref release/0.8.1 --path skills/lulouchi
~~~

**Which copy should I use?** Run `lulouchi --version`. Compare its version and build with `metadata` at the top of [SKILL.md](../../skills/lulouchi/SKILL.md). The original `v0.8.1` tag predates the skill. For 0.8.1 Build 2 use `release/0.8.1`.

For subsequent releases, use the matching framework tag in `--ref`. The release will also offer a small `-skill.zip` for offline installation. First compare the digest of `SHA256SUMS` with the release notes. Verify the ZIP against its entry in that file. Unpack it in an empty directory, then copy the enclosed `lulouchi` folder into `$CODEX_HOME/skills` (normally `~/.codex/skills`). Only the machine running Codex needs this step.

**Upgrading?** Installing a wheel leaves your skill untouched. Move an older skill folder to a backup location outside the skills directory before installing the matching copy. Keep it until you have checked the new version. The installer stops if the destination exists.

In your next message, type `$` and select Lulouchi, or start with `$lulouchi`. If it does not appear, [restart Codex](https://learn.chatgpt.com/docs/build-skills). Try any of these prompts.

> `$lulouchi` I have a Mac Studio and two MacBooks. List the checks for each Mac. Do not connect or start training.

> `$lulouchi` My encoder uses training BatchNorm and the loss compares all embeddings. Review the code only. Where can I split it?

> `$lulouchi` Compare these redacted summaries. Did the third Mac help me finish sooner? Do not rerun the job.

You decide which files to share and which commands to run. Omit credentials, hostnames, private paths and raw training records. See the [privacy notes](../lulouchi-skill-privacy.md) or share a minimal redacted example on [GitHub Issues](https://github.com/bluesbeyond/lulouchi-preview/issues).
