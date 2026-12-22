# Organize multi-Mac training in Codex

[简体中文](lulouchi-skill.zh-CN.md) · [English handbook](README.md) · [Privacy](../lulouchi-skill-privacy.md)

Have a Mac Studio and an idle MacBook? The **Lulouchi skill plugin** helps you turn that pair into a training plan you can run from Terminal. It can tell you which Mac should run which command, where to split your PyTorch model and how to check whether another machine helped.

**No Thunderbolt 5 (TB5) or Remote Direct Memory Access (RDMA) is required.** We have used [Thunderbolt 4 and USB4 links](machine-groups.md#group-b--three-mac-elasticity-group). You still need a trusted Secure Shell (SSH) route to each worker and enough memory for a model replica on each Mac. Link speed, model size and time spent waiting for gradients all affect the result.

## Who does what?

| Part | Responsibility |
|---|---|
| You | Choose the machines and data, define sample grouping and the loss, authorize connections and decide when to run. |
| The optional Codex skill | Read the material you choose, propose a plan or small code change and explain saved results. |
| Lulouchi and PyTorch | Run the training loop, dispatch supported work, return results and gradients, and apply the configured safety checks. |

There is no separate AI agent, scheduler or model call in the training loop. After setup you can run the job in your own terminal with Codex closed. Skip the skill entirely if you prefer the [standard setup](01-commands.md#download-and-verify-the-release).

## Use the skill

The plugin and the [Lulouchi wheel](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1) install separately. This guide describes skill version 0.1.0 and framework version 0.8.1 Public Preview Build 2. The wheel contains the training tools. Installing the skill alone does not install PyTorch or configure SSH.

For a standalone copy, use the [skill directory](../../skills/lulouchi/SKILL.md). In Codex, ask the bundled installer to install just this folder.

~~~text
$skill-installer Install the skill from github.com/bluesbeyond/lulouchi-preview, ref release/0.8.1, path skills/lulouchi.
~~~

Start a fresh session if needed. Type `$` and select Lulouchi. The standalone name is `$lulouchi`. When installed as a plugin, Codex CLI may show `$lulouchi:lulouchi`. Use one installation at a time. This guide does not imply an approved public directory listing.

## 1. Get a plan before connecting

> $lulouchi I have a Mac Studio and two MacBooks, with Thunderbolt 4 and USB4. My existing PyTorch script works on one Mac. Tell me what to check on each machine and show the smallest change. Do not connect or launch anything.

The coordinator also trains. With two workers you have three replicas. Each Mac uses its own GPU through PyTorch's Metal Performance Shaders (MPS) backend. Memory stays local. A large model cannot use the combined RAM as one allocation.

| Machine | Check before running |
|---|---|
| Studio, coordinator | Existing loop, intended SSH destinations, actual route and local source IP for each worker. |
| MacBook W1 | Native Python path on W1, same wheel and dependencies, sufficient free memory. |
| MacBook W2 | Repeat on W2. It can use a different physical batch size from W1. |

After checking the [network and environments](../three-mac-acceptance/README.md), the operator can create a **new** pool on the coordinator. Set each `HOST` to the verified worker destination, `BIND` to the coordinator's source IP for that route and `PY` to the absolute Python path on the worker. For the prepared exercise use literal addresses of the same IP family. Never paste private keys into a prompt.

~~~sh
lulouchi pool write studio.toml \
  --worker W1 "$HOST1" "$BIND1" "$PY1" \
  --worker W2 "$HOST2" "$BIND2" "$PY2"
lulouchi pool list studio.toml
~~~

The expected order is `local, W1, W2`. For two Macs, omit the W2 line and remove the trailing backslash on the W1 line. Listing this static pool reads its configuration. A live check is a separate step. `train status` can run a configured factory and contact remote Macs. Without a model factory it checks an identity model. A real workload still needs its own test.

## 2. Keep the PyTorch loop

> $lulouchi My encoder ends with training BatchNorm. My loss compares all embeddings in a batch. Review the source only. Which layers could run on the other Mac?

If rows are independent, [wrap the encoder](01-code.md#path-a-wrap-a-normal-model-in-a-user-owned-python-loop) and calculate one loss after ordered gather. Training BatchNorm depends on which rows it sees together. For such models, [split only supported independent layers](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch). Preserve labels, optimizer groups, the tail batch and the original loss denominator. Replay needs deterministic code without side effects.

Use the [starter](01-commands.md#run-on-one-mac) for a fresh project. For an existing program keep the project and integrate the chosen boundary. Simply running an arbitrary script through a launcher cannot make it parallel.

## 3. Check the outcome

> $lulouchi I have a saved preflight and two run summaries. Explain the memory decision and compare the time to finish. Do not rerun the job.

A trusted local installation can read saved reports. Replace the example paths with your own. These are three separate questions for a prepared job.

~~~sh
lulouchi inspect preflight runs/pair-probe
lulouchi inspect probe --require-complete runs/pair-probe
lulouchi inspect compare-fit runs/single-fit runs/pair-fit
~~~

- **Memory.** In a synthetic example an 80 GiB worker has 27 GiB free and 28 GiB inactive. A probe capped at 60% occupancy requires 32 GiB free. The deficit is 5 GiB. Inactive pages do not count until macOS frees them. Each machine must keep more than 20% free. The default automatic disk cache request can be skipped or refused. [Memory policy](01-commands.md#macos-memory-and-cache-controls)
- **Partial results.** In Build 2 a timed-out shard trial can leave `plan_qualified=true` alongside `partial=true`. A partial result or a failed strict check disqualifies the plan. A budget timeout alone does not prove a broken SSH route.
- **Elapsed time.** The fit comparison excludes sync, environment setup and probes. Use the full timeline for time to first result. A third Mac can improve training throughput and still make the first job take longer. [Historical example](rc2-build3-three-macs.md)

The skill does not automatically open connections, launch jobs or post reports. Share a minimal redacted example through [Issues](https://github.com/bluesbeyond/lulouchi-preview/issues) only if you choose to. Keep credentials and identifiable training records private.
