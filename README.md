# Lulouchi 0.8.1 · Public Preview

**Put the M-series Macs you already have to work on one PyTorch training job.**

[Download 0.8.1](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1) · [English handbook](docs/manual/README.md) · [中文快速入门](docs/manual/lulouchi-skill.zh-CN.md) · [Three-Mac guide](docs/three-mac-acceptance/README.md) · [Share feedback](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose)

Suppose you train on a Mac Studio and have a MacBook sitting idle. Can the MacBook take part of each batch and help you finish sooner? That’s the question that got us started.

**Run your PyTorch training job from Terminal.** You can set up the Macs, train and check results without Codex, an AI service or an external scheduler.

Lulouchi connects the Macs over SSH. Each one runs a copy of your model on its GPU using PyTorch’s Metal Performance Shaders (MPS) backend. The chips and memory sizes can differ. The model must fit on each Mac.

Apple offers [Remote Direct Memory Access (RDMA) over Thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt) for low-latency transfers on supported hardware. Lulouchi needs neither RDMA nor Thunderbolt 5. We’ve used [Thunderbolt 4 and USB4 links](docs/manual/machine-groups.md#group-b--three-mac-elasticity-group). You can start with an SSH connection between the Macs you have.

You keep your data loader, loss and optimizer. For models that process samples independently, Lulouchi splits a batch, puts the outputs back in order and returns gradients to the Mac that runs your script.

**We’re looking for testers.** Tell us where setup was confusing, when an extra Mac helped, or which operation gave a different result. A small example is enough. No full training run is required to report a problem.

## Start with one Mac

[Install the wheel and check MPS](docs/manual/01-commands.md#download-and-verify-the-release) in a fresh Python environment. The public wheel reports `lulouchi 0.8.1 (Build 2)`.

Activate that environment and run these commands one at a time in a new local directory. The starter creates a small PyTorch model and runs three updates without downloading a dataset.

```sh
lulouchi train doctor
lulouchi train init first-run && cd first-run
lulouchi train status pool.toml
lulouchi train run --run-dir runs/single pool.toml train.py
```

Look for one Mac on the `MPS nodes:` line and three updates ending at `step=3`.

## Add a second or third Mac

Install the same wheel and dependencies on each worker. [Check SSH and the route](docs/manual/01-commands.md#pair-a-worker-and-check-the-route). On the coordinator, [set the worker address, source IP and Python path](docs/manual/lulouchi-skill.md#2-add-workers-without-editing-trainpy). In `first-run`, create a new pool and check that both Macs respond before running the same `train.py`.

```sh
lulouchi pool write pair.toml --worker W1 "$WORKER1" "$SOURCE1" "$PY1"
lulouchi pool list pair.toml
lulouchi train status pair.toml
lulouchi train run --run-dir runs/pair pair.toml train.py
```

For a third Mac, [add another worker](docs/manual/lulouchi-skill.md#three-macs) and keep the same script. For a full training job with data on each Mac, follow the [three-Mac guide](docs/three-mac-acceptance/README.md).

**Coming from 0.7?** Keep your project. Skip `train init`, install the same wheel on every Mac and point the pool at the new Python environments. [Follow the upgrade guide](docs/manual/upgrade-from-07.md).

## What changes in your code?

Wrap the part of your model that can process rows independently. The example below uses your existing `build_model`, `train_loader` and `criterion`.

```python
import torch
from lulouchi import parallelize

with parallelize(build_model(), "pool.toml") as model:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for inputs, targets in train_loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets.to(model.device))
        loss.backward()
        optimizer.step()
```

For example, if the loader gives you 17 images, your loss still sees 17 outputs in the original order. The optimizer updates the model once. Your code does not need to know where the split occurred.

Training BatchNorm uses the rows in each physical forward call. Changing those calls can change the statistics and the gradients. [See when to keep BatchNorm on the full batch](docs/manual/09-global-batches.md#keep-training-batchnorm-on-the-whole-batch).

## What’s new in 0.8.1

**See where the time goes.** A prepared job tests the real model before a long run. Each Mac can use a different number of samples per forward call. The report shows when the last gradient arrives, how long the coordinator waits and why a trial change was kept or reversed.

**See why a job stopped.** A Mac may have enough memory for a health check but too little for your workload. The report identifies the Mac and shows the shortfall. It lists other running jobs separately.

macOS may reclaim some inactive memory later. Until it does, Lulouchi counts only memory that is free now. [See a worked example](docs/manual/01-commands.md#macos-memory-and-cache-controls).

**Resume with a known checkpoint.** If you interrupt a prepared fit, the terminal shows the last verified sample position and the resume command when a valid checkpoint is available. [Practice recovery](docs/manual/08-recovery.md#recover-a-prepared-fit-after-control-c).

## Does another Mac help?

In an earlier **0.8.1rc2 Build 3** test, three Macs trained faster. Two Macs delivered the first complete result sooner.

| Macs | Training speed | First sync to finish |
|---|---:|---:|
| One M2 Ultra | 167.47 images/s | 63m 34s |
| Two M2 Ultras | 235.95 images/s | **49m 00s** |
| Two M2 Ultras and one M2 Max | **262.36 images/s** | 64m 56s |

Each run processed 500,000 iNaturalist images with ResNet-50. Adding the third Mac increased training throughput by 11.19%. Setup, checks, retries and waiting made the first run 15m 56s longer.

These are historical results from one epoch per setup. The public wheel has no new performance measurement. [Read the full comparison](docs/manual/rc2-build3-three-macs.md) or [measure your own pool](docs/manual/07-three-macs.md#run-a-fixed-three-mac-full-epoch).

## Choose your next step

| I want to… | Start here |
|---|---|
| Use an existing PyTorch loop | [Python API](docs/manual/01-code.md) · [Global losses and optional replay](docs/manual/09-global-batches.md) |
| Train where the data are local to each Mac | [iNaturalist](docs/manual/02-inaturalist.md) · [Three-Mac setup](docs/three-mac-acceptance/README.md) |
| Try a worked example | [FashionMNIST](docs/manual/03-fashion.md) · [COCO segmentation](docs/manual/04-coco.md) · [DETR](docs/manual/05-detr.md) · [YOLOS-Ti](docs/manual/06-vit.md) |
| Watch a run or try adding a MacBook | [Monitoring and replay](docs/manual/01-commands.md#inspect-or-pause-a-run) · [Experimental membership](docs/manual/07-three-macs.md) |
| Investigate a wrong gradient or layout error | [Native MPS checks and local workarounds](lulouchi/misc/mps-native.md) |
| Compare results with earlier work | [Hardware setups](docs/manual/machine-groups.md) · [Measured cases](docs/manual/appendix.md) · [Independent checklist](docs/manual/acceptance.md) |

[Mac and AutoDL training runs](docs/manual/cloud-comparison.md)

## Optional Codex Skill

If you use Codex, the [Lulouchi skill](skills/lulouchi/SKILL.md) can help plan a setup, review a PyTorch loop or explain a saved run. Install it directly from GitHub by pasting both lines into Codex.

~~~text
$skill-installer Install the Lulouchi skill from GitHub using these arguments
--repo bluesbeyond/lulouchi-preview --ref release/0.8.1 --path skills/lulouchi
~~~

The `v0.8.1` tag predates the skill, so users of that version install from `release/0.8.1`. Starting with the next release, the skill will share the framework’s tag and build number. Choose the version shown by `lulouchi --version`. [How releases are checked](docs/releasing.md)

Then try a question in your next message.

> `$lulouchi` I have a Mac Studio and two MacBooks. What should I check on each Mac? Leave my files unchanged and don’t start training.

The skill is optional at every stage. Only the machine where you use Codex needs it. [English examples](docs/manual/lulouchi-skill.md#optional-codex-skill) · [中文安装和用法](docs/manual/lulouchi-skill.zh-CN.md#可选的-codex-skill) · [Privacy](docs/lulouchi-skill-privacy.md)

## Send a test report

[Open a GitHub issue](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose). Include the version, Mac chips, memory sizes, macOS and PyTorch versions. Tell us what you expected and what happened.

Remove names, addresses, credentials and private paths. Please keep raw logs, datasets and model weights off the public tracker.

[Preview scope](docs/manual/preview-081.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause license](LICENSE) · [Notices and operating risks](NOTICE.md)
