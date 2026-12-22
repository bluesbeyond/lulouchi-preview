# Bringing a 0.7 project to 0.8.1

[Download the Public Preview](01-commands.md#download-and-verify-the-release) · [English handbook](README.md) · [What changed along the way](11-version-history.md)

## Keep your training code

You can start with the same model, data loader, loss and optimizer. If you already have a working `train.py` and `pool.toml`, skip `train init`. Try a small batch on one Mac, then run the same inputs on the pair. Use a fresh output directory each time.

1. Save the old environment, configuration and checkpoints with their original run. [Install Build 2](01-commands.md#use-the-supplied-wheel) in a new environment on every Mac. Check `lulouchi --version` and `lulouchi train doctor` on each one.
2. Point the worker entries in `pool.toml` at the new Python paths. [Check each SSH route](01-commands.md#pair-a-worker-and-check-the-route) and run `lulouchi train status pool.toml`. Use a copy of the pool file with just the local entry for the first test.
3. From your existing project, try `lulouchi train run --run-dir runs/preview-local local.toml train.py` with that local copy named `local.toml`. Then try `lulouchi train run --run-dir runs/preview-pair pool.toml train.py` with the worker enabled. Limit the test in your own script if it normally starts a long job.
4. Compare the sample order, loss, gradients and one optimizer update. [Check the physical calls](09-global-batches.md) if the model uses training BatchNorm or couples examples within a batch.
5. For a prepared job, [measure the workload again](acceptance.md#choose-the-probe-scope) after changing the wheel, machines or boot session. Save the previous receipts for comparison. Practice [checkpoint recovery](08-recovery.md) before a long run.

## Find the workflow you used

| Earlier workflow | Where to start now |
|---|---|
| Existing PyTorch or Lightning training code | [Python examples](01-code.md) cover `parallelize`, `open_pool` and `parallelize_layers`. |
| First example on a pair | [Check pairing](10-pair-check.md), then try [FashionMNIST](03-fashion.md). |
| Data on each Mac | [Train ResNet-50](02-inaturalist.md) or [run a fixed three-Mac job](../three-mac-acceptance/README.md). |
| Add a MacBook during a run | [Membership changes](07-three-macs.md) are experimental. Start with a fixed pool first. |
| Watch progress or pause training | [Inspect a live run](01-commands.md#inspect-or-pause-a-run) or open a [recorded example](replay.html) locally. |
| Study earlier models | [COCO segmentation](04-coco.md), [DETR](05-detr.md) and [YOLOS-Ti](06-vit.md) include the training examples and setup. |

## Revisit the measurements

Start with [machine groups](machine-groups.md) and [measurement boundaries](appendix.md). Each result belongs to the software and setup used at the time.

[ResNet-50](inaturalist-resnet50-results.md) · [COCO fixed pools](coco-fixed-pool-results.md) · [DETR full epoch](05-detr.md#matched-full-epoch-comparison) · [YOLOS-Ti full epoch](yolos-ti-full-epoch-results.md)

To watch the old example without starting a job, extract the [named source archive](01-commands.md#source-archive). Leave `replay-data.js` beside the HTML file and run the following on macOS.

~~~sh
open "$SOURCE/docs/manual/replay.html"
~~~

[Report an upgrade problem](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose) with the two versions and a small example. Remove any private data or machine details first.
