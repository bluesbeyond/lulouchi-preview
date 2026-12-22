# Lulouchi 0.8.1 · Public Preview

[GitHub release](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1) · [Install on each Mac](01-commands.md#download-and-verify-the-release) · [Three-Mac walkthrough](../three-mac-acceptance/README.md) · [Known MPS issues](../../lulouchi/misc/mps-native.md)

We’d like to hear how setup and training work on your Macs. [Share a small example](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose) if a stage is confusing or gives an unexpected result.

The public download is **0.8.1 Build 2**. It packages the same training code as 0.8.1 Build 2 with the public handbook, examples and feedback links. The trainer comes from [RC2 Build 4](rc2-build4.md). The offline reader still recognizes supported older results.

## Upgrade without changing your training loop

Install the same wheel and locked dependencies on each Apple silicon Mac in new virtual environments. Verify `lulouchi 0.8.1 (Build 2)` and `lulouchi train doctor` on each node. Update worker interpreter paths. Keep existing projects and checkpoints separate from new run directories. Requalify the pool with this wheel and the current workload. A plan from an earlier build, another boot or a different pool does not establish available capacity.

- For an existing PyTorch program, use the [native interface](01-code.md). Keep your DataLoader, loss and optimizer. Wrap a part of the model that can run independently on different rows. As an example, the coordinator can gather all embeddings in input order for one global contrastive loss and route its gradients back to each worker.
- For a prepared job, follow [the installed workflow](../three-mac-acceptance/README.md). Each Mac may receive a different shard and use its own physical call sizes. A shard of six rows at width three takes two forwards. A peer with two rows at width two needs one. Both contribute to the same update. No particular split is a default for every model.
- Training BatchNorm computes statistics over each physical call. Preserving row order, gradient routing and the global denominator cannot guarantee an identical trajectory after those calls change. Compare against a serial reference with the same calls and state. Use [layout controls](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) to separate partition effects from numerical errors. A model that needs full-batch statistics can keep that operation on the coordinator. This does not implement synchronized BatchNorm.

## What changed since the RC2 pre-release

**Memory on each Mac.** A healthy worker can still have too little free memory for a given plan. Preflight shows how much is missing and lists process conflicts separately. It can recheck the pool once. It will not ask macOS to clear disk caches a second time.

macOS may free some inactive or speculative pages later. The job waits until they are actually free. Each Mac must keep more than 20% free. A probe capped at 60% occupancy needs 40% free before it can grow.

In the [three-Mac study](rc2-build3-three-macs.md), a 96 GiB worker had 37.64% free. It needed another **2.26 GiB**. In bytes, the deficit was `41,231,686,042 − 38,802,276,352 = 2,429,409,690`. Divide by 2³⁰ bytes per GiB before rounding. [See the cache policy](01-commands.md#macos-memory-and-cache-controls).

**Finishing a batch together.** The probe shows how much work and time remain. Neither dashboard recommends an incomplete plan after a timeout. During training you can see each Mac’s call sizes, when its gradients arrived, how long the coordinator waited and why a trial was reversed. Check throughput as well. Finishing closer together can still mean a slower update.

**Resuming a run.** When you interrupt a fixed fit, the terminal shows the last verified sample position and a resume command if a valid checkpoint exists. The optional timer from the first sync includes failed probes and waiting.

## What the measurements establish

| Evidence | Observed result | Limits |
|---|---|---|
| [RC2 Build 3, all-M2 pool](rc2-build3-three-macs.md) | One, two and three Macs processed 167.47, 235.95 and 262.36 images/s during training. The pair finished the first full run in 49m00s and three Macs in 64m56s. | One 500,000-image ResNet-50 epoch per topology. The first-run span includes setup, diagnosis, waiting and retries. |
| [RC2 Build 4 candidate](rc2-build4.md) | 347 source tests passed. The final candidate completed 128 images in 16 updates on the Metal Performance Shaders (MPS) backend on one Mac. The resumed and repeated runs matched all audited updates. | Other work blocked the candidate pair preflight. Earlier pair and replay exercises used distinct development wheels. |
| 0.8.1 Public Preview · Build 2 | Packaging, dependency and installation checks. | No new MPS training run or full-epoch measurement. |

Training throughput divides committed images by training seconds. In the historical three-Mac run, `500000 / 1905.81 ≈ 262.36` images/s. Relative to the pair the gain was `(262.36 / 235.95 − 1) × 100 ≈ 11.19%`. The first completed run took `3896 − 2940 = 956` extra seconds with three Macs. Choose a pool using both clocks and the expected number of epochs.

## Known limits

Review the [eleven findings](rc2-build3-issues.md), [recovery evidence](rc2-build3-three-macs.md) and [native diagnostic guide](../../lulouchi/misc/mps-native.md). For example, a sliced loss operand may have a stride that a particular MPS backward kernel rejects. Test the specific operands and apply the documented local workaround. Known native layout, gradient, conversion, counting and resize failures remain device- and PyTorch-dependent.

Sustained pressure recovery, a hard memory stop on hardware, successful system cache reclamation, worker rejoin, link loss during admission, coordinator rotation and convergence across topologies still need independent checks on this build. Keep old logs and checkpoints with their original versions. Use the [independent checklist](acceptance.md) for your pool.
