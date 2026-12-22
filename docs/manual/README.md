# Lulouchi 0.8.1 · Public Preview handbook

[Project home](../../README.md) · [Coming from 0.7](upgrade-from-07.md) · [Send feedback](https://github.com/bluesbeyond/lulouchi-preview/issues/new/choose)

**Run the entire workflow in macOS Terminal.** PyTorch and Lulouchi handle training on the Macs you connect over SSH. Setup, training, monitoring and recovery work without Codex, an AI service or an external scheduler. Neither Thunderbolt 5 nor RDMA is required.

1. [Download and verify the GitHub release](01-commands.md#download-and-verify-the-release) and [install the 0.8.1 Build 2 wheel](01-commands.md#use-the-supplied-wheel) on each Mac.
2. [Run the starter on one Mac](01-commands.md#run-on-one-mac), then add a worker or two using the same script. [English quickstart](lulouchi-skill.md) · [中文快速入门](lulouchi-skill.zh-CN.md)
3. [Verify a pair](10-pair-check.md), [use your own PyTorch loop](../three-mac-acceptance/README.md#use-an-existing-pytorch-loop) or follow the [full three-Mac walkthrough](../three-mac-acceptance/README.md).

For an optional second look at a plan or report, [install the Codex Skill directly from GitHub](lulouchi-skill.md#optional-codex-skill) · [中文安装和用法](lulouchi-skill.zh-CN.md#可选的-codex-skill).

To compare machines, see the [full-epoch procedure](07-three-macs.md#run-a-fixed-three-mac-full-epoch) and [Mac and AutoDL training runs](cloud-comparison.md).

**[Complete v0.8.1 installation](01-commands.md#use-the-supplied-wheel)** · [Release changes](../../CHANGELOG.md) · [Integrate PyTorch code](01-code.md) · [Numerical and runtime troubleshooting](../../lulouchi/misc/README.md)

[0.8.1 scope and limitations](preview-081.md) · [RC2 release history](release-081rc2.md) · [RC1 Build 1 validation and the 0.7 compatibility review](release-081.md) · [Select a probe strategy](acceptance.md#choose-the-probe-scope) · [Reuse a verified dataset](01-commands.md#repeat-a-sync)

The wheel includes [optional gradient replay and per-layer BN accounting](09-global-batches.md#replay-an-independent-encoder). After [installation](01-commands.md), check [native MPS behavior](../../lulouchi/misc/mps-native.md) on each device and [verify replay across two Macs](10-pair-check.md#check-gradient-replay).

If your script owns the optimizer, start with the [two-Mac setup](10-pair-check.md), wrap the independent part of the model and keep a global loss over the gathered output. For framework-managed updates, start with [prepared workloads](02-inaturalist.md) and [qualification](acceptance.md). Archived performance comparisons retain their original build and hardware context.

Coming from 0.7? [Run the original starter](01-commands.md#run-on-one-mac), [add a worker](01-commands.md#pair-a-worker-and-check-the-route) and use the same training script. [Optional controls](09-global-batches.md#independent-local-widths) let you tune how many rows each Mac receives and how many it processes at once. The [participation report](../../lulouchi/misc/selection.md#audit-a-run-offline) shows actual calls and replies.

[1. Install, configure and operate](01-commands.md) · [2. iNaturalist first run](02-inaturalist.md) · [3. FashionMNIST](03-fashion.md) · [4. COCO segmentation](04-coco.md) · [5. DETR](05-detr.md) · [6. ViT detection](06-vit.md) · [7. Add and remove a MacBook](07-three-macs.md) · [8. Recovery drill](08-recovery.md) · [9. Global losses and physical calls](09-global-batches.md) · [10. Pair setup and verification](10-pair-check.md) · [11. Version history and migration](11-version-history.md) · [Appendix. What the measurements show](appendix.md)

**Earlier full-epoch benchmarks** · [iNaturalist ResNet-50](inaturalist-resnet50-results.md) · [COCO LR-ASPP](coco-fixed-pool-results.md) · [DETR-R50](05-detr.md#matched-full-epoch-comparison) · [YOLOS-Ti](yolos-ti-full-epoch-results.md)

Start Chapter 1 on the coordinator in an ordinary macOS Terminal. For a prepared training example, continue to Chapter 2. Use the two [machine group profiles](machine-groups.md) to distinguish the benchmark and elasticity evidence. Use the [independent acceptance checklist](acceptance.md) to record a clean installation and run using the 0.8.1 wheel. Keep the release commit and generated lock with experiment records. Each case has its own data and run directories, and its own definition of success.

See the [project license](../../LICENSE) and [third-party notices, dataset terms and disclaimer](../../NOTICE.md) before downloading or reusing case assets.

After cloning or unpacking the source archive, run `open "$SOURCE/docs/manual/replay.html"` to open the included case archive in your browser. It works with local files. To replay a fresh training job, use the `train monitor --run-dir … --mode replay` command in Chapter 1.


## Which measurements apply?

| Build | Native MPS full epochs | Scope |
|---|---|---|
| [0.8.1 Build 2](preview-081.md) | No new full epoch | Public Preview packaging and installation checks |
| [RC2 Build 4 verification](rc2-build4.md) | No full epoch claimed | Earlier local candidate and [eleven dispositions](rc2-build3-issues.md) |
| [RC2 Build 3 independent](rc2-build3-three-macs.md) | 167.47, 235.95 and 262.36 images/s | M2 Ultra pair plus M2 Max. The pair delivered the first epoch sooner. |
| [RC2 Build 3 paired](rc2-build3.md) | 190.13 images/s on one Mac and 290.34 on two | M3 Ultra coordinator and M2 Ultra worker. |
| [RC2 Build 2](rc2-acceptance.md) | 165.37, 237.08 and 265.13 images/s on one, two and three Macs | Earlier M2 Ultra pair with an M2 Max as the third Mac. |

The hardware and preparation costs differed. Compare configurations within one row. See the [release notes](preview-081.md) and [18-item issue ledger](rc2-acceptance.md#issue-ledger-and-retest-criteria).
