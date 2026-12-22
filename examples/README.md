# Examples

**Upgrading from 0.7.** [Start with the original training script](../docs/manual/01-commands.md#run-on-one-mac). For a second Mac, update `workers` in the pool configuration and use the same script. Gradient replay and custom sampling are optional.

**FashionMNIST and COCO verification.** The [runner](native_training/train.py) accepts the original `execution(case, model, pool)` call from the [verifier](native_training/verify.py). Use the source archive from the same rc1 release as the wheel.

For a first connection without data, use [pair setup](../docs/manual/10-pair-check.md). For a user-owned optimizer, see [ordered global losses](../docs/manual/09-global-batches.md) and the [synthetic CPU checks](../tests/test_batch_runtime.py). Review the [numerical cases](../lulouchi/misc/README.md) before interpreting a changed loss or gradient. Archived performance comparisons describe earlier builds.

These examples contain adapters, configuration generators and runners. Fetch data and model weights separately using each chapter's links. Keep samples, checkpoints, personal configuration and raw logs outside the checkout. See the [third-party notices and data terms](../NOTICE.md) for license scope and reporting.

| Example | Executable code | Original source and data |
| --- | --- | --- |
| iNaturalist first setup, fixed pool and MacBook extension | [Installed walkthrough](../docs/three-mac-acceptance/README.md) · [Workload](../lulouchi/starter/inat_workload.py) · [Chapter 2](../docs/manual/02-inaturalist.md) · [Chapter 7](../docs/manual/07-three-macs.md) | [TorchVision ResNet at v0.22.1](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/resnet.py) · [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021) |
| FashionMNIST | [Native MLP and runner](native_training/) · [Chapter 3](../docs/manual/03-fashion.md) | [Pinned PyTorch Quickstart](https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/beginner_source/basics/quickstart_tutorial.py) · [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) |
| COCO LR-ASPP | [Registration, adapter and runner](native_training/) · [Chapter 4](../docs/manual/04-coco.md) | [TorchVision LR-ASPP v0.22.1](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/segmentation/lraspp.py) · [COCO 2017](https://cocodataset.org/#download) |
| DETR-R50 | [Resident runner](native_training/detr_resident.py) · [Chapter 5](../docs/manual/05-detr.md) | [Pinned DETR implementation](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [COCO 2017](https://cocodataset.org/#download) |
| YOLOS-Ti | [ViT adapter](native_training/yolos_resident.py) · [Chapter 6](../docs/manual/06-vit.md) | [Pinned YOLOS implementation](https://github.com/hustvl/YOLOS/tree/5717fc29d727dab84ad585c56457b4de1225eddc) · [Original ImageNet initialization](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth) · [COCO 2017](https://cocodataset.org/#download) |
| Checkpoint recovery | [Generated adaptive workload](../lulouchi/starter/adaptive_workload.py) · [Three-machine recovery fixture](../lulouchi/starter/recovery_workload.py) · [Chapter 8](../docs/manual/08-recovery.md) | Deterministic small tensors produced by PyTorch |
