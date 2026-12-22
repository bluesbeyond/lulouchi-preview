# Training on existing Macs and rented GPUs

How much work can the Macs you have do in an hour? Here are 39 completed epochs from December 2026. The Macs ran Lulouchi on Apple silicon. The NVIDIA GPUs ran native PyTorch on rented AutoDL servers. They predate the 0.8.1 Public Preview.

For example, on DETR-R50 the three Macs processed **10.07 images/s** and finished in **3h 44m**. One RTX 4090 processed **15.31 images/s** and finished in **2h 13m**. On YOLOS-Ti the same Mac group finished sooner than the 4090. The workload matters.

We tried a few batch sizes and memory layouts. We did **no systematic tuning or sweep of framework settings**. Different machines, input pipelines, memory limits and recovery paths all affect the result. These runs give a rough sense of scale. They cannot establish a precise speed ratio between Apple's Metal Performance Shaders (MPS) and NVIDIA CUDA, or predict time to a target accuracy.

## Reading the tables

- **Images/s** measures training throughput. Higher is faster. **Training** and **End to end** are hours:minutes:seconds, rounded independently. Lower is faster.
- **End to end** runs from the first job launch through checkpointing and validation, including retries. It excludes renting a server, staging data, initial probes and retrieving files. The Mac and cloud launchers differ.
- **Microbatch** is the configured number of images per physical call on each device. A slash separates Macs. An arrow shows a change during the run. Actual calls can be smaller, especially for large images or the last batch.

**Two Macs** means an M3 Ultra (512 GiB) and an M2 Ultra (192 GiB). **Three Macs** adds an M2 Max (96 GiB). The Macs used direct links and local data. GPU counts on the AutoDL side refer to cards in one server.

## COCO image segmentation · LR-ASPP

[MobileNetV3 with LR-ASPP](coco-fixed-pool-results.md) used 224 × 224 images. The registered subset had 92,518 training images and 256 validation images. A batch of 8,192 gave 12 optimizer updates. The last used 2,406 images.

| Machine | Microbatch | Images/s | Training | End to end |
|---|---:|---:|---:|---:|
| M2 Ultra | 896 | 359.06 | 0:04:18 | 0:04:19 |
| M3 Ultra | 1,664 | 238.81 | 0:06:27 | 0:06:30 |
| Two Macs | 1,792 / 960 | 487.98 | 0:03:10 | 0:03:14 |
| Three Macs | 1,792 / 960 / 144 | 536.97 | 0:02:52 | 0:02:57 |
| 1 × A100 | 64 | 829.00 | 0:01:52 | 0:01:57 |
| 1 × RTX 3080 Ti | 64 | 698.80 | 0:02:12 | 0:02:18 |
| 2 × RTX 3080 Ti | 128 | 1,189.01 | 0:01:18 | 0:01:26 |
| 1 × RTX 4090 | 64 | 1,144.14 | 0:01:21 | 0:01:27 |
| 1 × RTX 5090 | 64 | 1,360.43 | 0:01:08 | 0:01:13 |
| 2 × RTX 5090 | 256 | 1,489.07 | 0:01:02 | 0:01:08 |
| 1 × RTX PRO 6000 | 64 | 1,387.69 | 0:01:07 | 0:01:10 |

For this model the training timer covered the whole training loop. For example, three Macs processed 92,518 images in 172.297 seconds. Dividing the image count by those seconds gives **536.97 images/s**. The job finished in 176.79 seconds. The three-Mac checkpoint scored lower on validation than the pair. Changing physical calls also changed the BatchNorm statistics.

## COCO object detection · DETR-R50

Both detection models used 118,287 training images, 5,000 validation images and a global batch of 128. Each completed 925 updates. Training time sums the steps that contributed to the final checkpoint. The end-to-end timer includes recovery and work that had to be repeated.

| Machine | Microbatch | Images/s | Training | End to end |
|---|---:|---:|---:|---:|
| M2 Ultra | 10 | 5.79 | 5:40:34 | 7:05:42 |
| M3 Ultra | 70 | 5.25 | 6:15:38 | 6:39:28 |
| Two Macs | 64 / 18 | 8.74 | 3:45:30 | 4:13:50 |
| Three Macs | 48 / 14 / 3 → 32 / 8 / 1 | 10.07 | 3:15:41 | 3:43:48 |
| 1 × A100 | 8 | 11.24 | 2:55:21 | 3:00:50 |
| 1 × RTX 3080 Ti | 4 → 2 | 8.14 | 4:02:19 | 4:14:56 |
| 2 × RTX 3080 Ti | 4 → 2 | 16.98 | 1:56:07 | 2:01:47 |
| 1 × RTX 4090 | 8 | 15.31 | 2:08:46 | 2:12:48 |
| 1 × RTX 5090 | 8 | 21.05 | 1:33:40 | 1:36:46 |
| 2 × RTX 5090 | 8 | 38.88 | 0:50:42 | 0:53:50 |
| 1 × RTX PRO 6000 | 12 | 23.30 | 1:24:37 | 1:27:28 |

The M2 Ultra needed another validation attempt. Its full elapsed time was 7:05:42. The [earlier table](05-detr.md#matched-full-epoch-comparison) shows 6:01:55 for training plus the successful validation window. Both use the same 925 training steps.

## COCO object detection · YOLOS-Ti

[YOLOS-Ti](yolos-ti-full-epoch-results.md) used the same image counts and update count as DETR-R50. Its transformer handles image sizes differently, so the useful microbatch sizes changed.

| Machine | Microbatch | Images/s | Training | End to end |
|---|---:|---:|---:|---:|
| M2 Ultra | 12 | 12.11 | 2:42:45 | 2:51:53 |
| M3 Ultra | 16 | 12.12 | 2:42:40 | 2:46:03 |
| Two Macs | 16 / 8 | 20.71 | 1:35:13 | 1:38:36 |
| Three Macs | 16 / 8 / 7 → 16 / 8 / 2 | 24.53 | 1:20:21 | 1:24:50 |
| 1 × A100 | 8 | 14.76 | 2:13:34 | 2:16:44 |
| 1 × RTX 3080 Ti | 4 | 13.30 | 2:28:15 | 2:30:41 |
| 2 × RTX 3080 Ti | 4 → 2 | 24.57 | 1:20:14 | 1:23:24 |
| 1 × RTX 4090 | 8 → 4 | 20.50 | 1:36:10 | 1:39:05 |
| 1 × RTX 5090 | 8 | 29.54 | 1:06:44 | 1:08:22 |
| 2 × RTX 5090 | 8 | 55.43 | 0:35:34 | 0:37:14 |
| 1 × RTX PRO 6000 | 8 | 30.56 | 1:04:31 | 1:05:59 |

## iNaturalist 2021 classification · ResNet-50

This separate experiment used 500,000 training images, 100,000 validation images and 200 updates at batch 2,500. The second Mac here was an **M2 Max**, paired with the M2 Ultra. These runs differ from the later [batch 1,280 experiments](rc2-build3-three-macs.md).

Only separate training and validation timers are available here. **Sum** adds those two windows. It does not measure uninterrupted elapsed time. The Mac throughput counter excludes some job startup time. The last two rows show the effect of mixed precision on the rented server.

| Machine | Precision | Microbatch | Images/s | Train job | Validation | Sum |
|---|---|---:|---:|---:|---:|---:|
| M2 Ultra | FP32 | 250 | 250.93 | 0:33:33 | 0:02:01 | 0:35:34 |
| M2 Ultra + M2 Max | FP32 | 250 / 140 | 344.00 | 0:24:43 | 0:02:05 | 0:26:48 |
| 1 × RTX 5090 | FP32 | 100 | 796.69 | 0:10:28 | 0:00:43 | 0:11:10 |
| 2 × RTX 5090 | FP32 | 100 | 1,459.75 | 0:05:43 | 0:00:23 | 0:06:05 |
| 1 × RTX 5090 | BF16 | 100 | 2,247.08 | 0:03:43 | 0:00:43 | 0:04:25 |
| 2 × RTX 5090 | BF16 | 100 | 3,294.55 | 0:02:32 | 0:00:23 | 0:02:55 |

## Test settings and timing sources

All COCO (Common Objects in Context) rows use 32-bit floating point (FP32). The CUDA runs disabled TensorFloat-32 and automatic mixed precision. PyTorch was 2.7.1, with CUDA 11.8 on the A100 and 12.8 on the other NVIDIA systems. The iNaturalist BF16 runs used bfloat16 automatic mixed precision and FP32 validation.

| AutoDL GPU | Memory per card | Host CPU | CPU quota / host memory limit |
|---|---:|---|---:|
| A100 PCIe | 40 GB | Xeon Skylake | 10 / 72 GiB |
| RTX 3080 Ti | 12 GB | Xeon Gold 6248 | 20 / 60 GiB |
| RTX 4090 | 24 GB | Xeon Gold 6430 | 16 / 120 GiB |
| RTX 5090 | 32 GB | Xeon Platinum 8470Q | 50 / 180 GiB |
| RTX PRO 6000 Blackwell Server Edition | 96 GB | Xeon Platinum 8470Q | 22 / 110 GiB |

CPU quotas are in core equivalents. Memory limits apply to the profiled COCO containers. The single 5090 used one card in a dual-card server. The COCO process recorded a 27.07 GiB GPU memory limit on that card. [Mac hardware and software](machine-groups.md) lists the Mac configurations. The M3 Ultra also had routine background activity.

The CUDA settings used stochastic gradient descent for segmentation (learning rate 0.001) and ResNet-50 (0.05). Detection used AdamW with learning rates of 0.0001 for DETR, 0.00001 for its backbone and 0.00005 for YOLOS-Ti. Two-card ResNet-50 used Gloo and per-card BatchNorm statistics.

We checked the COCO result files against configurations, step counts and launch records. Several dual-GPU detector runs had invalid internal wall timers. All cloud COCO rows therefore use the outer process timestamps from the first attempt to the final successful exit. The tables include the FP32 runs selected after short trials, with one row per configuration. They omit short probes and incomplete epochs.

[English handbook](README.md) · [Project home](../../README.md)
