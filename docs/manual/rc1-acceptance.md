# Upgrading a 0.7 training job to rc1

These checks used the 0.7.0rc4 examples on an M3 Ultra and an M2 Ultra with separate Python 3.11.9 environments, PyTorch 2.7.1 and TorchVision 0.22.1. The checks used candidate wheels during rc1 development. CPU fallback was disabled. See the [installation guide](01-commands.md) and [acceptance checklist](acceptance.md).

| Case | What was checked |
| --- | --- |
| [Starter](01-commands.md#run-on-one-mac) | The original and current loops printed the same losses on one and two Macs for all three updates. |
| [iNaturalist](02-inaturalist.md) | Both runs committed all 128 JPEGs in 16 updates and saved checkpoints. Use the current inspector to read the selection metadata. |
| [FashionMNIST](03-fashion.md) | The original 64-image reader ran locally and with two shards. Both reading modes completed. A separate prefetch check exercised the native memory guard and restored a reduced worker width. |
| [COCO LR-ASPP](04-coco.md) | Both reading modes completed on the pair. The verifier exercised a selected layer while BatchNorm stayed local to the full batch. |
| [DETR-R50](05-detr.md) | The original matcher changed assignments when split. The optional per-image CPU matcher preserved them on both machines. |
| [YOLOS-Ti](06-vit.md) | The numerical checks and four-step commands completed on both single machines and the pair. |

A prepared iNaturalist run exposed a stale meter reading after a long gradient wait. The corrected coordinator [accounts for the wait in the current update](../../lulouchi/misc/runtime.md#prepared-fit-stops-after-waiting-for-a-worker). The successful repeat used a fresh environment, probe and run directory. The 128-image check was slower on the pair. This exercise verifies setup and coverage.

All cases here are bounded checks. Historical full-epoch performance figures belong to their original releases. These checks establish neither a general speedup nor multi-day stability.

## Measured windows

The two detector probes used the same ordered image digests at each step for each topology. The training rate includes all four updates. End-to-end includes startup and shutdown. Each ratio compares the pair with the faster of the two single Macs on the same measure.

| Case | Images | Training images/s, M3 / M2 / pair | Pair ratio, training | Pair ratio, end-to-end |
| --- | ---: | --- | ---: | ---: |
| DETR-R50, per-image matching | 32 | 4.49 / 4.13 / 5.22 | 1.16× | 0.94× |
| YOLOS-Ti | 256 | 13.16 / 12.50 / 21.41 | 1.63× | 1.25× |

DETR used batch 8 and physical width 2. On the 128-image numerical fixture, both machines agreed on every assignment with the explicit matching option. Relative output-gradient L2 error for split versus full was below 7.1e-8. Cross-topology final parameter digests differed. Identical assignments do not imply identical optimizer trajectories. YOLOS used batch 64, requested width 8 and its token-based bound. Both YOLOS gradient checks passed.

The small iNaturalist exercise measured 51.76 images/s on M3 and 10.78 images/s on the pair. The three-step recovery starter completed the 8, 8, 1 tail sequence on both topologies. A normal completion does not establish fault recovery. These results do not qualify a third node or replace the historical full-epoch benchmarks.
