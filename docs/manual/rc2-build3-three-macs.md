# Independent three-Mac acceptance of RC2 Build 3

**Conditional pass on the tested pool, 22 December 2026.** The third Mac improved steady training throughput by **11.19%** over the pair. The pair delivered the first complete result **15 min 56 s earlier**. These are observations of one full epoch per topology. Build 4 has [its own verification record](rc2-build4.md).

[Operator procedure](../three-mac-acceptance/README.md) · [Rank metrics CSV](rc2-build3-ranks.csv) · [Eleven findings and retests](rc2-build3-issues.md) · [Separate M3-led study](rc2-build3.md)

## Provenance and scope

The RC2 Build 3 wheel had SHA-256 `2d74380be368701519cc95fba4a14dd00072a976a47559f9b5c4dc3aefbfcc01`. The same wheel and lock went into clean native arm64 Python 3.11.9 environments. Torch 2.7.1, torchvision 0.22.1, cloudpickle 3.1.2, NumPy 2.2.6 and Pillow 11.3.0 were installed from a local mirror. MPS CPU fallback was disabled. All three doctor checks returned 4.0. The ordinary loop completed three updates using the supplied pool. A prepared job additionally manages data, placement, receipts and recovery. The user still supplies the model and data, secures the routes and decides when to retry.

| Role | Chip | CPU / GPU cores | Unified GiB | macOS | Initial minimum real free |
|---|---|---|---:|---|---:|
| A, coordinator and replica | M2 Ultra | 24 / 60 | 192 | 27.3 | 78.03% |
| W1 | M2 Ultra | 24 / 60 | 192 | 27.3 | 73.95% |
| W2 | M2 Max | 12 / 38 | 96 | 27.4 | 56.41% |

A connected to each worker over a dedicated Thunderbolt bridge route. W2 could reply but its reverse SSH login stopped at host-key verification. Coordinator rotation remains open. The operator used the unmodified wheel commands with the default auto cache policy. No extra training launcher, external scheduler or model service ran the workload. No manual split, loss merge, weight change, manual purge or relaxation of limits was used.

## First separate the small correctness workload

A directory prefix of 128 JPEGs across three classes used the stock 10,000-output ResNet-50, FP32 SGD, seed 197, batch 8 and per-step audit. Every topology processed all 128 samples in 16 updates and verified its own checkpoint. Each topology had a new probe.

| Topology | Calls per update by rank | Images by rank | Train s | Managed fit s | Images/s | Coordinator wait | Final loss |
|---|---|---|---:|---:|---:|---:|---:|
| A | 2+2+2+2 | 128 | 12.88 | 24.96 | 9.94 | ~0% | 10.873384 |
| A + W1 | 3+2 / 2+1 | 80 / 48 | 37.99 | 51.78 | 3.37 | 63.11% | 20.501905 |
| A + W1 + W2 | 2+2 / 2+1 / 1 | 64 / 48 / 16 | 39.45 | 53.47 | 3.24 | 62.17% | 5.116635 |

The small task favored A. The pair finished five layouts and 40 probe updates. The operator saw 4.4 seconds left out of 120 near the end. The low end of the faster 6/2 interval beat the high end of 5/3 by only about 1.20%, below the configured 2% gain requirement. The pair retained 5/3. The three-Mac probe finished six layouts and 48 updates under its 240-second budget. These measurements do not qualify an epoch.

## One complete epoch per topology

The same coordinator ran A, then A + W1, then A + W1 + W2 on the local iNaturalist 2021 train_mini set. The jobs used stock ResNet-50, 10,000 classes, FP32, SGD, seed 197, batch 1,280. The probe identities agreed on workload, inputs, code, environment and initial model. Each run continued past 64,000 samples at update 50. There were no fit retries. A single run per configuration gives no estimate of run-to-run variability.

| Topology | Training s | Training images/s | Fit s | Fit images/s | First sync to fit exit | Final loss |
|---|---:|---:|---:|---:|---:|---:|
| A | 2,985.61 | 167.47 | 2,999.12 | 166.72 | 63m34s | 8.954190 |
| A + W1 | 2,119.05 | 235.95 | 2,134.31 | 234.27 | 49m00s | 9.020784 |
| A + W1 + W2 | 1,905.81 | 262.36 | 1,921.25 | 260.25 | 64m56s | 8.904674 |

Training rates use all 500,000 images. The pair gained 40.89% and three Macs gained 56.66% against A. Adding W2 saved **213.24 training seconds** or **213.06 managed fit seconds**. The last column is a training loss on the last batch. Validation accuracy and convergence were not measured.

| Topology | First sync s | Env s | Successful probe s | Fit terminal wall s | Sum of those commands s | Continuous span s |
|---|---:|---:|---:|---:|---:|---:|
| A | 560.13 | 0.21 | 201.03 | 2,999.81 | 3,761.18 | 3,814 |
| Pair | 541.87 | 0.54 | 203.73 | 2,135.26 | 2,881.40 | 2,940 |
| Three | 582.47 | 0.91 | 190.06 | 1,922.20 | 2,695.64 | 3,896 |

Managed fit includes child startup and teardown. The terminal span starts with the first sync and ends on fit exit, within about a second. It excludes lab installation, generation and later analysis. Build 3 operators recorded wall times separately. The three-Mac path also spent 51.55 s on a failed probe and 94.19 + 0.91 s repeating sync and environment checks. The 1,082 s from failed probe exit to retry start contains checks and operator delays. Do not add this interval again. Repeated scans reused the verified files. No evidence attributes memory recovery to sync.

When data and preparation can be reused, compare the remaining training time saved per epoch against the actual additional setup and failure costs. This first run left a 956 s deficit versus the pair. At an unchanged saving of about 213 s per additional epoch and zero extra overhead it would take five more epochs to recover it. This is arithmetic only. No six-epoch run was measured.

## Capacity and measured layouts

The qualification budget was 600 s. The 60% physical ceiling required 38.4 GiB of real free on W2. In its failed preflight the minimum was 37.64%, **2.26 GiB short**. Health was ready. The auto request returned `permission_denied` with exit 1. Free changed from 39,021,903,872 to 39,054,376,960 bytes, inactive from 42,447,224,832 to 42,447,421,440 and speculative from 1,648,738,304 to 1,648,721,920. The free change cannot be credited to a refused request. Six layouts failed before the first physical call. Zero updates completed and 563.9 s remained. Strict inspection rejected the plan.

After waiting and rechecking, the operator retried the unchanged job in a new directory. Minimum real free reached 62.29% and the system request was skipped. Four layouts qualified and two were rejected. The measured plan had the highest throughput and the smallest wait among the four. These are historical observations, never required settings.

| Trial | Shards A / W1 / W2 | Physical widths | Probe images/s | A wait s | W2 peak or excess |
|---|---|---|---:|---:|---|
| 1 | 560 / 480 / 240 | 280 / 240 / 120 | 254.65 | 1.030 | 54.53% |
| 2 | 560 / 464 / 256 | 280 / 232 / 128 | 262.59 | 1.000 | 56.22% |
| 3 selected | 576 / 448 / 256 | 288 / 224 / 128 | 269.96 | 0.826 | 55.27% |
| 4 | 528 / 480 / 272 | 264 / 240 / 136 | 255.20 | 1.338 | 57.18% |
| 5 | 512 / 448 / 320 | 256 / 224 / 160 | — | — | 1.37 GiB over |
| 6 | 512 / 432 / 336 | 256 / 216 / 168 | — | — | 1.24 GiB over |

The selected full-gradient arrivals averaged 3.612 / 4.438 / 4.183 s. Peak occupancy was 36.44 / 38.01 / 55.27%. A alone selected width 256 over 320 and 384. The pair chose 768 / 512 at independent widths 256 / 100, 239.22 probe images/s, 0.458 s mean wait. Its three rejected trials exceeded the ceiling by 2.27 GiB on W1, then 3.14 and 3.12 GiB on A. Raising every node to the same utilization was never a goal.

## Rank contribution and memory

| Rank | Images | Calls | Mean GPU | DRAM GB/s | Peak process GiB | Peak tensor / driver GiB | Min real free | Full arrival / subsequent wait, summed s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Solo A | 500,000 | 1,954 | 94.59% | unknown | 27.4 | 21.2 / 25.7 | 51.65% | 2,963.65 / 0.00 |
| Pair A | 300,160 | 1,177 | 86.18% | 243.79 | 32.3 | 21.1 / 26.5 | 53.91% | 1,862.04 / 184.92 |
| Pair W1 | 199,840 | 2,339 | 64.71% | 176.75 | 19.1 | 8.6 / 14.7 | 55.72% | 2,044.68 / 2.29 |
| Three A | 225,140 | 787 | 70.99% | 259.62 | 37.5 | 23.7 / 29.6 | 55.96% | 1,462.59 / 300.42 |
| Three W1 | 174,860 | 782 | 49.41% | 245.34 | 40.3 | 18.3 / 33.9 | 51.30% | 1,761.44 / 1.58 |
| Three W2 | 100,000 | 782 | 46.76% | 147.76 | 17.3 | 10.6 / 12.7 | 35.93% | 1,680.03 / 82.99 |

See the [six rank rows](rc2-build3-ranks.csv) for raw units, loader, forward, backward and transfer times. Empty fields mean unavailable or local. GB/s uses decimal bytes. All 391 solo DRAM intervals were missing. The pair and triple had no missing DRAM intervals. RAM, process, tensor and driver maxima overlap and can occur at different times. Each remote exchanged about 68.915 GB outbound and 68.916 GB inbound. W2 required 6.29 ms of MPS work per image versus 4.08 / 4.01 on A / W1. W1 had the latest cumulative arrival. GPU occupancy alone cannot predict throughput or identify an optimum.

Across 599 / 852 / 1,141 fit samples, 5,722 online node readings were thermally nominal at pressure level 1 with zero compression and swap counters. Pending readings were excluded. Samples leave gaps in time. Forty-six of 47 cache readings across the study reported headroom. The other request was refused.

W2 fell below 40% free in 202 updates starting at update 131 and continuously from 229 to 391. Peak occupancy was 64.07% at update 368. The 60% qualification ceiling and 65% fit soft line serve different stages. The hard floor is strictly more than 20% real free. Inactive and speculative bytes grant no capacity. W2 made two approach trims and 386 target trims for 14.833 s in total, about 0.78% of training. Requests can repeat in one update. These timings establish neither reclaimed bytes nor net time saved. No other rank reported such trims.

## What the scheduler saw

Mean per-update arrival spread was 0.479 s on two Macs and 0.773 s on three. Mean coordinator wait was 0.473 and 0.768 s, or **8.73% and 15.77%** of training. Gradient merge averaged 0.080 and 0.185 s. The arrival clock ends after the complete gradient payload. A ready notification occurs earlier.

| Topology | After update 5 at 6,400 | After update 10 at 12,800 | Median gap s, before → trial | Median wait s | Median step s |
|---|---|---|---|---|---|
| Pair | 768/512 → 800/480 | Back to 768/512 | 0.534 → 0.288 | 0.534 → 0.258 | 5.214 → 5.402 |
| Three | 576/448/256 → 604/420/256 | Back to 576/448/256 | 0.716 → 0.497 | 0.716 → 0.495 | 4.574 → 4.641 |

Build 3 exported the trigger `wait`. The decision below is reconstructed from the first and second five rows of each steps CSV and the tagged balance rule. Both median gaps improved by more than 5%. Median step times worsened by about 3.60% and 1.48%, beyond the 1% gate. At those medians the implied rates fell from 245.49 to 236.96 and from 279.85 to 275.78 images/s. Arithmetic mean spreads moved differently, 0.495 → 0.599 and 0.713 → 0.761 s. The controller uses medians. No other layout is proven superior.

Widths stayed fixed. At update 6 the three ranks ran 288+288+28 / 224+196 / 128+128. Rollback changed future allocations only. All three CSV ledgers have contiguous rank intervals, 390 denominators of 1,280 and one of 800 over [499200, 500000). The final calls were 256+256+256+32, 256+224 / 100+100+100+20, and 288+72 / 224+56 / 128+32. Update 274 crossed 350,000, 275 was periodic and 391 combined final and boundary triggers. Each final slot verified against its own ledger.

| Run | Final checkpoint SHA-256 |
|---|---|
| A | `2a55af5f8da4219e92a37c874e30b633aed20b6736053c512c9b00925939e0b2` |
| Pair | `cdc028a372f0afb7eef0158eba581d096f28e050b60b6830c292144f007c3aba` |
| Three | `ef29b8689be5c95dda7b604e6f5369da76b03cffa72e3db762fd56b5fcec492a` |

## Numerical scope

The 16-update exact audit across topologies failed from update 1 for calls, call inputs, loss, gradient norm and digest, BN buffers, parameters and optimizer. The first-difference report did not identify a global-order or denominator discrepancy. An uninterrupted repeat of the same three-Mac layout matched every audited update.

The three topologies each ran six serial-versus-distributed one-update controls. Each used selected calls, matched 2+2+2+2 and a 2+2+2+1 tail, with both local training BN and frozen running statistics while retaining affine gradients. All **18** passed exact discrete, ordering, input and denominator checks and the original floating L2 and maximum limits of `1e-6 + 1e-5 × reference norm`. In the selected three-rank training BN case both losses were 9.3016062975. Gradient L2 error was 1.3094e−5 against 2.8050e−3, maximum error 1.9073e−6 against 1.9618e−4, and BN buffer L2 error 2.1061e−5 against 3.1926e−3.

Changing just the serial physical calls on A shifted training BN loss by 0, −0.05943501 and −0.00779760 versus the common layout. Freezing statistics reduced those shifts to 0, 9.54e−7 and 4.77e−7. Local BN sees its physical input and updates running state on each call. Ordered sharding and a correct global denominator cannot restore a different set of BN statistics. This explains a mechanism without attributing all divergence to it. Neither synchronized BN nor long-term equivalence follows from these tests.

On A and W1, retained graphs and replay covered 8, 23 and 24 rows. Six checks included input and parameter gradients, buffers and one AdamW update. Maximum gradient error was about 2.98e−8. Unsafe training BN replay was rejected without state mutation. Whole-batch training BN updated once. Full-epoch replay cost and memory savings remain unmeasured.

All three [native fixture runs](../../lulouchi/misc/mps-native.md#independent-rc2-build-3-observations) returned 1 with seven failures and a mask mismatch each. Local workarounds apply only to checked operators and layouts. Passing a ResNet-50 control leaves these platform failures open.

## Recovery and remaining limits

| Exercise | Intervention, evidence and limit |
|---|---|
| Elastic trial | After waiting at step 6, cursor 48, an operator switched W2 from off to auto. Probing and readiness led to 6/1/1 at step 21, cursor 168. At step 27, cursor 216, gain −2.71% with 2.79% noise led to reversal to 5/3. The 48 trial visits stayed committed. The pair finished 768 visits in 96 updates. W2 never reached admitted state. |
| Fixed three-Mac link | Only the dedicated W2 training connection was interrupted. One retry restored step 8, cursor 64 from live cursor 72, replaying eight images. Management access survived. All 16 updates matched the control and the final 64/48/16 ledger verified. |
| Manual coordinator interruption | A separate fit resumed in place at step 8, cursor 64. Previous cursor was also 64. All 16 committed updates matched the uninterrupted run. |
| Independent pause | A separate adaptive fixture paused at step 19, cursor 228, writer inactive. Placement was rechecked. It finished 960 visits, 80 updates, batch 12 and physical sizes 6 and 12. Checkpoints 76 and 80 were retained. Increases at 44 and 64 reverted at 50 and 70. Their cause was unqualified growth. Memory pressure was not established. No tensor-by-tensor restart equivalence was checked here. |

Open items include admission, removal after admission, rejoin, candidate transport failure, actual sustained-pressure downshift and restoration, hard-stop behavior on a real device, successful system reclamation, role rotation, other pairings and held-out convergence. Do not manufacture pressure or bypass admission gates.

## Evidence index

The supplied archive and all 107 manifest entries passed SHA-256 verification. The review parsed 88 JSON files, nine HTML reports, four CSV files and one JSONL stream. It reconciled all 1,173 committed updates with the rank intervals and call sizes. The identifier for the evidence manifest is `f44b242874e30aded47d4916219d25c2a65acd2127b04b5eda02e520286b3db3`.

These are relative keys into the retained private acceptance archive. They are identifiers for independent review. No raw logs, private locations, datasets or weights accompany this appendix.

| Claim | Relative keys under the evidence root |
|---|---|
| Environment and native limits | `native/SHA256SUMS-build3`, `native/requirements.lock`, `native/native-ready.json`, `native/{A,W1,W2}.json`, `native/replay.jsonl` |
| Prefix | `short/short-fits.json`, `short/{single,pair,three}-fit.json`, `short/topologies.html`, `short/pair-probe.json` |
| Correctness | `short/{single,pair,three}-control.json`, `short/layouts.json`, `short/numerics{,-topologies,-link,-manual}.json` |
| Probe | `epoch/epoch-{single,pair,three,three-retry}-probe{,-preflight}.json`, `epoch/epoch-{single,pair,three,three-retry}.html`, `epoch/epoch-topologies.json` |
| Full epoch | `epoch/epoch-comparison.json`, `epoch/epoch-{single,pair,three}-fixed.json`, `epoch/epoch-{single,pair,three}/{summary.json,steps.csv}`, operator terminal spans in the handoff performance CSV |
| Resources | `windows/epoch-{single,pair,three}-fit.json`, `windows/epoch-three-{monitor,probe,retry-monitor,retry-probe}.json` |
| Recovery | `short/elastic{,-source,-preflight}.json`, `short/three-{link,manual}.json`, `short/recovery{,-paused}.json`, `windows/{three-link,three-manual,recovery}.json` |
