# Diagnosing a numerical difference

Start with the same initial parameters, precision, sample order, padding, labels and upstream gradient. Disable stochastic operations for an equivalence check. Compare CPU FP32 and device FP32 first, then examine mixed precision separately. Preserve a single optimizer boundary. Compare in order from counts and assignments through each loss term, output gradients, parameter gradients and the updated parameters. Stop at the first unexplained difference.

For the Public Preview, [run the combined native MPS checks](mps-native.md) first. They include the existing count and row checks below and the single-device layout, conversion and resize cases.

## Run the optional local checks

Run only on an available test device. These commands use synthetic inputs, launch local MPS work when available and write private JSON receipts. Use a new directory after a system or environment change. A cached numerical fixture cannot qualify current memory headroom.

~~~sh
CHECKS=$(mktemp -d)
python -m lulouchi.misc.mask_count "$CHECKS"
python -m lulouchi.misc.mps_linear_rows "$CHECKS"
~~~

For managed preparation select one or both under the existing job configuration and repeat `prepare env` with the verified wheel and lock.

~~~toml
[misc]
checks = ["mps_mask_count", "mps_linear_rows"]
~~~

Inspect the result from **each** host. A zero command exit may accompany `mismatch` or `mps_unavailable`. Treat `probe_error` and unavailable devices as unresolved. A matching synthetic input establishes only that particular comparison. Preserve the exact chip family, macOS and PyTorch versions, precision, shapes, check status and any applied bound in a private record. The two helpers use different identity keys, documented in [mask_count.py](mask_count.py) and [mps_linear_rows.py](mps_linear_rows.py).

## Valid pixels

**Symptom.** The training denominator disagrees with the valid labels, even though each mask has the correct shape. The earlier PyTorch 2.7.1 fixture on two Macs returned 16,909,312 for 16,909,311 valid labels. A larger intermittent overcount was reported separately. Its cause was not established by this one-count reproduction.

**Reproduce.** The fixture fills 337 masks of 224 × 224 bytes, changes a single pixel to ignore label 255, and sums the Boolean validity mask on MPS three times. The exact integer reference is `337 * 224 * 224 - 1`. That odd value exceeds the range of consecutive integers representable in FP32. This explains why a float conversion is risky. The observation alone does not locate the conversion inside a kernel.

**Mitigate.** Use `exact_count(cpu_mask, ignore)` on labels before the device transfer. It accepts H × W and N × H × W and sums integer counts one image at a time. Compare the independent registered count with the denominator used by the adapter before stepping. Sum numerators and divide by the global count for a valid-pixel mean. Averaging unequal shard means changes the objective. Preserve any application-specific ignore or weighting rule. Even a passing fixture leaves this adapter's exact CPU counting in place.

## Linear weight gradients

**Symptom.** On an earlier M2 Ultra with PyTorch 2.7.1, a 14-image YOLOS batch with a 752 × 912 canvas matched CPU assignments and had a similar forward loss. Its parameter-gradient norm reached 83,837.27 versus 22.37 on CPU. The same test matched on the M3 system. At eight images the tested M2 had relative gradient L2 error below 0.00001. See the [original observations and upstream references](README.md#full-model-qualification-at-the-measured-microbatch).

**Isolate.** For `Y = X Wᵀ` and seed `G`, the weight gradient is `Gᵀ X`. The fixture compares an MPS FP32 linear backward with that CPU product for 24,576, 38,912 and 49,152 rows, using 128 inputs, 64 outputs and a private generator seeded with 245. It reports `||g_device - g_cpu||₂ / ||g_cpu||₂`. A nonfinite result or error above 0.001 fails that shape. Failure at the smallest shape raises immediately.

**Apply the bound.** The check returns `row_limit=24576` if a larger shape fails or the detected chip is M1 or M2 with PyTorch 2.7.1 or 2.12.0. That conservative rule can apply even on `matched_fixture`. A null limit on an available device means this check imposes no extra row cap. Derive rows from the actual padded grid for every call. For patch size 16 and 101 additional tokens, the example gives `47 * 57 + 101 = 2780` rows per image. Fourteen images have 38,920 rows. The 38,912-row synthetic check is a nearby shape. The cap admits `floor(24576 / 2780) = 8` images. Use `physical_micro(requested, rows_per_sample, row_limit)` on the affected rank only. A single item above the cap raises an error. Keep the global update and normalization intact. An attention indexing budget is a separate constraint.

**Requalify.** Repeat the full-model comparison at the planned size and on the final shorter call. Check individual parameter gradients as well as their aggregate norm. The [YOLOS check](../../examples/native_training/check_followon_numerics.py) requires matching assignments, loss difference below 0.00005 and relative parameter-gradient error below 0.001. These thresholds belong to this case. A passing output-head test cannot detect all backbone errors.

## Detector losses

A detector's classification mean may weight unmatched queries while box and GIoU terms use target counts. Retain the native criterion, matching costs, class weights, auxiliary heads and term weights. Reweight each local mean by its own local-to-global denominator ratio. Preserve the criterion's handling of empty targets.

Use [detr_reductions.audit](detr_reductions.py) offline on the same outputs and targets with an ordered list of physical sizes summing to the image count. Supply the adapter's reduction and denominator functions. It checks CPU full versus MPS full, then MPS full versus the split. Inspect assignments for every head before interpreting absolute loss differences or output-gradient L2 errors. Different assignments can change the objective even if the totals look close.

**DETR assignment drift.** On a 128-image, 920-box check the CPU and MPS full batches matched. A split MPS reduction on the same outputs changed the matching in six head/image pairs on one Mac and five on the other. A small loss difference hid this change. This observation alone does not identify a Metal kernel defect.

Use the [DETR qualification](../../docs/manual/05-detr.md#step-2-verify-numerics-and-probe) on each Mac. A mismatch now leaves the report on disk and exits unsuccessfully. If necessary repeat with `--per-image-matching`. This preserves the original matcher, costs and global loss normalizers. It computes each image's assignment on CPU using only detached prediction and target fields. MPS still computes the differentiable losses and model gradients. Recheck with the same option before using it in the resident runner on both nodes. The two checks had zero remaining assignment differences. Do not assume parameter hashes will match or combine timings from different policies.

The YOLOS example checks a 1 + 3 partition, identical assignments, each absolute term difference below 0.00002 and relative output-gradient error below 0.0001. The original [DETR observations](README.md#classic-detr-on-coco-instances) cover a different model and fixture. Keep these historical values separate from acceptance thresholds for another workload. Never publish target arrays, logits, gradients or source identifiers in a diagnostic report.

[Case index](README.md) · [Transport, layout and memory](runtime.md)
