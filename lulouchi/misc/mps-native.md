# Native MPS failures and local workarounds

Start here if a run completes with wrong gradients, an operator rejects a layout or a single device fails before any communication. The cases below came from different PyTorch versions and chip families. The helpers are opt-in. Nothing in the training loop imports these workarounds automatically.

## Check each Mac independently

Use the installed [0.8.1 Build 2 wheel](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1) and its training dependencies including NumPy. Run in a fresh process on an idle device before opening a pool. Leave CPU fallback off so unsupported operations remain visible. Use a private, unsynced directory for the report.

~~~sh
umask 077
rc=0
env PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  nice -n 15 python -I -B -m lulouchi.misc.mps_native >native-check.json || rc=$?
printf 'native check exit %s\n' "$rc"
~~~

The [checker](mps_native.py) reuses the installed shape, count and reduction fixtures. It compares generated inputs and gradients locally. Reports contain case identifiers, software versions, layout metadata and aggregate checks. They exclude tensor contents, training files, device names and user paths.

| Exit | Meaning | Action |
| --- | --- | --- |
| 0 | The fixtures matched | Check `linear_rows.row_limit` even on success. Validate the real model at the actual physical shapes. |
| 1 | At least one native case disagreed and the narrow controls completed | Read every failed case. Apply only the relevant local action below and qualify that path. A healthy control cannot clear a failing native path. |
| 2 | Missing MPS, fallback enabled, unresolved control or unexpected exception | Stop qualification and inspect the local environment. A crash, missing JSON or any other status is also unresolved. |

Use `checks` in the JSON for the following names. With PyTorch 2.12.0 and CPU fallback off, the FP32 diagnostic returned **1** on both an M3 Ultra with macOS 27.3 and an M2 Ultra with macOS 27.2.1. The mask count, combined copy and cast, three strided loss variants, channels-last frozen BN and channels-last encoder failed. Exact CPU counting, two-stage conversion, the scoped loss, ordinary-layout controls and both resize implementations passed. The three linear fixtures matched on both devices. The M2 retained the conservative 24,576-row limit. This observation concerns the listed synthetic checks only.

The 0.8.1rc1 Build 1 pair repeated the diagnostic on PyTorch 2.7.1. Both hosts returned 1. The seven failures included `trilinear_2x` with `NotImplementedError`. The two-dimensional bilinear control passed. The mask check returned 16,909,312 instead of 16,909,311 in all three reductions. See the [Build 1 report](../../docs/manual/release-081.md#native-mps-results). Keep each workaround local to the affected operation. The ResNet-50 exercise does not validate unrelated interpolation or detection paths.

### Independent RC2 Build 3 observations

Each of two M2 Ultras and one M2 Max on PyTorch 2.7.1 returned exit 1. Seven cases failed on each Mac. Three Smooth L1 layouts with strided or expanded inputs failed in forward. Frozen channels-last BatchNorm failed in backward and the encoder gradient check disagreed. The fused copy and cast and 2× trilinear resize also failed. Three mask reductions rounded 16,909,311 to 16,909,312. All three Linear sizes matched. Keep the conservative row bound where the fixture reports it.

Qualify the specific input and gradient path after any change. Materialize only the two loss operands when needed. Test NCHW through the affected frozen block, split the copy from conversion and count exactly on CPU when explicitly selected. The successful bilinear control has different dimensionality from volume interpolation. A model requiring trilinear needs a separately checked implementation. Keep fallback disabled. The [controlled evidence](../../docs/manual/rc2-build3-three-macs.md#numerical-scope) separates these native failures from distributed statistics.

## Wrong gradients or denominators

**Mask count.** `mask_count` compares three Boolean sums with 16,909,311. Earlier PyTorch 2.7.1 runs and both Build 5 device checks above returned 16,909,312. A separate intermittent larger discrepancy remains unexplained. A one-count error changes both the mean and its backward multiplier. Preserve the original integer label mask on CPU. Use `from lulouchi.misc.mask_count import exact_count` then `units = exact_count(cpu_mask, ignore)` before transfer. Sum exact units across shards and compare with the independent registered denominator before updating. Keep this policy even when the synthetic mask passes. [Exact count procedure](numerics.md#valid-pixels)

**Linear weight gradients.** `linear_rows` compares the FP32 weight gradient with the CPU product of the transposed upstream gradient and input. A historical M2 Ultra case had almost the same loss and assignments with parameter-gradient norms of 83,837.27 versus 22.37 on CPU. The optional check tests 24,576, 38,912 and 49,152 reduction rows. The affected device rule can return a 24,576-row limit after a passing fixture. Apply `physical_micro` on that rank using the actual padded token count, keep the logical batch unchanged and compare full-model gradients at that width and its tail. A failed smallest case gives no qualified width. [Row limits and full-model comparison](numerics.md#linear-weight-gradients)

**Silent channels-last drift.** `encoder_channels_last` can finish forward and backward while its input gradient differs from the CPU FP32 reference. Check `encoder_nchw` with identical parameters and seeds. Isolate the first discrepant layer in the convolution, frozen BN, pooling and projection chain. Keep the affected region in ordinary layout until both the input and parameter gradients pass and the updated state agrees. The combined failure alone cannot identify which kernel caused the drift. A forward loss comparison alone cannot qualify a shape.

## Two independent stride failures

**Frozen BatchNorm backward.** A single Mac can fail in `NativeBatchNormBackward0` on channels-last storage even when affine gradients are disabled. Compare `frozen_bn_channels_last` with `frozen_bn_nchw` for the same evaluation buffers and differentiable input. If the latter passes, keep this affected backbone and its input in ordinary layout. Set the format before wrapping the encoder or constructing the optimizer. Preserve the intended BN mode when the rest of the network enters training.

~~~python
encoder.to(device="mps", memory_format=torch.contiguous_format)
x = x.to(device="mps", memory_format=torch.contiguous_format)  # four-dimensional input
~~~

Keep the running statistics fixed for this diagnostic. Check the gradient into the preceding operation. A contiguous-format workaround cannot establish that the native channels-last path is fixed.

**Smooth L1 after gather.** Gathering can produce ordinary dense rows and a subsequent `[:, :4]` slice can still have stride `[5, 1]`. An expanded target can have stride `[0, 1]`. Compare all four `smooth_l1_copy_x*_y*` cases. In the observed failure copying one operand was insufficient. Use the optional helper just at this loss site for matching shapes, or materialize both operands there. Keep the original beta, reduction and global denominator.

~~~python
from lulouchi.misc.mps_native import smooth_l1_loss
loss = smooth_l1_loss(prediction[:, :4], target, beta=beta, reduction=reduction)
~~~

`scoped_smooth_l1` checks the helper on noncontiguous operands. For an intentionally broadcast target, first make the intended expansion explicit without changing its weights. Recheck the gradient into the entire gathered tensor, including unused columns. Trace [layout boundaries](runtime.md#layout-boundaries) to distinguish a new caller view from the transport. Avoid a pool-wide layout rewrite.

## Unsupported conversions and operators

**Calibration copy and cast.** A combined `mean.to(device="cpu", dtype=torch.float64)` can attempt a device-side float64 conversion and raise `TypeError`. Compare `combined_copy_cast` with `cpu_then_double`. Compute the local moments in supported precision, move to CPU first, then convert there. Keep the intended sample weighting and variance estimator. Cast results to the original buffer dtype on CPU before moving them back. Verify the running mean, variance and count. Calibration only updates evaluation statistics.

~~~python
from lulouchi.misc.mps_native import cpu_double
mean64 = cpu_double(mean.detach())
variance64 = cpu_double(variance.detach())
# For a finalized CPU statistic and its matching buffer
with torch.no_grad():
    buffer.copy_(final_stat.to(dtype=buffer.dtype).to(buffer.device))
~~~

**Three-dimensional resize.** A PyTorch 2.7.1 M3 Ultra run stopped before its first update because native trilinear upsampling was unavailable. Try the native path first on the target runtime. Compare `trilinear_2x` and `bilinear_2x` for a generated volume and identical output gradient. Only for nonempty FP32 NCDHW data, all three spatial axes doubled and `align_corners=False`, the optional [two-pass implementation](mps_resize.py) can replace that operation.

~~~python
from lulouchi.misc.mps_resize import trilinear_2x
upsampled = trilinear_2x(volume)
~~~

It resizes each depth plane, then interpolates depth at each spatial index. It needs additional temporary storage. The historical 2 × 3 × 5 × 7 × 9 check against CPU native interpolation had maximum absolute forward and input-gradient differences of 4.77e-7 and 1.43e-6. Check both on your own shapes before use. Never infer support for other scale factors, precision modes or corner conventions.

## Capacity and compatibility checks

These are operating limits and recovery actions. Deliberately provoking an allocation failure is outside the numerical checker.

- **Shape and index limits.** An invalid buffer size or a 32-bit indexing limit can occur with free memory left. For dense self-attention estimate `batch * heads * tokens**2` from the actual padded canvas. One earlier workload reserved 70% of the signed 32-bit index range as its maximum element budget. That example is independent of physical memory targets and the linear row check. Choose an explicit budget appropriate to the kernel. The generic pool cannot infer token dimensions. A single item over either bound requires requalification.
- **Allocator limits.** Check the configured per-process budget, the device's recommended working set and both allocator watermarks before startup. Keep an explicit low watermark at or below its high watermark. Leave safety limits enabled. Read physical free, inactive and swap separately from live tensors and driver bytes. A job-local cache trim can lower driver use while inactive pages rise. See [memory decisions](runtime.md#memory-decisions).
- **Failed Metal command buffers.** Stop on an execution failure even when Python has returned or a softer pressure warning occurred first. Check job-owned controller and worker stderr for command-buffer failures or an interactivity warning. Discard the incomplete trial and any unverified update. Resume from the last verified checkpoint in a fresh job only after investigating shape, pressure and allocation limits. Verify the recorded cursor before counting a retried step.
- **Validation pressure.** An earlier run completed training and then hit a validation guard. Verify the final checkpoint and run validation separately at a safe shape. Account for both phases. A completed training cursor alone cannot certify validation.
- **BF16.** The current gate requires supported MPS autocast, macOS 14 or newer, FP32 parameters and a real BF16 matrix result on each Mac. If the gate fails, reopen consistently in FP32. Compare mixed-precision gradients separately. The FP32 checks above cannot certify mixed precision.

~~~python
from lulouchi.misc.mps_linear_rows import physical_micro
from lulouchi.misc.mps_native import attention_micro

width = physical_micro(requested, tokens, row_limit)
# Only for a measured dense-attention case using this historical element budget
width = attention_micro(width, heads, tokens, element_budget=7 * (2**31 - 1) // 10)
~~~

## Check the training semantics separately

If standalone MPS checks pass, look at [global pairs and BN buffers](runtime.md#replay-and-running-statistics), [compact parent storage](runtime.md#backing-storage) and [rank participation](selection.md). Local loss normalization, double updates to running buffers and out-of-order shards change the computation even on a correct backend. A raw transport receipt does not certify model numerics. Compare identical initialization, ordered examples, outputs, input and parameter gradients, buffers and one optimizer step across the original and selected layouts. Test the short tail too.

[Case index](README.md) · [Layout fixtures](mps_layout.py) · [Two-Mac replay comparison](replay_check.py)
