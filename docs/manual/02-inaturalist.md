# 2. First real dataset with iNaturalist 2021

Start after the [Build 3 install](01-commands.md#install-and-verify). Keep the active venv, `LAB`, `WHEEL`, `LOCK` and disabled MPS CPU fallback. **For three Macs use the [single complete walkthrough](../three-mac-acceptance/README.md) instead of running both tutorials.** It creates all three topologies in one directory.

## Step 1. Download and verify the prefix

Use your existing `train_mini` directory. A local archive and a network prefix are [other input options](../inaturalist/README.md#3-download-the-128-image-prefix). The generator takes 128 JPEGs and writes a checksum list. Nothing changes in your source directory.

~~~sh
cd "$LAB"
export SHARED=/Users/Shared/lulouchi-rc2-test/objects
export INAT_TRAIN=/absolute/path/to/train_mini
lulouchi prepare workspace "$INAT_TRAIN" --scan
~~~

## Step 2. Generate a local job

~~~sh
lulouchi prepare init local-case --images "$INAT_TRAIN" --workspace "$SHARED" --audit-numerics
cd local-case
shasum -a 256 -c prefix-sha256.txt
~~~

Expect 128 successful entries. Review `workload/model.py`. It defines torchvision ResNet-50, 10,000 classes, crops, normalization, cross-entropy and SGD. The command writes `job-single.json` with logical batch 8. The audit adds per-update digests, disables dynamic balancing for the short numerical run and checkpoints every four updates.

## Step 3. Qualify the shard plan before fitting

~~~sh
lulouchi prepare all job-single.json --wheel "$WHEEL" --requirements "$LOCK" --run-dir runs/single-probe
lulouchi inspect preflight runs/single-probe --expect-nodes 1
lulouchi inspect probe --require-complete runs/single-probe --expect-nodes 1 --html receipts/single.html
lulouchi train fit job-single.json --run-dir runs/single-fit
lulouchi inspect fixed runs/single-fit --expect-nodes 1 --expect-samples 128 --expect-updates 16
~~~

Stop on a failed command or partial qualification. The wheel stages verified inputs, builds the environment, runs native MPS qualification, and records per-Mac preflight decisions with auto. Check `checkpoint_verified`, row coverage and physical calls. A local result of `[4, 4]` represents two forwards contributing to one optimizer update.

## Step 4. Replay the run

~~~sh
lulouchi train monitor --run-dir runs/single-fit --mode replay
~~~

Verify the final count and loss. Stop the foreground monitor with Control-C.

## Step 5. Run the same setup on two Macs

Follow the [route checks](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs) for W1. Set `WORKER1`, `SOURCE1` and `PY1` to the verified literal SSH destination, local bind IP and absolute worker interpreter. Use an identical writable `SHARED` path on both disks. Use the default bridge or add `--interface` to `prepare init`.

~~~sh
cd "$LAB"
lulouchi pool write pool.toml --worker W1 "$WORKER1" "$SOURCE1" "$PY1"
lulouchi pool list pool.toml
lulouchi prepare init paired --pool pool.toml --images "$INAT_TRAIN" --workspace "$SHARED" --audit-numerics
cd paired
shasum -a 256 -c prefix-sha256.txt
cmp ../local-case/prefix-sha256.txt prefix-sha256.txt
lulouchi prepare all job-pair.json --wheel "$WHEEL" --requirements "$LOCK" --run-dir runs/pair-probe
lulouchi inspect preflight runs/pair-probe --expect-nodes 2
lulouchi inspect probe --require-complete runs/pair-probe --expect-nodes 2 --html receipts/pair.html
lulouchi train fit job-pair.json --run-dir runs/pair-fit
lulouchi inspect fixed runs/pair-fit --expect-nodes 2 --expect-samples 128 --expect-updates 16
lulouchi inspect compare-fit ../local-case/runs/single-fit runs/pair-fit --expect-samples 128 --expect-updates 16
~~~

For an offline installation add `--wheelhouse /absolute/wheelhouse` on each `prepare all`. For performance continue to [full-epoch qualification](acceptance.md#qualify-the-full-epoch-layout). The pair and single can use different physical batches. Expect independent microbatch counts and complete gradient returns. Inspect numerical differences separately.

## Group A setup acceptance on two physical Macs

An empty-directory acceptance run of the preceding RC4 candidate used Python 3.11.9, PyTorch 2.7.1, MPS and the existing official 128-JPEG prefix verified against its original checksums. Both topologies completed all 16 updates and saved checkpoints. The measured pair probe selected shards 5+3 and physical microbatches 3+2.

| Topology | Committed images / updates | Training window | Images/s |
| --- | ---: | ---: | ---: |
| M3 Ultra alone | 128 / 16 | 2.47 s | 51.85 |
| M3 Ultra coordinator and M2 Ultra worker | 128 / 16 | 26.84 s | 4.77 |

The prepared path stages images locally but still distributes changing parameters and gathers gradients. At effective batch 8, that design is slower for this workload. Keep this exercise for setup and replay, and use the separately measured resident-replica cases to evaluate acceleration. The timings exclude preparation and the short probe. The M3 Ultra ran with routine system and background activity. [Measurement conditions](appendix.md#measurement-conditions)

![Historical two-Mac resource replay and the final committed update](images/02-inat-pair.png)

## Comparing committed steps

See [the two-Mac verification guide](two-mac-081.md) for a self-contained speed comparison. For a bounded numerical investigation set `training.audit_numerics` to `true` on both jobs, prepare and probe again, and hold the same shard boundaries and microbatch sizes. Disable `training.dynamic_balance` for this specific control. Each physical call records `input_sha256`. Each optimizer update records the merged `gradient_l2` and a digest of tracked BatchNorm buffers under `numerics`. The feature is off by default. The revised audit adds per-example input hashes for batch-first tensor trees, a digest of all named gradients, and post-update model and optimizer digests. See the [comparison commands](two-mac-081.md#read-the-numerical-audit). It copies data to CPU and changes timing. It supports dense tensor trees and primitive leaves.

First compare manifest positions, microbatch boundaries, digests and denominators. Then find the earliest changed loss, gradient norm or buffer. Equal norms do not establish equal gradients. Compare final model and optimizer tensors independently. The default example uses local training BatchNorm. Changing microbatches changes statistics and can change the entire optimization trajectory.


Use the [controlled numerical comparisons](../three-mac-acceptance/README.md#separate-batchnorm-and-partition-effects) on the audited 128-image jobs. With one worker, omit the three-Mac control and its argument. A partial probe needs a new complete measurement before fitting.
