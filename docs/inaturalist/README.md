# First setup with iNaturalist 2021

Use the [complete three-Mac walkthrough](../three-mac-acceptance/README.md) or [Chapter 2 for one or two Macs](../manual/02-inaturalist.md). Both paths use the installed 0.8.1 Build 2 wheel. This page covers data choices and integrity. Check the [dataset terms](../../NOTICE.md) before downloading or redistributing any data.

## 1. Install Python and pair the Macs

Use native arm64 Python 3.11 at the same patch level. Check the [worker routes](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs) for each selected Mac.

## 2. Install the same release on the coordinator

Follow the [wheel verification steps](../three-mac-acceptance/README.md#2-install-and-check-mps). Keep the venv active and use local storage outside sync services. Source extraction is optional.

## 3. Download the 128-image prefix

Choose one source at `prepare init`. Use one source for every topology.

| Available input | Option | Selection |
| --- | --- | --- |
| Extracted local tree | `--images "$INAT_TRAIN"` | First 128 JPEGs in sorted class and filename order |
| Verified local archive | `--archive /absolute/train_mini.tar.gz` | First 128 regular JPEG members in archive order |
| No local data | `--download` | Stream the beginning of the [official archive](https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz) for a short setup check |

Directory and tar order may differ. Use `shasum -a 256 -c prefix-sha256.txt` from the generated case directory. The generated list proves subsequent file integrity. It cannot authenticate a downloaded archive.

## 4. Create the job and prepare the data and environments

Use [step 3](../three-mac-acceptance/README.md#3-download-data-and-generate-the-jobs). Pass the parent of the class directories, with labels such as `00000_...`. Keep inputs separate from the managed store. Preserve the original images. The managed copy lets each node read locally. Check available disk space on every machine before the first transfer.

For a full epoch prefer an existing verified extraction. If you have a verified local archive only, use a new extraction directory on the coordinator. The official training subset contains 500,000 images. Confirm availability and authorization before downloading the full archive.

~~~sh
cd "$LAB"
mkdir data
tar -xzf /absolute/train_mini.tar.gz -C "$LAB/data"
export INAT_TRAIN="$LAB/data/train_mini"
lulouchi prepare workspace "$INAT_TRAIN" --scan
~~~

## 5. Run and monitor

Use [the short procedure](../three-mac-acceptance/README.md#4-measure-the-sample-distribution-and-choose-a-topology) first. For performance use the [complete epoch profile](../manual/07-three-macs.md#run-a-fixed-three-mac-full-epoch). The same wheel stages the code, data, environments and measurements.

## 6. Verify and archive

Require 128 committed examples in 16 updates for the short exercise. Require 500,000 in 391 updates with a final 800 for the full profile. Save `inspect fixed`, `inspect epoch` and same-layout `inspect compare-audits` evidence privately. Report missing files or incomplete qualification separately. Keep original logs, machine metadata and all image content private.
