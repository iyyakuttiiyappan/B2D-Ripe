# Revision experiments: start here

This package reruns every experiment the reviewers asked for. Run it on the GPU machine,
then put the `revision_results` folder (or `revision_results.zip`) back into
`Downloads\blueberryData` so Claude can read it.

## What is in this folder

| Folder | Contents |
| --- | --- |
| `B2D-Ripe/` | Your code repository on a new branch, `revision-v2`, with the fixes |
| `annotations_cvat/` | The vendor's two original CVAT XML files (all 514 images, polygons) |
| `release_v2_metadata/` | New release files: per-berry instance table and counts with and without small berries |

## 1. Copy and set up (once)

Copy this whole folder to the GPU machine. In a terminal, inside `B2D-Ripe`:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux:  source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA driver
pip install -r requirements.txt
```

The first run downloads pretrained weights (ConvNeXtV2, EfficientNetV2, Mask R-CNN and DINOv2),
so the machine needs internet access.

## 2. Find your curated release folder

You need one existing folder, the curated release you built for the original submission
(`--release-root`): it contains `dataset/images/` and `metadata/dataset_manifest.csv`.
In your repo it was `outputs/scientific_data_release_514`.

The run first builds **v2 masks directly from the vendor's polygons** (about 10 minutes).
The vendor's mask images are slightly eroded: every berry loses a thin rim, about 3% of berry area
overall (roughly 1% in video frames, 4% in phone photos and 10% in drone frames). All experiments use the v2 masks.

## 3. Quick check (10 to 20 minutes)

Replace the path, then run from inside `B2D-Ripe`:

```bash
python scripts/run_revision_experiments.py --quick \
  --release-root "PATH/TO/scientific_data_release_514" \
  --cvat-xml ../annotations_cvat/Data16march2026_Output.xml ../annotations_cvat/Frames_Set_1_Updated_24042026.xml \
  --results-dir ../results
```

It should end with a line starting `Finished.` If it stops with an error, put
`../results/revision_results_quick/run_log.txt` into `Downloads\blueberryData` and tell Claude.

## 4. Full run (roughly 6 to 10 hours on one GPU; leave it overnight)

The same command without `--quick`:

```bash
python scripts/run_revision_experiments.py \
  --release-root "PATH/TO/scientific_data_release_514" \
  --cvat-xml ../annotations_cvat/Data16march2026_Output.xml ../annotations_cvat/Frames_Set_1_Updated_24042026.xml \
  --results-dir ../results
```

If it is interrupted, start the same command again; finished runs are skipped.

When it finishes, copy `../results/revision_results.zip` into `Downloads\blueberryData`.

## What it runs

| Experiment | Split | Seeds | Answers |
| --- | --- | --- | --- |
| Segmentation, FPN ConvNeXtV2-T | original 360/77/77 | 42 | R4.2: effect of the label fix alone |
| Counting, EfficientNetV2-S | original 360/77/77 | 42 | R4.2 |
| Segmentation, FPN ConvNeXtV2-T | group-separated v2 | 42, 43, 44 | R3.2, R4.4, R3.5, R2.6 |
| Counting, EfficientNetV2-S | group-separated v2 | 42, 43, 44 | R1.6, R3.6 |
| Mask R-CNN on CVAT polygons | group-separated v2 | 42 | R2.5 |
| Near-duplicate screen (pHash and DINOv2) | group-separated v2 | n/a | R3.2, R4.4 |

All segmentation runs train and evaluate on the v2 semantic masks, with 255 (class overlap) ignored.
The run log checks that the v2 semantic masks equal the masks rebuilt from the v2 class masks; that
number should be 0.

## 5. Build the v2 data release (for Figshare)

After the experiments, the v2 masks are in `B2D-Ripe/outputs/revision/v2_masks`.
To build the full v2 release folder with the usual release script:

```bash
python scripts/build_masks_from_polygons.py \
  --cvat-xml ../annotations_cvat/Data16march2026_Output.xml ../annotations_cvat/Frames_Set_1_Updated_24042026.xml \
  --out outputs/v2_release_input --images-dir "PATH/TO/scientific_data_release_514/dataset/images" --copy-images
python scripts/prepare_scientific_data_release.py --data-root outputs/v2_release_input \
  --output-root outputs/scientific_data_release_v2 --threshold 127 --force
```

Export COCO (polygons and boxes) and YOLO (boxes) per split, one instance per annotated berry:

```bash
python scripts/export_coco_yolo_from_polygons.py \
  --cvat-xml ../annotations_cvat/Data16march2026_Output.xml ../annotations_cvat/Frames_Set_1_Updated_24042026.xml \
  --split splits/group_split_v2.csv --out outputs/scientific_data_release_v2/annotations
```

Then add `../annotations_cvat/` (the polygon files), `../release_v2_metadata/` and
`splits/group_split_v2.csv` to the release before uploading it.

## What changed in the code (branch `revision-v2`)

- Class-overlap pixels are now 255 in the benchmark too (previously the later class won).
- The segmentation loss ignores 255; the test confusion matrix, foreground-only pixel accuracy,
  per-class precision and recall, and per-source results are saved.
- New: `splits/group_split_v2.csv` and the rules that built it (`scripts/group_split.py`).
- New: `scripts/build_masks_from_polygons.py` (v2 masks from polygons, 15 duplicate polygons dropped)
  and `scripts/export_coco_yolo_from_polygons.py` (COCO/YOLO from polygons).
- New: `scripts/train_maskrcnn_polygons.py`, `scripts/near_duplicates.py`,
  `scripts/build_instance_table.py`, `scripts/run_revision_experiments.py`.

The branch is committed locally in this copy only. Nothing has been pushed to GitHub.
