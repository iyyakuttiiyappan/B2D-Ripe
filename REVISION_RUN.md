# Reproducing the technical validation of release v2.0

This page explains how to rerun every baseline reported in the Technical Validation of the
B2D-Ripe Data Descriptor from the downloaded release v2.0. Code version: tag `v2.0` of this repository.

## 1. Set up (once)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA driver
pip install -r requirements.txt
```

The first run downloads pretrained weights (ConvNeXtV2, EfficientNetV2, Mask R-CNN and DINOv2),
so the machine needs internet access.

## 2. Download release v2.0

Download and unzip the release (DOI in `README.md`) to a folder, here called `<B2D_v2.0>`. It must
contain `dataset/`, `annotations/cvat/`, `metadata/` and `splits/`.

## 3. Verify the released masks (about 10 minutes, no GPU)

```bash
python scripts/verify_release_masks.py --release-root <B2D_v2.0> --out results/mask_verification
```

This checks every file against `SHA256SUMS.txt`, rasterises the released CVAT polygons again and
compares the result pixel by pixel with every released class mask, overall mask and semantic map. It
also checks that each semantic map equals the map rebuilt from the released class masks and that the
counts in `metadata/image_level_counts.csv` equal the number of polygons per class. It ends with
`PASS` when all 514 images have 0 mismatching pixels and 0 count differences.

## 4. Rerun the baselines

Quick check (10 to 20 minutes; 1 epoch, 12 images per split):

```bash
python scripts/run_revision_experiments.py --release-root <B2D_v2.0> --results-dir results --quick
```

Full run (roughly 6 to 10 hours on one GPU):

```bash
python scripts/run_revision_experiments.py --release-root <B2D_v2.0> --results-dir results
```

If it is interrupted, start the same command again; finished runs are skipped. Start from an empty
`outputs/revision/` folder if you change `--masks` or the split options between runs.

### Which data each experiment uses

- **Masks.** By default (`--masks release`) every model is trained and evaluated on the masks
  distributed in the release (`dataset/masks_binary`, `dataset/masks_overall`,
  `dataset/masks_semantic`). The script first runs `verify_release_masks.py` (step 3) and logs the
  number of mismatching pixels, which should be 0. `--masks polygons` instead rebuilds the masks
  locally from the CVAT polygons with `scripts/build_masks_from_polygons.py`; the masks are identical.
- **Splits.** In release v2, the manifest column `split` holds the recommended group-separated split
  and the column `split_v1` holds the original v1 partition. The script reads the group-separated split
  from `splits/group_split_v2.csv` (359/78/77 images) and the v1 partition from `splits/original_v1/`
  (360/77/77 images). It logs the size of each partition and the number of images whose partition
  differs between the two (239), and stops if the v1 partition is not 360/77/77.

`results/revision_results/run_log.txt` records both checks.

### What it runs

| Experiment | Split | Seeds | Data Descriptor |
| --- | --- | --- | --- |
| Segmentation, FPN ConvNeXtV2-T | original v1, 360/77/77 | 42 | Table 6 |
| Counting, EfficientNetV2-S | original v1, 360/77/77 | 42 | Table 8 |
| Segmentation, FPN ConvNeXtV2-T | group-separated, 359/78/77 | 42, 43, 44 | Tables 6, 7, 12; Figures 8a, 9, 10 |
| Counting, EfficientNetV2-S | group-separated, 359/78/77 | 42, 43, 44 | Tables 8, 12; Figure 8b |
| Mask R-CNN on the CVAT polygons | group-separated, 359/78/77 | 42 | Table 13 |
| Near-duplicate screen (pHash and DINOv2) | group-separated, 359/78/77 | n/a | Split independence |

All segmentation runs ignore the class-overlap value 255 in the loss and in all metrics. The results
folder contains the metric tables, confusion matrices and predictions in the same form as the
`reports/` folder of the release.

## 5. Rebuild the release from the polygons

```bash
python scripts/build_masks_from_polygons.py --cvat-xml <B2D_v2.0>/annotations/cvat/*.xml --out outputs/v2_masks \
    --images-dir <B2D_v2.0>/dataset/images
python scripts/export_coco_yolo_from_polygons.py --cvat-xml <B2D_v2.0>/annotations/cvat/*.xml \
    --split splits/group_split_v2.csv --out outputs/v2_annotations
```

`scripts/assemble_release_v2.py` builds the release folder from these outputs. The released masks are
byte-for-byte copies of the masks written by `build_masks_from_polygons.py`.
