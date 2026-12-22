# Changelog

## v2.0 (revision for Scientific Data)

### Data release
- Dataset renamed from AerialYield-B2D to B2D-Ripe (only 23 of 514 images are aerial and the release has no yield data).
- Masks are rasterised directly from the CVAT polygons (`scripts/build_masks_from_polygons.py`). The v1 masks came from the vendor's mask export, which eroded each berry by a thin rim.
- 15 duplicate polygons removed (30,195 → 30,181 berries); small berries flagged (`scripts/build_instance_table.py`).
- COCO and YOLO exports from the polygons, one instance per polygon (`scripts/export_coco_yolo_from_polygons.py`).
- Group-separated split with 63 capture groups (`scripts/group_split.py`, `scripts/capture_groups.py`, `splits/group_split_v2.csv`).
- Release assembly (`scripts/assemble_release_v2.py`). Images are copied byte-for-byte from v1.

### Benchmark code
- Class-overlap pixels are 255 in the benchmark as well as in the release; the segmentation loss and all metrics ignore 255. (Previously, the benchmark let later classes overwrite earlier ones.)
- Saved per run: test confusion matrix, foreground-only pixel accuracy, per-class precision and recall, per-source metrics.
- New: Mask R-CNN baseline on the polygons (`scripts/train_maskrcnn_polygons.py`) and near-duplicate screen (`scripts/near_duplicates.py`).
- `scripts/run_revision_experiments.py` reruns every experiment and summarises the results; `scripts/make_revision_figures.py` and `scripts/make_v2_overview_figures.py` draw the figures.
- Speed-up: each image is decoded and resized once and kept in memory, with augmentation applied to the resized image. Data-loader workers default to 0, which avoids Windows paging-file errors.

### v2.0 reproducibility fixes (second revision)
- `scripts/run_revision_experiments.py` reads the original v1 partition from `splits/original_v1/` (or the manifest column `split_v1`) of release v2, instead of the column `split`, which in release v2 holds the group-separated split. It logs the partition sizes and stops if the v1 partition is not 360/77/77. The results in the Data Descriptor were produced with the v1 release manifest, whose `split` column is the v1 partition, and are unaffected.
- By default, the runner now trains and evaluates on the masks distributed in the release (`--masks release`); `--masks polygons` rebuilds them locally as before.
- New `scripts/verify_release_masks.py`: checks the release checksums and compares every released mask and count with the CVAT polygons, pixel by pixel.
- `scripts/build_masks_from_polygons.py`: rasterisation moved into reusable functions (`read_cvat`, `rasterise`); output unchanged.
- New `scripts/annotation_agreement.py`: recomputes `annotation_audit/agreement_summary.json` from the released files, with the class-confusion matrix of the two annotations (`validation/annotation_agreement/`).
- Inter-annotator pixel IoUs (Tables 7 and 10, Figure 8a, `agreement_summary.json`) are now computed on masks rasterised from both sets of polygons, consistent with the v2 masks; values change by 0.003 to 0.020 (over-ripe overall: 0.19, unchanged).
- Release v2.0 on figshare (https://doi.org/10.6084/m9.figshare.35249137): the vendor contact e-mail was removed from the job metadata of the three CVAT XML files (annotations unchanged), the annotation guide states that no audit disagreement was adjudicated, and the checksums were updated.

### Documentation
- `docs/annotation_guide.md`: ripeness criteria, drawing rules, QC and label limits.
