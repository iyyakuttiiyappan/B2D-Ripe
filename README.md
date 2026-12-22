# B2D-Ripe

**B2D-Ripe** is a greenhouse blueberry ripeness dataset with RGB images, five-stage ripeness annotations (polygons, masks, COCO/YOLO) and image-level berry counts. **B2D means BlueBerry Dataset; Ripe refers to the ripeness-stage labels.**

Release v1 was published as AerialYield-B2D, after the research project that funded the work. The dataset was renamed in v2 because only 23 of the 514 images are aerial and the release contains no yield data. The 514 images come from close-range smartphone photographs, handheld video frames and drone video frames; the source of every image is recorded in the manifest.

## Dataset summary (release v2.0)

- RGB images: 514 (424 smartphone, 67 handheld video frames from 2 videos, 23 drone frames from 8 videos)
- Annotated berries: 30,181 CVAT polygons (v1 listed 30,195; 15 duplicate polygons were removed in v2)
- Ripeness stages: `green_immature`, `pale_pink`, `pink_turns_purple`, `fully_ripe`, `over_ripe`
- Recommended split: group-separated, 359 / 78 / 77 images in 63 capture groups (`splits/group_split_v2.csv`)
- Tasks: semantic segmentation, instance segmentation, detection, berry counting, ripeness-distribution analysis

See `CHANGELOG.md` for what changed from v1.

## Data access

The images, masks and annotations are not stored in this repository. Release v2.0 is openly available on Figshare under a CC BY 4.0 licence: https://doi.org/10.6084/m9.figshare.35249137. Every file is listed with its SHA-256 checksum in `SHA256SUMS.txt` of the release.

## Repository contents

```text
configs/              Benchmark configuration (fresh_benchmark_514.yaml)
docs/                 Annotation guide, data access, preprocessing and validation notes
figures/              Manuscript and support figures
metadata_examples/    Schema examples and compact metadata tables
scripts/              Release building, splitting, export, training and figure scripts
splits/               Group-separated split (v2) with capture groups
src/                  Python package used by the training scripts
validation/           Mask verification and annotation-agreement outputs for release v2.0
CHANGELOG.md          Changes in v2.0
RUNNING_THE_CODE.md   Original step-by-step instructions (v1)
REVISION_RUN.md       How to verify the released masks and rerun every v2 baseline
requirements.txt      Python dependencies
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -r requirements.txt
```

Download release v2.0, check that its masks match the polygons, then rerun every baseline in the Data Descriptor:

```bash
python scripts/verify_release_masks.py --release-root <B2D_v2.0> --out results/mask_verification
python scripts/run_revision_experiments.py --release-root <B2D_v2.0> --results-dir results
```

Add `--quick` to the second command for a short check that everything runs. Finished runs are skipped if the command is restarted.

The runner trains and evaluates on the masks distributed in the release and reads the two splits from the release: the recommended group-separated split from `splits/group_split_v2.csv` (manifest column `split`) and the original v1 partition from `splits/original_v1/` (manifest column `split_v1`). See `REVISION_RUN.md` for details.

## Rebuilding the release from the polygons

| Step | Script |
|---|---|
| Masks and counts from CVAT polygons | `scripts/build_masks_from_polygons.py` |
| Check released masks and counts against the polygons | `scripts/verify_release_masks.py` |
| Per-berry table (small and duplicate flags) | `scripts/build_instance_table.py` |
| Group-separated split | `scripts/group_split.py` |
| COCO and YOLO export | `scripts/export_coco_yolo_from_polygons.py` |
| Release folder | `scripts/assemble_release_v2.py` |
| Figures | `scripts/make_revision_figures.py`, `scripts/make_v2_overview_figures.py` |

## Citation

Please cite the accompanying Scientific Data Data Descriptor and the dataset (https://doi.org/10.6084/m9.figshare.35249137).
