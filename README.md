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

The images, masks and annotations are not stored in this repository. The dataset accompanies a Data Descriptor that is currently under consideration at *Scientific Data*. Until the article is published, the data are available on request from the corresponding author, Yusra Abdulrahman (yusra.abdulrahman@ku.ac.ae). After publication, release v2.0 will be openly available on Figshare under a CC BY 4.0 licence, and its DOI will be added here.

## Repository contents

```text
configs/              Benchmark configuration (fresh_benchmark_514.yaml)
docs/                 Annotation guide, data access, preprocessing and validation notes
figures/              Manuscript and support figures
metadata_examples/    Schema examples and compact metadata tables
scripts/              Release building, splitting, export, training and figure scripts
splits/               Group-separated split (v2) with capture groups
src/                  Python package used by the training scripts
CHANGELOG.md          Changes in v2.0
RUNNING_THE_CODE.md   Original step-by-step instructions (v1)
REVISION_RUN.md       How to rerun every v2 experiment
requirements.txt      Python dependencies
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -r requirements.txt
```

Download release v2.0, then rerun every baseline in the Data Descriptor:

```bash
python scripts/run_revision_experiments.py \
  --release-root <B2D_v2.0> \
  --cvat-xml <B2D_v2.0>/annotations/cvat/Data16march2026_Output.xml <B2D_v2.0>/annotations/cvat/Frames_Set_1_Updated_24042026.xml \
  --results-dir results
```

Add `--quick` for a short check that everything runs. Finished runs are skipped if the command is restarted.

## Rebuilding the release from the polygons

| Step | Script |
|---|---|
| Masks and counts from CVAT polygons | `scripts/build_masks_from_polygons.py` |
| Per-berry table (small and duplicate flags) | `scripts/build_instance_table.py` |
| Group-separated split | `scripts/group_split.py` |
| COCO and YOLO export | `scripts/export_coco_yolo_from_polygons.py` |
| Release folder | `scripts/assemble_release_v2.py` |
| Figures | `scripts/make_revision_figures.py`, `scripts/make_v2_overview_figures.py` |

## Citation

Please cite the accompanying Scientific Data Data Descriptor and the dataset DOI after publication.
