# B2D-Ripe annotation guide (release v2.0)

This guide documents how the berries in the dataset were annotated, and how to read the labels. It covers the ripeness classes, the drawing rules, the quality-control (QC) process and the known limits of the labels.

> Section 2 states the colour-based criteria for each ripeness stage as written down for release v2, from the class definitions used during annotation. All other sections are taken from the delivered annotations and the QC worksheets of the annotation vendor (Infosearch BPO).

## 1. Task

- **Tool:** CVAT (Computer Vision Annotation Tool), polygon shapes.
- **Unit:** one polygon per individual berry (instance-aware). Each polygon carries one ripeness label.
- **Scope:** every berry visible in the image, at any size, including berries partly hidden by leaves, stems or other berries.
- **No pre-labelling:** no automatic or model-generated labels were used.

## 2. Ripeness classes

| ID | Label | Display colour | Visual criterion |
|---|---|---|---|
| 1 | `green_immature` | green `#23AA46` | Skin entirely green to whitish-green; no pink or red colouring. |
| 2 | `pale_pink` | pale pink `#FF96BE` | First colour change: pink blush appears on a mostly green or whitish berry. Pink covers less than half of the visible surface. |
| 3 | `pink_turns_purple` | purple `#9B46D2` | Pink-red to purple over most of the berry, but not yet uniformly blue. |
| 4 | `fully_ripe` | blue `#2D69E6` | Uniformly blue to blue-black over the visible surface, typically with waxy bloom; no remaining pink or red. |
| 5 | `over_ripe` | orange `#D25F23` | Past ripeness: dull dark purple to black skin, typically with loss of bloom, wrinkling or softening. |

Label `0` is background and `255` marks pixels where polygons of two different classes overlap (ignored in training and evaluation).

**Borderline rule:** when a berry lies between two stages, assign the stage covering most of the visible surface.

## 3. Drawing rules

1. **Trace the visible boundary** of each berry. Do not guess the hidden outline of an occluded berry. (In five images the delivered annotation draws one berry's polygon across another; those pixels are set to 255 and ignored.)
2. **Occlusion by thin objects:** a stem, string or wire crossing a berry must not split it. Draw one polygon for the whole berry.
3. **Touching berries:** draw each berry as its own polygon, even inside tight clusters.
4. **Small and distant berries:** annotate every berry that can be identified as a berry, at any size.
5. **One label per berry:** label the berry by its visible surface.

## 4. Workflow and quality control

The vendor annotated the images in jobs of 25 smartphone photographs or 10 video frames. Each job followed this sequence: sample annotation, feedback, production annotation, QC review, output check, delivery, rework where needed and final approval.

| Item | Original annotation (514 images) | Independent audit (60 images) |
|---|---|---|
| Annotators | 15 | 6 (none worked on the original annotation) |
| QC reviewers | 6 | 3 |
| Images reviewed by QC | 514 (all) | 60 (all) |
| Images corrected after QC | 114 | see worksheet |

In the original annotation, QC corrections were recorded per image:

| QC remark | Images | Items corrected |
|---|---|---|
| Missed berries added | 91 | 371 berries |
| Polygon adjusted | 83 | 398 polygons |
| Blurred annotation removed | 7 | 20 polygons |

Source: the vendor worksheets (`Blueberry - Work Sheet.xlsx`; for the audit, `Blueberry - Work Sheet- 60 images.xlsx`). Annotator and reviewer identities are pseudonymous vendor IDs.

## 5. Independent agreement audit

Sixty images (35 smartphone photographs from 18 of the 46 smartphone capture groups, and 25 consecutive retained frames of the first handheld video) were re-annotated from the raw images by a separate team. Berries were matched between the two annotations by optimal assignment at mask IoU ≥ 0.5. All results are before any adjudication; full results are in `annotation_audit/agreement_summary.json`.

Disagreements were not adjudicated and no released label was changed as a result of the audit (0 corrections). The released polygons, masks and counts are the original QC-approved annotation, with only the 15 duplicate polygons removed. The re-annotation is released alongside it, so the 60 images can be used as doubly annotated data. `scripts/annotation_agreement.py` in the code repository recomputes `annotation_audit/agreement_summary.json` and the full class-confusion matrix of the two annotations from the released files. Pixel IoUs are computed on semantic maps rasterised from both sets of polygons (as for the v2 masks) and resized to 512 x 512.

Over-ripe disagreements are almost all with fully ripe. Of the 150 berries labelled over-ripe in the original annotation, 101 were matched in the re-annotation (36 over-ripe, 64 fully ripe, 1 pink-turns-purple) and 49, all in video frames, were not drawn. Of the 113 matched berries that the re-annotation labelled over-ripe, 65 were fully ripe in the original. The confusion is nearly symmetric (64 versus 65), so it reflects an ambiguous stage boundary rather than a bias of one team. With the two ripe stages merged, positive agreement is 0.96.

| Measure | Smartphone | Video frames | All |
|---|---|---|---|
| Original berries found again | 86.1% | 69.0% | 74.9% |
| Median mask IoU of matched berries | 0.927 | 0.915 | 0.920 |
| Class agreement (Cohen's κ) | 0.91 | 0.81 | 0.86 |
| Per-image count ICC(A,1) | 0.98 | 0.46 | 0.86 |

Positive agreement per class: green immature 0.99, fully ripe 0.89, pale pink 0.69, pink-turns-purple 0.69, **over-ripe 0.34**.

## 6. Known limits of the labels

- **Fully ripe versus over-ripe** is the least reproducible decision (positive agreement 0.34). Report over-ripe results alongside this agreement, and consider also scoring with the two ripe stages merged. Inter-annotator agreement is a reference for label noise, not a strict upper bound: a model trained and tested on labels from one team can learn that team's conventions and agree with the test labels more closely than a second team does.
- **Very small berries in dense frames** are where the two annotation teams disagree most: the second team drew on average 42 fewer berries per video frame. Release v2 flags berries whose equivalent diameter is below 1% of the image's long side (`small` in `metadata/instance_table.csv`, 19.5% of berries), and gives counts with and without them.
- **Duplicates:** 15 probable duplicate polygons in the delivered annotation are listed in `instance_table.csv` (`probable_duplicate_of`) and excluded from all v2 masks, counts and exports.
- **Colour:** ripeness is judged by colour on images from different cameras with automatic white balance and no colour reference. Stage boundaries may shift slightly between sources.

## 7. How the label products relate

The CVAT polygons (`annotations/cvat/`) are the primary record. Everything else is derived from them:

| Product | Location | Derived how | Use for |
|---|---|---|---|
| Polygons | `annotations/cvat/*.xml` | original annotation | any task; re-deriving other products |
| Class, overall and semantic masks | `dataset/masks_*` | polygons rasterised at full resolution; overlap = 255 | semantic segmentation |
| COCO instances (polygons + boxes) | `annotations/coco/` | one instance per polygon | instance segmentation, detection |
| YOLO boxes | `dataset/labels/`, `annotations/yolo/` | polygon bounding boxes | detection |
| Image-level counts | `metadata/image_level_counts.csv` | polygons per class per image | counting |
| Per-berry table | `metadata/instance_table.csv` | one row per polygon | size analysis, filtering small berries |

Semantic masks cannot separate touching berries of the same class. Use the polygons or the COCO files for any instance-level task.
