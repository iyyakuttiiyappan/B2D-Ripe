# Validation outputs for release v2.0

Produced from the files of the downloaded release with the scripts of this repository (tag `v2.0`).

## Mask verification

`python scripts/verify_release_masks.py --release-root <B2D_v2.0> --out validation`

- `mask_verification_summary.json`: 4,690 files checked against `SHA256SUMS.txt` of the published release (0 failures); for all 514 images, 0 mismatching pixels between every released class mask, overall mask and semantic map and the masks rasterised again from the released CVAT polygons; 0 mismatching pixels between the released semantic maps and the maps rebuilt from the released class masks; 0 images whose released counts differ from the polygon counts; 30,181 berries, 15 duplicate polygons dropped.
- `mask_verification_per_image.csv`: the same checks per image.

## Annotation agreement (60 re-annotated images)

`python scripts/annotation_agreement.py --release-root <B2D_v2.0> --out validation/annotation_agreement`

- `agreement_summary.json`: the statistics of Table 10 of the Data Descriptor; identical to `annotation_audit/agreement_summary.json` of the release. Pixel IoUs at 512 x 512 are computed on semantic maps rasterised from both sets of polygons (as for the v2 masks), resized with nearest-neighbour interpolation, with class-overlap pixels ignored. The original annotation is compared as delivered (6,625 berries, including 4 probable duplicate polygons that the release excludes).
- `class_confusion_matched.csv`: original class (rows) by re-annotation class (columns) for matched berries, per source and overall, with the berries of each annotation that were not matched.
- `over_ripe_disagreements.csv`: where the over-ripe berries of each annotation went in the other one.
- `per_image.csv`: berries per image in each annotation and matches.

No disagreement was adjudicated and no released label was changed as a result of the audit.
