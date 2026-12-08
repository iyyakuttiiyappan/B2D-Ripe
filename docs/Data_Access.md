# Data Access

The images, masks and annotations of B2D-Ripe are not stored in this GitHub repository.

The dataset accompanies a Data Descriptor that is currently under consideration at *Scientific Data*. Until the article is published, the data are available on request from the corresponding author, Yusra Abdulrahman (yusra.abdulrahman@ku.ac.ae). After publication, release v2.0 will be openly available on Figshare under a CC BY 4.0 licence, and its DOI will be added here.

Release v2.0 is a single folder, `B2D_v2.0/`, containing:

```text
B2D_v2.0/
  README.md          contents and usage
  SHA256SUMS.txt     checksum of every file
  dataset/           images, semantic / binary / overall masks, YOLO labels
  annotations/       CVAT polygons (primary record), COCO and YOLO exports
  metadata/          manifest, per-berry instance table, counts, class map
  splits/            group-separated split (and the original v1 split)
  annotation_audit/  60-image independent re-annotation and agreement results
  docs/              annotation guide
  figures/, reports/ validation figures and results
```

Use `SHA256SUMS.txt` to check that the downloaded files match the deposited release.
