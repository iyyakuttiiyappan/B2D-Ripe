"""Verify that the masks and counts distributed in a B2D-Ripe release match its CVAT polygons.

Reads only files from the downloaded release folder. For every image it checks that:
  1. each released class mask, overall mask and semantic map equals the mask rasterised again from the
     released CVAT polygons (the same code that built the release, scripts/build_masks_from_polygons.py);
  2. the released semantic map equals the map rebuilt from the released class masks
     (label 1-5 where exactly one class is set, 255 where two or more classes overlap);
  3. the released overall mask equals the union of the released class masks;
  4. the per-class counts in metadata/image_level_counts.csv equal the number of polygons per class.
It also checks every file against SHA256SUMS.txt.

Writes <out>/mask_verification_per_image.csv and <out>/mask_verification_summary.json and exits with
status 1 if any check fails.

Usage:
  python scripts/verify_release_masks.py --release-root <B2D_v2.0> --out results/mask_verification
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_masks_from_polygons import CLASSES, rasterise, read_cvat  # noqa: E402


def load(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release-root", required=True, help="the downloaded release folder (B2D_v2.0)")
    ap.add_argument("--out", required=True, help="folder for the verification report")
    ap.add_argument("--skip-checksums", action="store_true")
    a = ap.parse_args()
    rel, out = Path(a.release_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict = {}
    if not a.skip_checksums:
        bad, n = [], 0
        for line in (rel / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            n += 1
            f = rel / name.strip().lstrip("*")
            if not f.exists() or sha256(f) != digest:
                bad.append(name)
        summary["checksum_files"] = n
        summary["checksum_failures"] = len(bad)
        summary["checksum_failure_examples"] = bad[:10]
        print(f"checksums: {n} files, {len(bad)} failures", flush=True)

    counts = pd.read_csv(rel / "metadata" / "image_level_counts.csv").set_index("filename")
    xmls = sorted((rel / "annotations" / "cvat").glob("*.xml"))
    ds = rel / "dataset"
    rows = []
    for name, W, H, polys in read_cvat(xmls):
        stem = Path(name).stem
        images, overall, sem, _, cnt, dup = rasterise(polys, W, H)
        r = {"filename": name, "berries": sum(cnt.values()), "duplicates_dropped": len(dup)}
        rel_cls = {}
        for c in CLASSES:
            m = load(ds / "masks_binary" / c / f"{stem}.png") > 0
            rel_cls[c] = m
            r[f"{c}_mask_vs_polygons_px"] = int((m != (np.asarray(images[c]) > 0)).sum())
        rel_ovr = load(ds / "masks_overall" / f"{stem}.png") > 0
        rel_sem = load(ds / "masks_semantic" / f"{stem}.png")
        r["overall_vs_polygons_px"] = int((rel_ovr != overall).sum())
        r["semantic_vs_polygons_px"] = int((rel_sem != sem).sum())
        stack = np.stack([rel_cls[c] for c in CLASSES])
        overlap = stack.sum(0) > 1
        sem2 = np.zeros((H, W), np.uint8)
        for i, c in enumerate(CLASSES, 1):
            sem2[rel_cls[c] & ~overlap] = i
        sem2[overlap] = 255
        r["semantic_vs_released_class_masks_px"] = int((rel_sem != sem2).sum())
        r["overall_vs_union_of_class_masks_px"] = int((rel_ovr != stack.any(0)).sum())
        r["count_mismatches"] = int(sum(int(counts.at[name, c]) != cnt[c] for c in CLASSES)) if name in counts.index else -1
        rows.append(r)
        print(f"{len(rows):4d} {name}: semantic vs polygons {r['semantic_vs_polygons_px']} px", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "mask_verification_per_image.csv", index=False)
    px_cols = [c for c in df.columns if c.endswith("_px")]
    summary.update({
        "images_checked": int(len(df)),
        "images_in_counts_table": int(len(counts)),
        "mismatching_pixels": {c: int(df[c].sum()) for c in px_cols},
        "images_with_any_pixel_mismatch": int((df[px_cols].sum(axis=1) > 0).sum()),
        "images_with_count_mismatch": int((df["count_mismatches"] != 0).sum()),
        "berries_from_polygons": int(df["berries"].sum()),
        "duplicates_dropped": int(df["duplicates_dropped"].sum()),
    })
    (out / "mask_verification_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    ok = (summary["images_with_any_pixel_mismatch"] == 0 and summary["images_with_count_mismatch"] == 0
          and len(df) == len(counts) and summary.get("checksum_failures", 0) == 0)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
