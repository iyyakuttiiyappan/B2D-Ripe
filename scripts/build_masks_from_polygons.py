"""Build the v2 masks directly from the original CVAT polygons.

The vendor's mask images are slightly eroded relative to the polygons (each berry loses a thin
rim: about 3% of berry area overall; ~1% in video frames, ~4% in phone photos, ~10% in drone frames). v2 masks are
rasterised straight from the polygons instead, so they match the annotation exactly.

Writes, in the benchmark's raw layout:
  <out>/<class>/<stem>.png            binary class masks (0 / 255)
  <out>/Overall/<stem>.png            all-berry mask
  <out>/masks_semantic/<stem>.png     labels 0-5, 255 where two classes overlap
  <out>/Image Wise Classname Count.xlsx   per-image polygon counts (duplicates dropped)
  <out>/build_report.csv              per-image counts, overlap pixels, duplicates dropped
Optionally copies the RGB images to <out>/images so prepare_scientific_data_release.py can
build the full v2 release from <out>.

Usage:
  python scripts/build_masks_from_polygons.py --cvat-xml A.xml B.xml --out outputs/revision/v2_masks \
      [--images-dir <release>/dataset/images --copy-images]
"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
DUP_IOU = 0.8


def duplicates(polys):
    """Indices of polygons that duplicate an earlier polygon of the same class (IoU > DUP_IOU)."""
    geoms = []
    for _, pts in polys:
        g = Polygon(pts)
        geoms.append(g if g.is_valid else make_valid(g))
    if not geoms:
        return set()
    tree, dup = STRtree(geoms), set()
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i or j in dup or polys[i][0] != polys[j][0]:
                continue
            inter = g.intersection(geoms[j]).area
            if inter / (g.area + geoms[j].area - inter) > DUP_IOU:
                dup.add(j)
    return dup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cvat-xml", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images-dir", default=None, help="checks that every annotated image exists (and its size)")
    ap.add_argument("--copy-images", action="store_true", help="also copy RGB images to <out>/images")
    ap.add_argument("--keep-duplicates", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    for d in CLASSES + ["Overall", "masks_semantic"] + (["images"] if args.copy_images else []):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for xml in args.cvat_xml:
        for im in ET.parse(xml).getroot().iter("image"):
            name = Path(im.get("name")).name
            stem, W, H = Path(name).stem, int(im.get("width")), int(im.get("height"))
            if args.images_dir:
                src = Path(args.images_dir) / name
                if not src.exists():
                    raise FileNotFoundError(f"Annotated image not found: {src}")
                with Image.open(src) as raw:
                    size = ImageOps.exif_transpose(raw).size
                if size != (W, H):
                    raise ValueError(f"{name}: image size {size} != annotation size {(W, H)}")
                if args.copy_images:
                    shutil.copy2(src, out / "images" / name)
            polys = []
            for el in im.iter("polygon"):
                pts = [tuple(map(float, q.split(","))) for q in el.get("points").split(";") if q]
                if el.get("label") in CLASSES and len(pts) >= 3:
                    polys.append((el.get("label"), pts))
            dup = set() if args.keep_duplicates else duplicates(polys)
            masks = {}
            for c in CLASSES:
                m = Image.new("L", (W, H), 0)
                draw = ImageDraw.Draw(m)
                for k, (label, pts) in enumerate(polys):
                    if label == c and k not in dup:
                        draw.polygon(pts, fill=255)
                masks[c] = np.asarray(m) > 0
                m.save(out / c / f"{stem}.png", optimize=True)
            stack = np.stack([masks[c] for c in CLASSES])
            overall = stack.any(0)
            overlap = stack.sum(0) > 1
            Image.fromarray(overall.astype(np.uint8) * 255).save(out / "Overall" / f"{stem}.png", optimize=True)
            sem = np.zeros((H, W), np.uint8)
            for i, c in enumerate(CLASSES, 1):
                sem[masks[c] & ~overlap] = i
            sem[overlap] = 255
            Image.fromarray(sem).save(out / "masks_semantic" / f"{stem}.png", optimize=True)
            counts = {c: sum(1 for k, (label, _) in enumerate(polys) if label == c and k not in dup) for c in CLASSES}
            rows.append({"Image Name": name, **counts, "Total": sum(counts.values()), "duplicates_dropped": len(dup),
                         "overlap_pixels": int(overlap.sum()), "foreground_pixels": int(overall.sum()), "width": W, "height": H})
            print(f"{len(rows):4d} {name}: {rows[-1]['Total']} berries, {len(dup)} duplicates dropped, {rows[-1]['overlap_pixels']} overlap px", flush=True)
    report = pd.DataFrame(rows)
    report.to_csv(out / "build_report.csv", index=False)
    report[["Image Name", *CLASSES, "Total"]].to_excel(out / "Image Wise Classname Count.xlsx", index=False)
    (out / "BUILD_COMPLETE.txt").write_text(f"{len(report)} images, {int(report.Total.sum())} berries\n")
    print(f"done: {len(report)} images, {int(report.Total.sum())} berries, "
          f"{int(report.duplicates_dropped.sum())} duplicates dropped, {int((report.overlap_pixels > 0).sum())} images with overlap")


if __name__ == "__main__":
    main()
