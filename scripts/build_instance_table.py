"""Build per-berry instance table and per-image counts (all berries / berries >= 1% of long side)
from the original CVAT polygon exports, flagging probable duplicate polygons.

Usage: python scripts/build_instance_table.py --cvat-xml A.xml B.xml --out metadata/
"""
import argparse, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
SMALL_FRACTION, DUP_IOU = 0.01, 0.8


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cvat-xml", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in a.cvat_xml:
        for im in ET.parse(path).getroot().iter("image"):
            name, W, H = Path(im.get("name")).name, int(im.get("width")), int(im.get("height"))
            polys = []
            for k, el in enumerate(im.iter("polygon")):
                pts = [tuple(map(float, q.split(","))) for q in el.get("points").split(";") if q]
                g = Polygon(pts)
                g = g if g.is_valid else make_valid(g)
                polys.append((el.get("label"), g, pts))
            geoms = [g for _, g, _ in polys]
            tree = STRtree(geoms) if geoms else None
            dup_of = {}
            for i, g in enumerate(geoms):
                for j in (tree.query(g) if tree else []):
                    j = int(j)
                    if j <= i or polys[i][0] != polys[j][0] or j in dup_of:
                        continue
                    inter = g.intersection(geoms[j]).area
                    if inter / (g.area + geoms[j].area - inter) > DUP_IOU:
                        dup_of[j] = i
            for i, (label, g, pts) in enumerate(polys):
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                d = 2 * np.sqrt(g.area / np.pi)
                rows.append({"image": name, "instance_index": i, "class_name": label, "area_px": round(g.area, 1),
                             "equiv_diameter_px": round(d, 1), "diameter_fraction_of_long_side": round(d / max(W, H), 5),
                             "small": bool(d < SMALL_FRACTION * max(W, H)),
                             "probable_duplicate_of": dup_of.get(i, -1),
                             "x_min": round(min(xs), 1), "y_min": round(min(ys), 1), "x_max": round(max(xs), 1), "y_max": round(max(ys), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "instance_table.csv", index=False)
    keep = df[df.probable_duplicate_of < 0]
    counts = keep.pivot_table(index="image", columns="class_name", values="instance_index", aggfunc="count", fill_value=0).reindex(columns=CLASSES, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    big = keep[~keep.small].pivot_table(index="image", columns="class_name", values="instance_index", aggfunc="count", fill_value=0).reindex(index=counts.index, columns=CLASSES, fill_value=0)
    counts = counts.join(big.add_suffix("_not_small")); counts["total_not_small"] = big.sum(axis=1)
    counts.reset_index().to_csv(out / "image_level_counts_v2.csv", index=False)
    print(f"polygons {len(df)}, probable duplicates {int((df.probable_duplicate_of >= 0).sum())}, small {int(df.small.sum())} ({df.small.mean():.1%})")
    print(counts[CLASSES + ["total", "total_not_small"]].sum().to_dict())


if __name__ == "__main__":
    main()
