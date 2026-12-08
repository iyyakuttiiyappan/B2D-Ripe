"""Export COCO (polygons + boxes) and YOLO (boxes) annotations per split from the CVAT polygons.

Each exported instance is one annotated berry. Probable duplicate polygons (same class, IoU > 0.8)
are dropped, as in the v2 masks.

Usage: python scripts/export_coco_yolo_from_polygons.py --cvat-xml A.xml B.xml \
          --split splits/group_split_v2.csv --out outputs/v2_release_input/annotations
"""
import argparse, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_masks_from_polygons import CLASSES, duplicates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-xml", nargs="+", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    sp = pd.read_csv(a.split); col = "filename" if "filename" in sp.columns else "image"
    split_of = dict(zip(sp[col], sp["split"]))
    coco = {s: {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]} for s in ["train", "val", "test"]}
    aid = 1
    for xml in a.cvat_xml:
        for im in ET.parse(xml).getroot().iter("image"):
            name = Path(im.get("name")).name; W, H = int(im.get("width")), int(im.get("height"))
            s = split_of.get(name)
            if s is None:
                continue
            polys = [(el.get("label"), [tuple(map(float, q.split(","))) for q in el.get("points").split(";") if q])
                     for el in im.iter("polygon") if el.get("label") in CLASSES]
            polys = [p for p in polys if len(p[1]) >= 3]
            dup = duplicates(polys)
            iid = len(coco[s]["images"]) + 1
            coco[s]["images"].append({"id": iid, "file_name": name, "width": W, "height": H})
            lines = []
            for k, (label, pts) in enumerate(polys):
                if k in dup:
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                x0, y0, x1, y1 = max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))
                area = 0.5 * abs(sum(pts[i][0] * pts[i - 1][1] - pts[i - 1][0] * pts[i][1] for i in range(len(pts))))
                coco[s]["annotations"].append({"id": aid, "image_id": iid, "category_id": CLASSES.index(label) + 1,
                                               "segmentation": [[round(v, 2) for p in pts for v in p]], "area": round(area, 2),
                                               "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], "iscrowd": 0})
                aid += 1
                lines.append(f"{CLASSES.index(label)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            ydir = out / "yolo" / "labels" / s; ydir.mkdir(parents=True, exist_ok=True)
            (ydir / f"{Path(name).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    (out / "coco").mkdir(parents=True, exist_ok=True)
    for s, d in coco.items():
        json.dump(d, open(out / "coco" / f"instances_{s}.json", "w"))
        print(s, len(d["images"]), "images", len(d["annotations"]), "berries")
    (out / "yolo" / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                            f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")


if __name__ == "__main__":
    main()
