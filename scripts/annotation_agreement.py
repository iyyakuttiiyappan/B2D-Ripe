"""Agreement between the original annotation and the independent re-annotation of 60 images.

Inputs are files of the release: the original CVAT polygons (annotations/cvat/*.xml) and the
re-annotation (annotation_audit/Blueberry_Annotation_60_images.xml). Berries are matched one-to-one per
image by optimal assignment (Hungarian algorithm) on polygon IoU, keeping pairs with IoU >= 0.5.
The original annotation is compared as delivered (6,625 berries, including 4 probable duplicate
polygons that the release excludes); --drop-duplicates removes them first. Pixel IoU is computed on
semantic maps rasterised from both sets of polygons and resized to 512 x 512 (nearest neighbour), with
class-overlap pixels ignored.

Writes to --out:
  agreement_summary.json         the statistics of Table 10 of the Data Descriptor, per source and overall
  class_confusion_matched.csv    original class (rows) x re-annotation class (columns) of matched berries,
                                 plus unmatched berries of each annotation
  over_ripe_disagreements.csv    where the over-ripe berries of either annotation went in the other one
  per_image.csv                  per-image counts and matches

Usage:
  python scripts/annotation_agreement.py --release-root <B2D_v2.0> --out results/annotation_agreement
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_masks_from_polygons import CLASSES, duplicates, rasterise, read_cvat  # noqa: E402

IOU_MIN = 0.5
SIZE = 512


def source_of(name: str) -> str:
    if "dji_fly" in name:
        return "drone_frame"
    stem = Path(name).stem
    return "video_frame" if stem[:5].isdigit() and "_f" in stem else "smartphone"


def geom(pts):
    g = Polygon(pts)
    return g if g.is_valid else make_valid(g)


def match(a, b):
    """One-to-one matching of polygon lists a and b; returns [(i, j, iou)]."""
    if not a or not b:
        return []
    ga, gb = [geom(p) for _, p in a], [geom(p) for _, p in b]
    tree = STRtree(gb)
    iou = np.zeros((len(ga), len(gb)))
    for i, g in enumerate(ga):
        for j in tree.query(g):
            j = int(j)
            inter = g.intersection(gb[j]).area
            union = g.area + gb[j].area - inter
            if union > 0:
                iou[i, j] = inter / union
    r, c = linear_sum_assignment(-iou)
    return [(i, j, iou[i, j]) for i, j in zip(r, c) if iou[i, j] >= IOU_MIN]


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): two-way random effects, absolute agreement, single rater (McGraw and Wong, 1996)."""
    m = np.stack([x, y], 1).astype(float)
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe))


def small_sem(polys, W, H):
    _, _, sem, _, _, _ = rasterise(polys, W, H)
    return np.asarray(Image.fromarray(sem).resize((SIZE, SIZE), Image.NEAREST))


def stats(rows, pairs, sems):
    df = pd.DataFrame(rows)
    k = len(CLASSES)
    cm = np.zeros((k, k), int)
    ious = []
    for o, r, iou in pairs:
        cm[CLASSES.index(o), CLASSES.index(r)] += 1
        ious.append(iou)
    pa = {c: float(2 * cm[i, i] / max(cm[i].sum() + cm[:, i].sum(), 1)) for i, c in enumerate(CLASSES)}
    inter, union = np.zeros(k), np.zeros(k)
    for a, b in sems:
        valid = (a != 255) & (b != 255)
        for i in range(k):
            pa_, pb_ = (a == i + 1) & valid, (b == i + 1) & valid
            inter[i] += (pa_ & pb_).sum()
            union[i] += (pa_ | pb_).sum()
    piou = {c: float(inter[i] / union[i]) if union[i] else float("nan") for i, c in enumerate(CLASSES)}
    out = {
        "images": int(len(df)),
        "original_berries": int(df["original"].sum()),
        "reannotated_berries": int(df["reannotated"].sum()),
        "matched_iou50": int(df["matched"].sum()),
        "recall_of_original": round(float(df["matched"].sum() / df["original"].sum()), 3),
        "precision_vs_original": round(float(df["matched"].sum() / df["reannotated"].sum()), 3),
        "median_mask_iou_matched": round(float(np.median(ious)), 3),
        "class_agreement_matched": round(float(np.trace(cm) / cm.sum()), 3),
        "cohen_kappa_matched": round(kappa(cm), 3),
        "positive_agreement_per_class": {c: round(v, 3) for c, v in pa.items()},
        "pixel_iou_per_class_512": {c: round(v, 3) for c, v in piou.items()},
        "pixel_fg_miou_512": round(float(np.nanmean(list(piou.values()))), 3),
        "count_icc_a1": round(icc_a1(df["original"].to_numpy(), df["reannotated"].to_numpy()), 3) if len(df) > 2 else None,
        "mean_count_difference_re_minus_orig": round(float((df["reannotated"] - df["original"]).mean()), 1),
    }
    return out, cm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release-root", required=True)
    ap.add_argument("--audit-xml", default=None, help="default: <release-root>/annotation_audit/*.xml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-duplicates", action="store_true",
                    help="drop the probable duplicate polygons (4 in these images) from the original annotation first")
    a = ap.parse_args()
    rel, out = Path(a.release_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    audit_xml = [Path(a.audit_xml)] if a.audit_xml else sorted((rel / "annotation_audit").glob("*.xml"))
    re_ann = {n: (W, H, p) for n, W, H, p in read_cvat(audit_xml)}
    orig = {n: (W, H, p) for n, W, H, p in read_cvat(sorted((rel / "annotations" / "cvat").glob("*.xml"))) if n in re_ann}
    missing = set(re_ann) - set(orig)
    if missing:
        raise SystemExit(f"{len(missing)} audit images not found in the original annotation, e.g. {sorted(missing)[:3]}")

    rows, pairs, sems, unmatched = [], {}, {}, []
    for name in sorted(re_ann):
        W, H, po = orig[name]
        if a.drop_duplicates:  # the audit compared the annotation as delivered, so duplicates are kept by default
            dup = duplicates(po)
            po = [p for k, p in enumerate(po) if k not in dup]
        _, _, pr = re_ann[name]
        m = match(po, pr)
        src = source_of(name)
        pairs.setdefault(src, []).extend((po[i][0], pr[j][0], iou) for i, j, iou in m)
        sems.setdefault(src, []).append((small_sem(po, W, H), small_sem(pr, W, H)))
        mi, mj = {i for i, _, _ in m}, {j for _, j, _ in m}
        unmatched += [{"source": src, "annotation": "original", "class_name": po[i][0]} for i in range(len(po)) if i not in mi]
        unmatched += [{"source": src, "annotation": "reannotation", "class_name": pr[j][0]} for j in range(len(pr)) if j not in mj]
        rows.append({"filename": name, "source": src, "original": len(po), "reannotated": len(pr), "matched": len(m)})
        print(f"{len(rows):3d} {name}: {len(po)} original, {len(pr)} re-annotated, {len(m)} matched", flush=True)

    per_image = pd.DataFrame(rows)
    per_image.to_csv(out / "per_image.csv", index=False)
    um = pd.DataFrame(unmatched)
    summary, cms = {}, {}
    for src in sorted(pairs) + ["all"]:
        sel = per_image if src == "all" else per_image[per_image["source"] == src]
        pp = sum(pairs.values(), []) if src == "all" else pairs[src]
        ss = sum(sems.values(), []) if src == "all" else sems[src]
        summary[src], cms[src] = stats(sel.to_dict("records"), pp, ss)
    (out / "agreement_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    tables = []
    for src, cm in cms.items():
        t = pd.DataFrame(cm, index=CLASSES, columns=CLASSES)
        sel = um if src == "all" else um[um["source"] == src]
        t["unmatched_original"] = [int(((sel["annotation"] == "original") & (sel["class_name"] == c)).sum()) for c in CLASSES]
        miss = [int(((sel["annotation"] == "reannotation") & (sel["class_name"] == c)).sum()) for c in CLASSES]
        t.loc["unmatched_reannotation"] = miss + [0]
        tables.append(t.rename_axis("original \\ reannotation").reset_index().assign(source=src))
    pd.concat(tables).to_csv(out / "class_confusion_matched.csv", index=False)

    cm, i_or = cms["all"], CLASSES.index("over_ripe")
    sel = um
    orr = {"annotation": "original over-ripe", "total": int(cm[i_or].sum() + ((sel.annotation == "original") & (sel.class_name == "over_ripe")).sum())}
    orr.update({f"-> {c}": int(cm[i_or, i]) for i, c in enumerate(CLASSES)})
    orr["-> not drawn"] = int(((sel.annotation == "original") & (sel.class_name == "over_ripe")).sum())
    rer = {"annotation": "re-annotation over-ripe", "total": int(cm[:, i_or].sum() + ((sel.annotation == "reannotation") & (sel.class_name == "over_ripe")).sum())}
    rer.update({f"-> {c}": int(cm[i, i_or]) for i, c in enumerate(CLASSES)})
    rer["-> not drawn"] = int(((sel.annotation == "reannotation") & (sel.class_name == "over_ripe")).sum())
    pd.DataFrame([orr, rer]).to_csv(out / "over_ripe_disagreements.csv", index=False)
    print(json.dumps(summary["all"], indent=1))
    print(pd.DataFrame([orr, rer]).to_string(index=False))


if __name__ == "__main__":
    main()
