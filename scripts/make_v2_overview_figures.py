"""v2 versions of manuscript Figures 5, 6 and 8, plus Table 4 statistics (mask pixels and connected components).

python scripts/make_v2_overview_figures.py --release <B2D_v2.0> --results <revision_results> \
    --audit <audit_agreement_60.json> --out <dir>
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
NICE = ["Green immature", "Pale pink", "Pink-turns-purple", "Fully ripe", "Over-ripe"]
COL = ["#23AA46", "#FF96BE", "#9B46D2", "#2D69E6", "#D25F23"]
SRC_COL = {"smartphone": "#2D69E6", "video_frame": "#D25F23", "drone_frame": "#23AA46"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})


def source_of(name: str) -> str:
    if "dji_fly" in name:
        return "drone_frame"
    return "video_frame" if name[:5].isdigit() and "_f" in name else "smartphone"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--audit", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--skip-components", action="store_true")
    a = ap.parse_args(); rel, res, out = Path(a.release), Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(rel / "metadata" / "dataset_manifest.csv")
    inst = pd.read_csv(rel / "metadata" / "instance_table.csv")
    inst = inst[inst["probable_duplicate_of"] == -1]

    # Figure 5: objects per class, split into small / not small
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    big = [int(((inst.class_name == c) & ~inst.small.astype(bool)).sum()) for c in CLASSES]
    small = [int(((inst.class_name == c) & inst.small.astype(bool)).sum()) for c in CLASSES]
    ax.bar(NICE, big, color=COL, label="not small")
    ax.bar(NICE, small, bottom=big, color=COL, alpha=0.4, hatch="///", label="small (< 1% of long side)")
    for i, (b, s) in enumerate(zip(big, small)):
        ax.text(i, b + s, f"{b + s:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Annotated berries"); ax.set_title(f"Berries per ripeness class (release v2, n = {len(inst):,})")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(out / "Figure5_v2_class_distribution.png"); plt.close(fig)

    # Figure 6: objects per class in the group-separated split
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    splits = ["train", "val", "test"]; bottom = np.zeros(3)
    for c, n, col in zip(CLASSES, NICE, COL):
        v = np.array([man.loc[man.split == s, f"{c}_objects"].sum() for s in splits])
        ax.bar(["Train", "Validation", "Test"], v, bottom=bottom, color=col, label=n); bottom += v
    for i, s in enumerate(splits):
        g = man[man.split == s]
        ax.text(i, bottom[i], f"{len(g)} images\n{g.capture_group.nunique()} groups", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.set_ylabel("Annotated berries"); ax.set_title("Group-separated split (release v2)")
    ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "Figure6_v2_split_distribution.png"); plt.close(fig)

    # Figure 8: (a) per-class IoU with inter-annotator agreement as a reference, (b) counts
    pc = pd.read_csv(res / "segmentation_per_class.csv"); pc = pc[pc.split == "group_v2"].set_index("class_name")
    audit = json.load(open(a.audit))["all"]["pixel_iou_per_class_512"]
    pred = pd.read_csv(res / "count_predictions_group_v2_seed42.csv")
    summ = pd.read_csv(res / "counting_summary.csv").set_index("split").loc["group_v2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(5)
    ax1.bar(x, [pc.loc[c, "iou_mean"] for c in CLASSES], yerr=[pc.loc[c, "iou_sd"] for c in CLASSES], color=COL, capsize=3, label="Model IoU (mean ± SD, 3 seeds)")
    ax1.scatter(x, [audit[c] for c in CLASSES], marker="_", s=500, color="black", linewidths=2, zorder=3, label="Second annotator vs original")
    ax1.set_xticks(x, NICE, rotation=20, ha="right"); ax1.set_ylim(0, 1); ax1.set_ylabel("IoU")
    ax1.set_title("(a) Segmentation IoU, group-separated test split", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=7, loc="upper right"); ax1.spines[["top", "right"]].set_visible(False)
    pred["source"] = pred["path"].map(lambda p: source_of(Path(p).name))
    lim = max(pred.y_true.max(), pred.y_pred.max()) * 1.05
    for s, g in pred.groupby("source"):
        ax2.scatter(g.y_true, g.y_pred, s=14, color=SRC_COL[s], label=s.replace("_", " "), alpha=0.85)
    ax2.plot([0, lim], [0, lim], "--", color="grey", lw=1); ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)
    ax2.set_xlabel("Annotated berries per image"); ax2.set_ylabel("Predicted berries per image")
    ax2.set_title("(b) Counting, group-separated test split (seed 42)", fontsize=9, loc="left")
    ax2.text(0.97, 0.03, f"3 seeds: MAE {summ.mae_mean:.1f} ± {summ.mae_sd:.1f}\nR² {summ.r2_mean:.2f} ± {summ.r2_sd:.2f}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8)
    ax2.legend(frameon=False, fontsize=7, loc="upper left"); ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "Figure8_v2_validation.png"); plt.close(fig)
    print("figures done", flush=True)

    if a.skip_components:
        return
    rows = []
    tot_px = int((man.width * man.height).sum())
    comps = {c: 0 for c in CLASSES}
    for f in man.filename:
        stem = Path(f).stem
        for c in CLASSES:
            m = np.asarray(Image.open(rel / "dataset" / "masks_binary" / c / f"{stem}.png")) > 0
            if m.any():
                comps[c] += ndimage.label(m)[1]
    for i, c in enumerate(CLASSES):
        px = int(man[f"{c}_mask_pixels"].sum())
        rows.append({"class_id": i + 1, "class_name": c, "mask_pixels": px, "mask_area_percent": round(100 * px / tot_px, 2),
                     "connected_components": comps[c], "objects": int((inst.class_name == c).sum())})
    pd.DataFrame(rows).to_csv(out / "table4_v2_mask_stats.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
