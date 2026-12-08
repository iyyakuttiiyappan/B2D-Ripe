"""Figures for the revision: confusion matrix, over-ripe failure examples, v1 mask erosion and v2 overlap pixels.

python scripts/make_revision_figures.py --release <B2D_v2.0 or v1 release with images> --v2-masks outputs/revision/v2_masks \
    --results <revision_results> --seg-run outputs/revision/group_v2/04_segmentation/runs/<seed42 run> \
    --vendor-zips <Data16march2026_Output.zip> <Frames_Set_1_Updated_24042026.zip> --out <figures dir>
"""
from __future__ import annotations

import argparse, io, sys, zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
NICE = ["Background", "Green immature", "Pale pink", "Pink-turns-purple", "Fully ripe", "Over-ripe"]
COL = np.array([[0, 0, 0], [35, 170, 70], [255, 150, 190], [155, 70, 210], [45, 105, 230], [210, 95, 35]], np.uint8)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})


def colorize(sem: np.ndarray, rgb: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = rgb.astype(float).copy()
    for k in range(1, 6):
        m = sem == k
        out[m] = (1 - alpha) * out[m] + alpha * COL[k]
    out[sem == 255] = [255, 255, 0]
    return out.astype(np.uint8)


def fig_confusion(results: Path, out: Path) -> None:
    tot = None
    for s in (42, 43, 44):
        m = pd.read_csv(results / f"seg_confusion_group_v2_seed{s}.csv", index_col=0).to_numpy(float)
        tot = m if tot is None else tot + m
    pct = 100 * tot / tot.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 55 else "black")
    ax.set_xticks(range(6), NICE, rotation=35, ha="right"); ax.set_yticks(range(6), NICE)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Annotated class")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("% of annotated pixels (row)")
    ax.set_title("Pixel confusion, group-separated test split\n(FPN ConvNeXtV2-T, 3 seeds pooled; 255 ignored)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "Figure_U_confusion_matrix.png"); fig.savefig(out / "Figure_U_confusion_matrix.pdf"); plt.close(fig)
    pd.DataFrame(pct, index=NICE, columns=NICE).round(2).to_csv(out / "Figure_U_confusion_matrix_values.csv")


def load_model(run: Path, device: torch.device):
    from blueberry_multitask.models import create_segmentation_model
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    mcfg = cfg["tasks"]["segmentation"]["fpn_convnextv2_tiny"]
    model = create_segmentation_model(mcfg, 6, pretrained=False).model
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); return model.to(device).eval()


@torch.no_grad()
def predict(model, rgb: np.ndarray, device) -> np.ndarray:
    x = torch.from_numpy(np.asarray(Image.fromarray(rgb).resize((512, 512), Image.Resampling.BILINEAR))).float().permute(2, 0, 1) / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    y = model(((x - mean) / std)[None].to(device))
    y = y["out"] if isinstance(y, dict) else y
    y = F.interpolate(y, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return y.argmax(1)[0].cpu().numpy().astype(np.uint8)


def fig_failures(release: Path, v2: Path, run: Path, split_csv: Path, out: Path, n: int = 4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(run, device)
    split = pd.read_csv(split_csv)
    test = split[split["split"] == "test"]["filename"].tolist()
    cands = []
    for f in test:
        sem = np.asarray(Image.open(v2 / "masks_semantic" / f"{Path(f).stem}.png"))
        if (sem == 5).sum() == 0:
            continue
        cands.append((int((sem == 5).sum()), f))
    cands.sort(reverse=True)
    rows = []
    for _, f in cands:
        rgb = np.asarray(Image.open(release / "dataset" / "images" / f).convert("RGB"))
        sem = np.asarray(Image.open(v2 / "masks_semantic" / f"{Path(f).stem}.png"))
        pred = predict(model, rgb, device)
        lab, k = ndimage.label(sem == 5)
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
        for idx in np.argsort(sizes)[::-1][:2]:
            sl = ndimage.find_objects((lab == idx + 1).astype(np.int32))[0]
            cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
            half = int(max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * 3)
            half = max(half, 120)
            y0, y1 = max(0, cy - half), min(rgb.shape[0], cy + half); x0, x1 = max(0, cx - half), min(rgb.shape[1], cx + half)
            gt_c, pr_c = sem[y0:y1, x0:x1], pred[y0:y1, x0:x1]
            berry = lab[y0:y1, x0:x1] == idx + 1
            vals, cnt = np.unique(pr_c[berry], return_counts=True)
            main = int(vals[np.argmax(cnt)])
            if main != 5:
                rows.append((f, rgb[y0:y1, x0:x1], gt_c, pr_c, main, float((pr_c[berry] == 5).mean())))
            break
        if len(rows) >= n:
            break
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 2.45 * len(rows)))
    for r, (f, rgb_c, gt_c, pr_c, main, frac) in enumerate(rows):
        for c, (img, title) in enumerate([(rgb_c, "RGB"), (colorize(gt_c, rgb_c), "Annotation"), (colorize(pr_c, rgb_c), "Prediction")]):
            ax = axes[r, c]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
        src = "drone frame" if "dji" in f else ("handheld video frame" if f[5:6] == "_" and "_f" in f else "smartphone")
        axes[r, 0].set_ylabel(f"{chr(97 + r)}) {src}", fontsize=8)
        axes[r, 2].text(0.02, 0.02, f"over-ripe berry → {NICE[main]}\n({100 * frac:.0f}% of its pixels correct)", transform=axes[r, 2].transAxes,
                        fontsize=7, color="white", bbox=dict(facecolor="black", alpha=0.6, pad=2), va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k] / 255) for k in range(1, 6)]
    fig.legend(handles, NICE[1:], loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.suptitle("Representative over-ripe failures on the group-separated test split (seed 42)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(out / "Figure_T_overripe_failures.png"); fig.savefig(out / "Figure_T_overripe_failures.pdf"); plt.close(fig)
    pd.DataFrame([{"image": r[0], "predicted_as": NICE[r[4]], "fraction_correct": round(r[5], 3)} for r in rows]).to_csv(out / "Figure_T_overripe_failures_cases.csv", index=False)


def vendor_union(zips: list[Path], name: str, shape) -> np.ndarray | None:
    stem = Path(name).stem
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if "/Mask/" in m and Path(m).stem == stem and any(f"/{c}/" in m for c in CLASSES)]
            if not members:
                continue
            u = None
            for m in members:
                arr = np.asarray(Image.open(io.BytesIO(zf.read(m))).convert("L")) > 127
                u = arr if u is None else (u | arr)
            if u.shape != shape:
                for k in (1, 3):
                    r = np.rot90(u, k)
                    if r.shape == shape:
                        return r
            return u
    return None


def fig_erosion_overlap(release: Path, v2: Path, zips: list[Path], out: Path) -> None:
    build = pd.read_csv(v2 / "build_report.csv")
    picks = {"smartphone": "20260430_10", "drone frame": "dji_fly", "video frame": "_20260212_"}
    rows = []
    for label, key in picks.items():
        for f in build[build["Image Name"].str.contains(key)].sort_values("Total", ascending=False)["Image Name"].head(8):
            v2u = np.asarray(Image.open(v2 / "Overall" / f"{Path(f).stem}.png")) > 0
            vu = vendor_union(zips, f, v2u.shape)
            if vu is None:
                continue
            for rot in (0, 2):  # orientation guard
                cand = np.rot90(vu, rot) if rot else vu
                if (cand & v2u).sum() > 0.5 * cand.sum():
                    vu = cand; break
            rim = v2u & ~vu
            lab, k = ndimage.label(v2u)
            if k == 0:
                continue
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
            med = np.median(sizes)
            idx = int(np.argmin(np.abs(sizes - med * 2))) + 1
            sl = ndimage.find_objects((lab == idx).astype(np.int32))[0]
            cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
            half = max(int(max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * 2.5), 40)
            y0, y1 = max(0, cy - half), min(v2u.shape[0], cy + half); x0, x1 = max(0, cx - half), min(v2u.shape[1], cx + half)
            rgb = np.asarray(Image.open(release / "dataset" / "images" / f).convert("RGB"))[y0:y1, x0:x1]
            rows.append((label, f, rgb, vu[y0:y1, x0:x1], rim[y0:y1, x0:x1], 100 * rim.sum() / max(v2u.sum(), 1)))
            break
    fig, axes = plt.subplots(len(rows), 2, figsize=(5.6, 2.7 * len(rows)))
    for r, (label, f, rgb, vu, rim, pct) in enumerate(rows):
        ov = rgb.astype(float).copy()
        ov[vu] = 0.45 * ov[vu] + 0.55 * np.array([45, 105, 230])
        ov[rim] = [255, 40, 40]
        axes[r, 0].imshow(rgb); axes[r, 1].imshow(ov.astype(np.uint8))
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(f"{chr(97 + r)}) {label}", fontsize=8)
        axes[r, 1].text(0.02, 0.02, f"rim missing in v1: {pct:.1f}% of\nberry area in this image", transform=axes[r, 1].transAxes,
                        fontsize=7, color="white", bbox=dict(facecolor="black", alpha=0.6, pad=2), va="bottom")
    axes[0, 0].set_title("RGB"); axes[0, 1].set_title("v1 mask (blue), rim added in v2 (red)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "Figure_Sx_v1_mask_erosion.png"); fig.savefig(out / "Figure_Sx_v1_mask_erosion.pdf"); plt.close(fig)

    top = build.sort_values("overlap_pixels", ascending=False).head(12)
    panels = []
    for f in top["Image Name"]:
        sem = np.asarray(Image.open(v2 / "masks_semantic" / f"{Path(f).stem}.png"))
        lab, k = ndimage.label(ndimage.binary_dilation(sem == 255, iterations=3))
        if k == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
        sl = ndimage.find_objects((lab == int(np.argmax(sizes)) + 1).astype(np.int32))[0]
        cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        half = max(int(max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * 1.6), 60)
        y0, y1 = max(0, cy - half), min(sem.shape[0], cy + half); x0, x1 = max(0, cx - half), min(sem.shape[1], cx + half)
        rgb = np.asarray(Image.open(release / "dataset" / "images" / f).convert("RGB"))[y0:y1, x0:x1]
        panels.append((f, rgb, sem[y0:y1, x0:x1]))
        if len(panels) == 3:
            break
    fig, axes = plt.subplots(2, len(panels), figsize=(2.5 * len(panels), 5.2))
    for c, (f, rgb, s) in enumerate(panels):
        axes[0, c].imshow(rgb); axes[1, c].imshow(colorize(s, rgb, 0.65))
        for ax in axes[:, c]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[0, c].set_title(f"{chr(97 + c)})", fontsize=8, loc="left")
    axes[0, 0].set_ylabel("RGB"); axes[1, 0].set_ylabel("v2 semantic mask\n(yellow = 255, ignored)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k] / 255) for k in range(1, 6)] + [plt.Rectangle((0, 0), 1, 1, color=(1, 1, 0))]
    fig.legend(handles, NICE[1:] + ["Overlap (255)"], loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out / "Figure_Sx_v2_overlap_examples.png"); fig.savefig(out / "Figure_Sx_v2_overlap_examples.pdf"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True); ap.add_argument("--v2-masks", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--seg-run", required=True); ap.add_argument("--vendor-zips", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=str(ROOT / "splits" / "group_split_v2.csv"))
    ap.add_argument("--only", nargs="*", default=["confusion", "failures", "erosion"])
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if "confusion" in a.only:
        fig_confusion(Path(a.results), out); print("confusion done", flush=True)
    if "failures" in a.only:
        fig_failures(Path(a.release), Path(a.v2_masks), Path(a.seg_run), Path(a.split), out); print("failures done", flush=True)
    if "erosion" in a.only:
        fig_erosion_overlap(Path(a.release), Path(a.v2_masks), [Path(z) for z in a.vendor_zips], out); print("erosion/overlap done", flush=True)


if __name__ == "__main__":
    main()
