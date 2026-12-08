"""Run every experiment needed for the Scientific Data revision, then summarise the results.

Step 0 builds v2 masks directly from the CVAT polygons (the vendor's mask images are slightly
eroded). What it then runs, all on the v2 masks with class-overlap pixels (255) ignored:
  1. Original 360/77/77 split, seed 42: segmentation + counting (isolates the label fix).
  2. Group-separated split (splits/group_split_v2.csv), seeds 42/43/44: segmentation + counting.
  3. Group-separated split, seed 42: Mask R-CNN on the original CVAT polygons (detection + instance masks).
Then it writes revision_results/ (tables as CSV, a summary.md) and revision_results.zip.

Example (run from the repository root on the GPU machine):
  python scripts/run_revision_experiments.py \
      --release-root outputs/scientific_data_release_514 \
      --cvat-xml <release>/annotations/cvat/Data16march2026_Output.xml <release>/annotations/cvat/Frames_Set_1_Updated_24042026.xml \
      --results-dir results

Add --quick for a 10-minute check that everything runs (1 epoch, 12 images per split).
Finished runs are skipped when the script is started again, so it can be resumed after a crash.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]


def source_of(name: str) -> str:
    if "dji_fly" in name:
        return "drone_frame"
    stem = Path(name).stem
    return "video_frame" if stem[:5].isdigit() and "_f" in stem else "smartphone"


def log(msg: str, logfile: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with logfile.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd: list[str], logfile: Path) -> None:
    log("RUN " + " ".join(cmd), logfile)
    with logfile.open("a", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed with exit code {proc.returncode}; see {logfile}")


def write_config(base: dict, name: str, args, split_csv: Path) -> Path:
    cfg = json.loads(json.dumps(base))
    v2 = (ROOT / "outputs" / "revision" / "v2_masks").resolve()
    cfg["data_root"] = str(v2)
    cfg["paths"]["image_dir"] = str((Path(args.release_root) / "dataset" / "images").resolve())
    cfg["paths"]["count_workbook"] = "Image Wise Classname Count.xlsx"
    cfg["output_root"] = str((ROOT / "outputs" / "revision" / name).resolve())
    cfg["paths"]["fixed_split_manifest"] = str(split_csv.resolve())
    cfg["paths"]["release_semantic_dir"] = str(v2 / "masks_semantic")
    cfg.setdefault("optional_exports", {}).setdefault("yolo", {})["enabled"] = False
    path = ROOT / "outputs" / "revision" / f"config_{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def latest_run(root: Path, task_dir: str, method: str, seed: int) -> Path | None:
    runs = sorted((root / task_dir / "runs").glob(f"*_{method}_seed{seed}"))
    runs = [r for r in runs if (r / "test_metrics.json").exists()]
    return runs[-1] if runs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="no longer needed: v2 masks are built from the CVAT polygons")
    ap.add_argument("--release-root", required=True, help="curated release folder containing dataset/ and metadata/")
    ap.add_argument("--cvat-xml", nargs="+", required=True, help="the vendor's two original CVAT XML files")
    ap.add_argument("--results-dir", required=True, help="where to write revision_results (e.g. the shared blueberryData folder)")
    ap.add_argument("--group-split", default=str(ROOT / "splits" / "group_split_v2.csv"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 epoch, 12 images per split")
    ap.add_argument("--skip-maskrcnn", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="testing only: random initialisation (no weight download)")
    args = ap.parse_args()

    results = Path(args.results_dir) / ("revision_results_quick" if args.quick else "revision_results")
    results.mkdir(parents=True, exist_ok=True)
    logfile = results / "run_log.txt"
    log(f"Starting. Python {sys.version.split()[0]}", logfile)
    try:
        import torch
        log(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, "
            f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", logfile)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"PyTorch is not importable: {exc}")

    base = yaml.safe_load((ROOT / "configs" / "fresh_benchmark_514.yaml").read_text(encoding="utf-8"))
    manifest = pd.read_csv(Path(args.release_root) / "metadata" / "dataset_manifest.csv")
    original_split = ROOT / "outputs" / "revision" / "original_split.csv"
    original_split.parent.mkdir(parents=True, exist_ok=True)
    manifest[["filename", "split"]].assign(stem=manifest["filename"].map(lambda v: Path(v).stem)).to_csv(original_split, index=False)
    group_split = Path(args.group_split)

    v2 = ROOT / "outputs" / "revision" / "v2_masks"
    if not (v2 / "BUILD_COMPLETE.txt").exists():
        run([sys.executable, "scripts/build_masks_from_polygons.py", "--cvat-xml", *args.cvat_xml, "--out", str(v2),
             "--images-dir", str(Path(args.release_root) / "dataset" / "images")], logfile)
    log("v2 masks: " + (v2 / "BUILD_COMPLETE.txt").read_text().strip(), logfile)
    shutil.copy(v2 / "build_report.csv", results / "v2_mask_build_report.csv")

    if not args.quick:
        # Quick-check runs share these folders; move them aside once so the full run never reuses a 1-epoch result.
        marker = ROOT / "outputs" / "revision" / "FULL_RUN_STARTED.txt"
        if not marker.exists():
            for name in ["original", "group_v2"]:
                for task_dir in ["04_segmentation", "05_counting"]:
                    runs = ROOT / "outputs" / "revision" / name / task_dir / "runs"
                    if runs.exists():
                        dest = runs.parent / "runs_quick_check"
                        dest.mkdir(exist_ok=True)
                        for r in list(runs.iterdir()):
                            shutil.move(str(r), str(dest / r.name))
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            log("Moved quick-check runs aside; full run starts clean.", logfile)

    extra = ["--device", args.device] + (["--epochs", "1", "--limit", "12"] if args.quick else [])
    if args.no_pretrained:
        extra.append("--no-pretrained")
    plan = [("original", original_split, [42]), ("group_v2", group_split, args.seeds)]
    for name, split_csv, seeds in plan:
        cfg = write_config(base, name, args, split_csv)
        out_root = Path(yaml.safe_load(cfg.read_text())["output_root"])
        if not (out_root / "01_annotations" / "image_manifest.csv").exists():
            run([sys.executable, "scripts/fresh_prepare_annotations.py", "--config", str(cfg), "--rebuild"], logfile)
        im = pd.read_csv(out_root / "01_annotations" / "image_manifest.csv")
        mism = int(im["release_semantic_mismatch_pixels"].clip(lower=0).sum())
        log(f"[{name}] images {len(im)}; v2 semantic-vs-rebuilt mismatch pixels: {mism} (expected 0)", logfile)
        if mism > 0:
            log(f"[{name}] WARNING: v2 semantic masks differ from masks rebuilt from v2 class masks.", logfile)
        for seed in seeds:
            for task, method, task_dir in [("segmentation", "fpn_convnextv2_tiny", "04_segmentation"),
                                           ("counting", "count_efficientnetv2_s", "05_counting")]:
                if latest_run(out_root, task_dir, method, seed) is not None:
                    log(f"[{name}] {task} seed {seed} already done, skipping", logfile)
                    continue
                run([sys.executable, "scripts/fresh_run_task.py", "--config", str(cfg), "--task", task,
                     "--method", method, "--seed", str(seed), *extra], logfile)

    if not args.skip_maskrcnn:
        mr_out = ROOT / "outputs" / "revision" / "group_v2" / "08_maskrcnn_polygons" / ("quick" if args.quick else "seed42")
        if not (mr_out / "summary.json").exists():
            cmd = [sys.executable, "scripts/train_maskrcnn_polygons.py", "--cvat-xml", *args.cvat_xml,
                   "--images-dir", str(Path(args.release_root) / "dataset" / "images"), "--split", str(group_split),
                   "--out", str(mr_out), "--seed", "42", "--device", args.device]
            if args.quick:
                cmd += ["--epochs", "1", "--limit", "8"]
            if args.no_pretrained:
                cmd.append("--no-pretrained")
            run(cmd, logfile)

    nd_out = results / "near_duplicates_group_v2.csv"
    if not nd_out.exists():
        run([sys.executable, "scripts/near_duplicates.py", "--images-dir", str(Path(args.release_root) / "dataset" / "images"),
             "--split", str(group_split), "--out", str(nd_out), "--device", args.device], logfile)
    summarise(args, results, logfile)


def summarise(args, results: Path, logfile: Path) -> None:
    rev = ROOT / "outputs" / "revision"
    seg_rows, seg_cls, seg_src, cnt_rows, cnt_src = [], [], [], [], []
    for name in ["original", "group_v2"]:
        for run_dir in sorted((rev / name / "04_segmentation" / "runs").glob("*_seed*")):
            if not (run_dir / "test_metrics.json").exists():
                continue
            seed = int(run_dir.name.rsplit("seed", 1)[1])
            m = json.loads((run_dir / "test_metrics.json").read_text())
            seg_rows.append({"split": name, "seed": seed, **m})
            pc = pd.read_csv(run_dir / "per_class_test.csv").assign(split=name, seed=seed)
            seg_cls.append(pc)
            if (run_dir / "per_class_test_by_source.csv").exists():
                seg_src.append(pd.read_csv(run_dir / "per_class_test_by_source.csv").assign(split=name, seed=seed))
            for f in run_dir.glob("test_metrics_*.json"):
                sm = json.loads(f.read_text())
                seg_src.append(pd.DataFrame([{"source": sm["source"], "images": sm["images"], "class_name": "ALL_FOREGROUND",
                                              "iou": sm["miou_foreground"], "dice": sm["dice_foreground"],
                                              "pixel_accuracy_foreground": sm.get("pixel_accuracy_foreground"),
                                              "split": name, "seed": seed}]))
            conf_path = run_dir / "confusion_test_pixels.csv"
            if conf_path.exists():
                shutil.copy(conf_path, results / f"seg_confusion_{name}_seed{seed}.csv")
                cm = pd.read_csv(conf_path, index_col=0).to_numpy(float)
                # Four-class view: merge fully_ripe (4) and over_ripe (5) into one "ripe" class.
                merged = np.delete(np.delete(cm, 5, 0), 5, 1)
                merged[4, :] += np.delete(cm[5], 5)
                merged[:, 4] += np.delete(cm[:, 5], 5)
                merged[4, 4] += cm[5, 5]
                tp = np.diag(merged); fp = merged.sum(0) - tp; fn = merged.sum(1) - tp
                iou = tp / np.maximum(tp + fp + fn, 1)
                seg_rows[-1].update({"miou_foreground_4class": float(iou[1:].mean()), "iou_ripe_merged": float(iou[4])})
        for run_dir in sorted((rev / name / "05_counting" / "runs").glob("*_seed*")):
            if not (run_dir / "test_metrics.json").exists():
                continue
            seed = int(run_dir.name.rsplit("seed", 1)[1])
            m = json.loads((run_dir / "test_metrics.json").read_text())
            pred = pd.read_csv(run_dir / "predictions_test.csv")
            pred["image"] = pred["path"].map(lambda p: Path(p).name)
            pred["source"] = pred["image"].map(source_of)
            pred["error"] = pred["y_pred"] - pred["y_true"]
            # count terciles by rank, so ties in the true count never collapse a bin
            terc = pd.qcut(pred["y_true"].rank(method="first"), 3, labels=["low", "mid", "high"]) if len(pred) >= 3 else None
            row = {"split": name, "seed": seed, **m}
            if terc is not None:
                for t, g in pred.groupby(terc, observed=True):
                    row[f"mean_signed_error_{t}_tercile"] = float(g["error"].mean())
            cnt_rows.append(row)
            for s, g in pred.groupby("source"):
                cnt_src.append({"split": name, "seed": seed, "source": s, "images": len(g),
                                "mae": float(g["error"].abs().mean()), "mean_signed_error": float(g["error"].mean()),
                                "mean_true": float(g["y_true"].mean())})
            pred.assign(split=name, seed=seed).to_csv(results / f"count_predictions_{name}_seed{seed}.csv", index=False)

    def agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        num = df.select_dtypes("number").columns.difference(["seed"])
        g = df.groupby(keys)[list(num)]
        out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(g.size().rename("runs"))
        return out.reset_index()

    if seg_rows:
        pd.DataFrame(seg_rows).to_csv(results / "segmentation_runs.csv", index=False)
        agg(pd.DataFrame(seg_rows), ["split"]).to_csv(results / "segmentation_summary.csv", index=False)
        agg(pd.concat(seg_cls), ["split", "class_name"]).to_csv(results / "segmentation_per_class.csv", index=False)
    if seg_src:
        agg(pd.concat(seg_src), ["split", "source", "class_name"]).to_csv(results / "segmentation_by_source.csv", index=False)
    if cnt_rows:
        pd.DataFrame(cnt_rows).to_csv(results / "counting_runs.csv", index=False)
        agg(pd.DataFrame(cnt_rows), ["split"]).to_csv(results / "counting_summary.csv", index=False)
    if cnt_src:
        agg(pd.DataFrame(cnt_src), ["split", "source"]).to_csv(results / "counting_by_source.csv", index=False)
    for mr in sorted((rev / "group_v2" / "08_maskrcnn_polygons").glob("*")):
        if (mr / "summary.json").exists():
            dest = results / f"maskrcnn_{mr.name}"
            dest.mkdir(exist_ok=True)
            for f in mr.glob("*"):
                if f.suffix in {".json", ".csv"}:
                    shutil.copy(f, dest / f.name)
    for f in sorted(rev.glob("*/00_data_audit/dataset_audit.md")):
        shutil.copy(f, results / f"dataset_audit_{f.parts[-3]}.md")

    lines = ["# Revision experiment results", ""]
    for f in ["segmentation_summary.csv", "segmentation_per_class.csv", "counting_summary.csv", "counting_by_source.csv"]:
        if (results / f).exists():
            lines += [f"## {f}", "", pd.read_csv(results / f).round(4).to_markdown(index=False), ""]
    (results / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    archive = shutil.make_archive(str(results), "zip", results.parent, results.name)
    log(f"Finished. Results: {results} and {archive}", logfile)


if __name__ == "__main__":
    main()
