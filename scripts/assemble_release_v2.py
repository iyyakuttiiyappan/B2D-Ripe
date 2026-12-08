"""Assemble the B2D release v2.0 folder.

Images are copied byte-for-byte from the v1 release (only labels change in v2). Masks come from the
v2 build rasterised from the CVAT polygons (scripts/build_masks_from_polygons.py). COCO/YOLO are
exported from the same polygons (scripts/export_coco_yolo_from_polygons.py).

Example:
  python scripts/assemble_release_v2.py --v1-release <aerialyield_b2d_real> --v2-masks outputs/revision/v2_masks \
      --cvat-xml A.xml B.xml --metadata-dir ../release_v2_metadata --audit-dir <Batch_60 images> \
      --audit-agreement audit_agreement_60.json --out <release_v2/B2D_v2.0>
"""
from __future__ import annotations

import argparse, hashlib, json, re, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
KEEP_V1 = ["image_id", "filename", "source_set", "source_modality", "metadata_source", "filename_datetime",
           "width", "height", "raw_width", "raw_height", "exif_orientation", "camera_make", "camera_model",
           "datetime_original", "release_bytes", "release_sha256", "brightness_mean", "brightness_std",
           "sharpness_laplacian_var", "saturation_mean"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def video_fields(name: str) -> tuple[str, float, float]:
    m = re.match(r"\d{5}_(dji_fly_)?(\d{8}_\d{6})(?:_\d+)?_f(\d+)_t([\d.]+)s", name)
    if not m:
        return "", np.nan, np.nan
    vid = ("dji_" if m.group(1) else "handheld_") + m.group(2)
    return vid, int(m.group(3)), float(m.group(4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1-release", required=True)
    ap.add_argument("--v2-masks", required=True)
    ap.add_argument("--cvat-xml", nargs="+", required=True)
    ap.add_argument("--metadata-dir", required=True, help="release_v2_metadata (instance_table.csv, image_level_counts_v2.csv)")
    ap.add_argument("--group-split", default=str(ROOT / "splits" / "group_split_v2.csv"))
    ap.add_argument("--audit-dir", required=True, help="vendor folder of the 60-image re-annotation")
    ap.add_argument("--audit-agreement", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    v1, v2m, out = Path(a.v1_release), Path(a.v2_masks), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    d = {k: out / p for k, p in {
        "img": "dataset/images", "sem": "dataset/masks_semantic", "ovr": "dataset/masks_overall",
        "bin": "dataset/masks_binary", "lab": "dataset/labels", "cvat": "annotations/cvat", "coco": "annotations/coco",
        "yolo": "annotations/yolo", "meta": "metadata", "spl": "splits", "aud": "annotation_audit", "docs": "docs",
        "fig": "figures"}.items()}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)

    man1 = pd.read_csv(v1 / "metadata" / "dataset_manifest.csv")
    names = sorted(man1["filename"])
    print("copy images and masks", flush=True)
    for n in names:
        stem = Path(n).stem
        shutil.copy2(v1 / "dataset" / "images" / n, d["img"] / n)
        shutil.copy2(v2m / "masks_semantic" / f"{stem}.png", d["sem"] / f"{stem}.png")
        shutil.copy2(v2m / "Overall" / f"{stem}.png", d["ovr"] / f"{stem}.png")
        for c in CLASSES:
            (d["bin"] / c).mkdir(exist_ok=True)
            shutil.copy2(v2m / c / f"{stem}.png", d["bin"] / c / f"{stem}.png")

    for x in a.cvat_xml:
        shutil.copy2(x, d["cvat"] / Path(x).name)

    print("export COCO / YOLO", flush=True)
    tmp = out / "_export_tmp"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_coco_yolo_from_polygons.py"), "--cvat-xml", *a.cvat_xml,
                    "--split", a.group_split, "--out", str(tmp)], check=True)
    for f in (tmp / "coco").glob("*.json"):
        shutil.move(str(f), d["coco"] / f.name)
    for f in (tmp / "yolo" / "labels").rglob("*.txt"):
        shutil.move(str(f), d["lab"] / f.name)  # YOLO finds labels by replacing /images/ with /labels/
    shutil.rmtree(tmp)

    split = pd.read_csv(a.group_split)
    split_map = dict(zip(split["filename"], split["split"]))
    group_map = dict(zip(split["filename"], split["group"]))
    for s in ["train", "val", "test"]:
        fs = sorted(f for f, v in split_map.items() if v == s)
        (d["spl"] / f"{s}.txt").write_text("\n".join(fs) + "\n", encoding="utf-8")
        (d["yolo"] / f"{s}.txt").write_text("\n".join(f"../../dataset/images/{f}" for f in fs) + "\n", encoding="utf-8")
    (d["yolo"] / "data.yaml").write_text(
        "# Ultralytics YOLO dataset file. Labels are in dataset/labels/ (one .txt per image, boxes from the polygons).\n"
        "path: .\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    shutil.copy2(a.group_split, d["spl"] / "group_split_v2.csv")
    (d["spl"] / "original_v1").mkdir(exist_ok=True)
    for s in ["train", "val", "test"]:
        shutil.copy2(v1 / "splits" / f"{s}.txt", d["spl"] / "original_v1" / f"{s}.txt")

    print("metadata", flush=True)
    counts = pd.read_csv(Path(a.metadata_dir) / "image_level_counts_v2.csv").rename(columns={"image": "filename"})
    build = pd.read_csv(v2m / "build_report.csv").rename(columns={"Image Name": "filename"})
    man = man1[KEEP_V1].copy()
    man["split"] = man["filename"].map(split_map)
    man["split_v1"] = man1["split"]
    man["capture_group"] = man["filename"].map(group_map)
    vf = man["filename"].map(video_fields)
    man["source_video_id"] = [v[0] for v in vf]
    man["frame_index"] = pd.array([v[1] for v in vf], dtype="Int64")
    man["frame_time_s"] = [v[2] for v in vf]
    man["image_path"] = "dataset/images/" + man["filename"]
    stems = man["filename"].map(lambda f: Path(f).stem)
    man["semantic_mask_path"] = "dataset/masks_semantic/" + stems + ".png"
    man["overall_mask_path"] = "dataset/masks_overall/" + stems + ".png"
    man["yolo_label_path"] = "dataset/labels/" + stems + ".txt"
    man = man.merge(counts.rename(columns={c: f"{c}_objects" for c in CLASSES} | {
        "total": "total_objects", "total_not_small": "total_objects_not_small",
        **{f"{c}_not_small": f"{c}_objects_not_small" for c in CLASSES}}), on="filename", how="left")
    man = man.merge(build[["filename", "duplicates_dropped", "overlap_pixels", "foreground_pixels"]], on="filename", how="left")
    pix = []
    for f in man["filename"]:
        sem = np.asarray(Image.open(d["sem"] / f"{Path(f).stem}.png"))
        bc = np.bincount(sem.ravel(), minlength=256)
        pix.append({f"{c}_mask_pixels": int(bc[i + 1]) for i, c in enumerate(CLASSES)})
    man = pd.concat([man, pd.DataFrame(pix)], axis=1)
    man["foreground_percent"] = 100 * man["foreground_pixels"] / (man["width"] * man["height"])
    mism = [f for f in man["filename"] if sha256(d["img"] / f) != man.set_index("filename").at[f, "release_sha256"]]
    if mism:
        raise SystemExit(f"image checksum differs from v1 for {len(mism)} images, e.g. {mism[:3]}")
    man.to_csv(d["meta"] / "dataset_manifest.csv", index=False)

    counts.to_csv(d["meta"] / "image_level_counts.csv", index=False)
    shutil.copy2(Path(a.metadata_dir) / "instance_table.csv", d["meta"] / "instance_table.csv")
    shutil.copy2(v1 / "metadata" / "class_map.json", d["meta"] / "class_map.json")
    build.to_csv(d["meta"] / "mask_build_report.csv", index=False)
    inst = pd.read_csv(d["meta"] / "instance_table.csv")
    inst = inst[inst["probable_duplicate_of"] == -1]
    cd = pd.DataFrame([{"class_id": i + 1, "class_name": c, "objects": int((inst["class_name"] == c).sum()),
                        "objects_not_small": int(((inst["class_name"] == c) & (~inst["small"].astype(bool))).sum()),
                        "images_with_objects": int((man[f"{c}_objects"] > 0).sum()),
                        "mask_pixels": int(man[f"{c}_mask_pixels"].sum())} for i, c in enumerate(CLASSES)])
    cd["object_percent"] = (100 * cd["objects"] / cd["objects"].sum()).round(2)
    cd.to_csv(d["meta"] / "class_distribution.csv", index=False)
    rows = []
    for col, label in [("split", "group_v2 (recommended)"), ("split_v1", "original_v1")]:
        for s in ["train", "val", "test"]:
            g = man[man[col] == s]
            r = {"split_scheme": label, "split": s, "images": len(g), "capture_groups": g["capture_group"].nunique() if col == "split" else "",
                 "objects": int(g["total_objects"].sum())}
            for c in CLASSES:
                r[f"{c}_objects"] = int(g[f"{c}_objects"].sum())
                r[f"{c}_images"] = int((g[f"{c}_objects"] > 0).sum())
            for src in ["smartphone", "video_frame", "drone_video_frame"]:
                r[f"{src}_images"] = int((g["source_modality"] == src).sum())
            rows.append(r)
    pd.DataFrame(rows).to_csv(d["meta"] / "split_summary.csv", index=False)

    print("annotation audit", flush=True)
    aud = Path(a.audit_dir)
    for f in list((aud / "COCO").glob("*.json")) + list((aud / "XML").glob("*.xml")) + [aud / "Label-Based-Count-Details.xlsx"]:
        if f.exists():
            shutil.copy2(f, d["aud"] / f.name.replace(" ", "_"))
    shutil.copy2(a.audit_agreement, d["aud"] / "agreement_summary.json")
    print("done; now add docs, figures, README and run checksums", flush=True)


if __name__ == "__main__":
    main()
