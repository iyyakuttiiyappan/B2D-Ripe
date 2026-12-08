"""Screen for near-duplicate images across train/val/test.

Two signals: perceptual hash (pHash, Hamming distance) and, if timm can load it, DINOv2
image-embedding cosine similarity. Writes every cross-split pair that passes either threshold.

Usage: python scripts/near_duplicates.py --images-dir <release>/dataset/images \
          --split splits/group_split_v2.csv --out near_duplicates.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
import imagehash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hamming", type=int, default=10); ap.add_argument("--cosine", type=float, default=0.95)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sp = pd.read_csv(a.split); col = "filename" if "filename" in sp.columns else "image"
    names, splits = sp[col].tolist(), sp["split"].tolist()
    thumbs, hashes = [], []
    for n in names:
        with Image.open(Path(a.images_dir) / n) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        im.thumbnail((518, 518))
        thumbs.append(im); hashes.append(imagehash.phash(im, hash_size=16))
    emb = None
    try:
        import timm, torch
        dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).to(dev).eval()
        cfg = timm.data.resolve_data_config({}, model=model); tf = timm.data.create_transform(**cfg)
        with torch.no_grad():
            emb = torch.cat([model(tf(t).unsqueeze(0).to(dev)) for t in thumbs]).cpu().numpy()
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    except Exception as exc:  # noqa: BLE001
        print(f"DINOv2 unavailable ({exc}); using pHash only")
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if splits[i] == splits[j]:
                continue
            ham = hashes[i] - hashes[j]
            cos = float(emb[i] @ emb[j]) if emb is not None else float("nan")
            if ham <= a.hamming or (emb is not None and cos >= a.cosine):
                rows.append({"image_a": names[i], "split_a": splits[i], "image_b": names[j], "split_b": splits[j],
                             "phash_hamming": int(ham), "dinov2_cosine": round(cos, 4)})
    out = pd.DataFrame(rows, columns=["image_a", "split_a", "image_b", "split_b", "phash_hamming", "dinov2_cosine"])
    out.sort_values(["dinov2_cosine", "phash_hamming"], ascending=[False, True]).to_csv(a.out, index=False)
    print(f"{len(out)} cross-split pairs flagged (pHash <= {a.hamming} or cosine >= {a.cosine}); written to {a.out}")


if __name__ == "__main__":
    main()
