"""Instance-segmentation / detection baseline trained on the original CVAT polygons.

Mask R-CNN (ResNet-50-FPN v2, COCO pre-trained) is fine-tuned on the per-berry polygons of the
training split and evaluated with COCO metrics (box and mask AP, per class) on the test split.
Images are resized once so that the short side is MIN_SIZE (long side capped at MAX_SIZE);
ground truth is evaluated at that same resolution.

Usage:
  python scripts/train_maskrcnn_polygons.py \
      --cvat-xml Data16march2026_Output.xml Frames_Set_1_Updated_24042026.xml \
      --images-dir <release>/dataset/images --split splits/group_split_v2.csv \
      --out outputs/revision/maskrcnn --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as F

CLASSES = ["green_immature", "pale_pink", "pink_turns_purple", "fully_ripe", "over_ripe"]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}


def load_cvat(paths):
    out = {}
    for p in paths:
        for im in ET.parse(p).getroot().iter("image"):
            polys = []
            for el in im.iter("polygon"):
                pts = [tuple(map(float, q.split(","))) for q in el.get("points").split(";") if q]
                if el.get("label") in CID and len(pts) >= 3:
                    polys.append((el.get("label"), pts))
            out[Path(im.get("name")).name] = {"w": int(im.get("width")), "h": int(im.get("height")), "polys": polys}
    return out


SMALL_FRACTION = 0.01  # berries with diameter < 1% of the image's long side are flagged "small"


def _coco_eval(gt, dets, variant, results, per_class):
    for iou_type in ["bbox", "segm"]:
        key = f"{iou_type}_{variant}"
        if not dets:
            results[key] = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
            continue
        dt = gt.loadRes([dict(d) for d in dets])
        ev = COCOeval(gt, dt, iou_type)
        ev.params.maxDets = [10, 100, 300]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        results[key] = {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "AP75": float(ev.stats[2])}
        prec = ev.eval["precision"]  # [T, R, K, A, M]
        for k, c in enumerate(CLASSES):
            p50 = prec[0, :, k, 0, -1]
            pall = prec[:, :, k, 0, -1]
            per_class.append({"iou_type": iou_type, "variant": variant, "class": c,
                              "AP50": float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float("nan"),
                              "AP": float(np.mean(pall[pall > -1])) if (pall > -1).any() else float("nan")})


class PolygonDataset(Dataset):
    def __init__(self, names, ann, images_dir, min_size, max_size, train):
        self.names, self.ann, self.dir = list(names), ann, Path(images_dir)
        self.min_size, self.max_size, self.train = min_size, max_size, train

    def __len__(self):
        return len(self.names)

    def scale_for(self, w, h):
        s = self.min_size / min(w, h)
        if max(w, h) * s > self.max_size:
            s = self.max_size / max(w, h)
        return s

    def target(self, name):
        a = self.ann[name]
        s = self.scale_for(a["w"], a["h"])
        W, H = int(round(a["w"] * s)), int(round(a["h"] * s))
        boxes, labels, masks = [], [], []
        for label, pts in a["polys"]:
            sp = [(x * s, y * s) for x, y in pts]
            m = Image.new("L", (W, H), 0)
            ImageDraw.Draw(m).polygon(sp, fill=1)
            m = np.asarray(m, dtype=np.uint8)
            ys, xs = np.nonzero(m)
            if len(xs) < 2 or xs.max() <= xs.min() or ys.max() <= ys.min():
                continue
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            labels.append(CID[label])
            masks.append(m)
        t = {
            "boxes": torch.as_tensor(np.array(boxes, dtype=np.float32).reshape(-1, 4)),
            "labels": torch.as_tensor(np.array(labels, dtype=np.int64)),
            "masks": torch.as_tensor(np.stack(masks) if masks else np.zeros((0, H, W), np.uint8)),
        }
        return t, (W, H)

    def __getitem__(self, i):
        name = self.names[i]
        a = self.ann[name]
        t, (W, H) = self.target(name)
        if not hasattr(self, "_cache"):
            self._cache = {}
        if name not in self._cache:  # decode + resize each image once (revision speed-up)
            with Image.open(self.dir / name) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
            if img.size != (a["w"], a["h"]):
                raise ValueError(f"{name}: image {img.size} != annotation {(a['w'], a['h'])}")
            self._cache[name] = img.resize((W, H), Image.Resampling.BILINEAR)
        img = self._cache[name]
        x = F.to_tensor(img)
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
            t["masks"] = t["masks"].flip(-1)
            b = t["boxes"].clone()
            t["boxes"][:, 0], t["boxes"][:, 2] = W - b[:, 2], W - b[:, 0]
        return x, t, name


def collate(batch):
    return tuple(zip(*batch))


def build_model(pretrained, min_size, max_size, detections):
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None, min_size=min_size, max_size=max_size,
                                     box_detections_per_img=detections)
    n = len(CLASSES) + 1
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, n)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, n)
    return model


@torch.no_grad()
def evaluate(model, ds, device, out_dir: Path, tag: str):
    model.eval()
    images, anns, dets = [], [], []
    count_rows = []
    aid = 1
    for idx in range(len(ds)):
        x, t, name = ds[idx]
        H, W = x.shape[1:]
        images.append({"id": idx + 1, "file_name": name, "width": W, "height": H})
        small_diam = SMALL_FRACTION * max(W, H)
        for b, l, m in zip(t["boxes"].numpy(), t["labels"].numpy(), t["masks"].numpy()):
            rle = mask_utils.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode()
            area = float(m.sum())
            small = 2.0 * np.sqrt(area / np.pi) < small_diam
            anns.append({"id": aid, "image_id": idx + 1, "category_id": int(l), "segmentation": rle, "area": area,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "iscrowd": 0,
                         "small": bool(small)})
            aid += 1
        p = model([x.to(device)])[0]
        masks = (p["masks"][:, 0] > 0.5).cpu().numpy().astype(np.uint8)
        for b, l, s, m in zip(p["boxes"].cpu().numpy(), p["labels"].cpu().numpy(), p["scores"].cpu().numpy(), masks):
            rle = mask_utils.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode()
            dets.append({"image_id": idx + 1, "category_id": int(l), "score": float(s), "segmentation": rle,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
        count_rows.append({"image": name, "annotated": int(len(t["labels"])),
                           "predicted_at_0.5": int((p["scores"] >= 0.5).sum().item())})
    results = {}
    per_class = []
    # "all": every annotated berry counts. "ignore_small": berries under 1% of the image's long side
    # become ignore regions (iscrowd), so detections on them are neither rewarded nor penalised.
    for variant in ["all", "ignore_small"]:
        gt_anns = [dict(a, iscrowd=int(variant == "ignore_small" and a["small"])) for a in anns]
        gt = COCO()
        gt.dataset = {"images": images, "annotations": gt_anns, "categories": [{"id": CID[c], "name": c} for c in CLASSES]}
        gt.createIndex()
        _coco_eval(gt, dets, variant, results, per_class)
    counts = pd.DataFrame(count_rows)
    counts["annotated_not_small"] = [sum(1 for a in anns if a["image_id"] == i + 1 and not a["small"]) for i in range(len(images))]
    err = counts["predicted_at_0.5"] - counts["annotated"]
    results["count_from_detections"] = {"mae": float(err.abs().mean()), "mean_signed_error": float(err.mean())}
    json.dump(results, open(out_dir / f"metrics_{tag}.json", "w"), indent=2)
    pd.DataFrame(per_class).to_csv(out_dir / f"per_class_{tag}.csv", index=False)
    counts.to_csv(out_dir / f"counts_{tag}.csv", index=False)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cvat-xml", nargs="+", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--split", required=True, help="CSV with columns filename (or image) and split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--min-size", type=int, default=1024)
    ap.add_argument("--max-size", type=int, default=1824)
    ap.add_argument("--detections", type=int, default=400)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="images per split, for smoke tests")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ann = load_cvat(args.cvat_xml)
    split = pd.read_csv(args.split)
    name_col = "filename" if "filename" in split.columns else "image"
    names = {s: [n for n in split.loc[split.split == s, name_col] if n in ann] for s in ["train", "val", "test"]}
    if args.limit:
        names = {k: v[: args.limit] for k, v in names.items()}
    print({k: len(v) for k, v in names.items()})
    mk = lambda s, train: PolygonDataset(names[s], ann, args.images_dir, args.min_size, args.max_size, train)
    train_loader = DataLoader(mk("train", True), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate)
    device = torch.device(args.device)
    model = build_model(not args.no_pretrained, args.min_size, args.max_size, args.detections).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(args.epochs * 2 / 3), int(args.epochs * 11 / 12)], gamma=0.1)
    warm = min(500, len(train_loader) * 2)
    log, step, start = [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xs, ts, _ in train_loader:
            xs = [x.to(device) for x in xs]
            ts = [{k: v.to(device) for k, v in t.items()} for t in ts]
            if step < warm:
                for g in opt.param_groups:
                    g["lr"] = args.lr * (0.001 + 0.999 * step / warm)
            loss = sum(model(xs, ts).values())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); step += 1; total += float(loss)
        sched.step()
        log.append({"epoch": epoch, "train_loss": total / max(1, len(train_loader)), "minutes": (time.time() - start) / 60})
        pd.DataFrame(log).to_csv(out / "history.csv", index=False)
        print(log[-1], flush=True)
    torch.save(model.state_dict(), out / "final.pt")
    results = {"val": evaluate(model, mk("val", False), device, out, "val"),
               "test": evaluate(model, mk("test", False), device, out, "test")}
    json.dump({"args": vars(args), "results": results}, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
