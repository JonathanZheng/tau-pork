"""Fast in-process CV eval that mirrors test_cv.py's scoring (constant score=1.0).

Runs the model directly on the advanced val images (no docker, no HTTP), so we can
sweep imgsz / conf / blur / tta in minutes instead of the ~22-min `til test cv`
loop. Parity with the official local scorer is exact: every detection is given
score=1.0 before COCOeval, same as test_cv.py. Always confirm the winning config
with `til test cv` before shipping.

Examples
--------
  # baseline parity check (should land near your til test number, ~0.861)
  python quick_eval.py --imgsz 1024 --conf 0.25

  # the small-object sweep (load model once, eval several imgsz)
  python quick_eval.py --imgsz 1024 1280 1536 --conf 0.25

  # quick subset for fast feedback while iterating
  python quick_eval.py --imgsz 1280 --limit 300
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO


class _COCOFromDict(COCO):
    """Build a COCO object straight from an annotations dict (as test_cv.py does)."""

    def __init__(self, annotations):
        self.dataset, self.anns, self.cats, self.imgs = {}, {}, {}, {}
        self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)
        self.dataset = annotations
        self.createIndex()


def score(preds, annotations) -> float:
    if not preds:
        return 0.0
    gt = _COCOFromDict(annotations)
    res = gt.loadRes(preds)
    ev = COCOeval(gt, res, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(ev.stats[0])


def evaluate(model, images, data_dir, imgsz, conf, iou, blur, tta, batch, device):
    results = []
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        pil_imgs = []
        for im in chunk:
            p = data_dir / "images" / im["file_name"]
            pim = Image.open(p).convert("RGB")
            if blur:
                import cv2

                pim = Image.fromarray(cv2.medianBlur(np.array(pim), 3))
            pil_imgs.append(pim)
        preds = model.predict(
            pil_imgs, imgsz=imgsz, conf=conf, iou=iou, augment=tta,
            verbose=False, device=device,
        )
        for im, r in zip(chunk, preds):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c in zip(xyxy, cls):
                results.append(
                    {
                        "image_id": im["id"],
                        "score": 1.0,  # mirrors test_cv.py — confidence is discarded
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "category_id": int(c),
                    }
                )
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(Path.home() / "til-26/cv/models/1024.pt"))
    ap.add_argument("--data-dir", default=str(Path.home() / "advanced/cv"))
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1024])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--blur", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="eval only first N images (0 = all)")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    with open(data_dir / "annotations.json") as f:
        ann = json.load(f)
    images = ann["images"]
    if args.limit:
        images = images[: args.limit]
        ids = {im["id"] for im in images}
        ann = {
            **ann,
            "images": images,
            "annotations": [a for a in ann["annotations"] if a["image_id"] in ids],
        }

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    print(f"model={args.model}  images={len(images)}  conf={args.conf} iou={args.iou} "
          f"blur={args.blur} tta={args.tta}")

    summary = []
    for imgsz in args.imgsz:
        preds = evaluate(model, images, data_dir, imgsz, args.conf, args.iou,
                         args.blur, args.tta, args.batch, device)
        m = score(preds, ann)
        summary.append((imgsz, m, len(preds)))
        print(f"\n>>> imgsz={imgsz}  mAP@.5:.95 = {m:.4f}  ({len(preds)} dets)\n")

    print("=== sweep summary ===")
    for imgsz, m, n in summary:
        print(f"  imgsz={imgsz:<5} mAP={m:.4f}  dets={n}")


if __name__ == "__main__":
    main()
