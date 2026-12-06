#!/usr/bin/env python3
"""Train the vehicle detector (YOLO11n, Ultralytics, open source AGPL-3.0) on the leader's images.

    .venv/bin/python -m tools.train_yolo                      # 10 epochs, 960 px, Apple GPU (mps)
    .venv/bin/python -m tools.train_yolo --epochs 80 --imgsz 1280

Input : datasets/vehicles/data.yaml   (tools/auto_label.py; class 0 vehicle, 1 decoy)
Start : models/yolo11n.pt             (COCO-pretrained weights, transfer learning)
Output: runs/detect/vehicles/          Ultralytics run: weights/best.pt, results.csv, results.png,
                                       confusion_matrix.png, PR curves, val predictions
        models/vehicles_yolo11n.pt     the best weights, used by the leader (--detector yolo)
        models/vehicles_yolo11n.json   metrics (precision, recall, mAP50, mAP50-95 per class)
Ultralytics' settings live in .ultralytics/ inside the project (not in your home folder), and
nothing is downloaded: the font for the plots is copied from macOS, the weights are local.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO, ".ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "1")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(REPO, "datasets", "vehicles", "data.yaml"))
    p.add_argument("--weights", default=os.path.join(REPO, "models", "yolo11n.pt"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=960, help="training image size (camera is 1280x960)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="mps", help="mps (Apple GPU), cpu, or a CUDA id")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15, help="stop early after this many epochs without gain")
    p.add_argument("--out", default=os.path.join(REPO, "models", "vehicles_yolo11n.pt"))
    a = p.parse_args()

    os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
    font = os.path.join(os.environ["YOLO_CONFIG_DIR"], "Arial.ttf")
    if not os.path.isfile(font) and os.path.isfile("/System/Library/Fonts/Supplemental/Arial.ttf"):
        shutil.copy("/System/Library/Fonts/Supplemental/Arial.ttf", font)     # plots: no font download
    if not os.path.isfile(a.data):
        sys.exit(f"No dataset {a.data}: run sim/scripts/collect_images.sh (or python -m tools.auto_label)")
    if not os.path.isfile(a.weights):
        sys.exit(f"No start weights {a.weights}")

    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(a.weights)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, patience=a.patience, project=os.path.join(REPO, "runs", "detect"),
                name="vehicles", exist_ok=True, seed=0, deterministic=False,
                flipud=0.5, fliplr=0.5,            # seen from above: up/down flips are as valid as left/right
                amp=False, plots=True, verbose=True)
    run_dir = os.path.join(REPO, "runs", "detect", "vehicles")
    best = os.path.join(run_dir, "weights", "best.pt")
    shutil.copy(best, a.out)

    # final validation of the best weights, per class
    m = YOLO(a.out).val(data=a.data, imgsz=a.imgsz, batch=a.batch, device=a.device, plots=False,
                        project=os.path.join(REPO, "runs", "detect"), name="vehicles_val", exist_ok=True,
                        verbose=False)
    names = m.names if hasattr(m, "names") else {0: "vehicle", 1: "decoy"}
    per = {}
    for i, c in enumerate(m.box.ap_class_index.tolist()):
        p_, r_, ap50, ap = m.box.class_result(i)
        per[names[c]] = {"precision": round(p_, 4), "recall": round(r_, 4), "mAP50": round(ap50, 4),
                         "mAP50-95": round(ap, 4)}
    metrics = {"weights": os.path.relpath(a.out, REPO), "start_weights": os.path.relpath(a.weights, REPO),
               "data": os.path.relpath(a.data, REPO), "epochs": a.epochs, "imgsz": a.imgsz,
               "train_minutes": round((time.time() - t0) / 60, 1),
               "all": {"precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
                       "mAP50": round(m.box.map50, 4), "mAP50-95": round(m.box.map, 4)},
               "per_class": per, "run_dir": os.path.relpath(run_dir, REPO)}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nTRAINED in {metrics['train_minutes']} min -> {metrics['weights']}")
    for k, v in [("all", metrics["all"])] + list(per.items()):
        print(f"  {k:8s} precision {v['precision']:.3f}  recall {v['recall']:.3f}  "
              f"mAP50 {v['mAP50']:.3f}  mAP50-95 {v['mAP50-95']:.3f}")
    print(f"  graphs: {metrics['run_dir']}/ (results.png, confusion_matrix.png, PR_curve.png)")


if __name__ == "__main__":
    main()
