#!/usr/bin/env python3
"""Train the PEOPLE detector (YOLO11n) on the leader's images of the crowd world.

    .venv/bin/python -m tools.train_people                    # 10 epochs, 1280 px, Apple GPU (mps)
    .venv/bin/python -m tools.train_people --epochs 30

The same recipe as tools/train_yolo.py (the vehicle model), with its own files so nothing of the
vehicle model is touched:
Input : datasets/people/data.yaml     (sim/scripts/collect_people.sh; class 0 person)
Start : models/yolo11n.pt             (COCO-pretrained, read only)
Output: runs/detect/people/           Ultralytics run (results.png, confusion matrix, PR curves)
        models/people_yolo11n.pt      best weights, used by the surveillance People mode
        models/people_yolo11n.json    metrics (precision, recall, mAP50, mAP50-95)
1280 px: a person seen from 25-30 m is only 10-13 pixels wide in the 1280x960 image.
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
    p.add_argument("--data", default=os.path.join(REPO, "datasets", "people", "data.yaml"))
    p.add_argument("--weights", default=os.path.join(REPO, "models", "yolo11n.pt"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="mps", help="mps (Apple GPU), cpu, or a CUDA id")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--out", default=os.path.join(REPO, "models", "people_yolo11n.pt"))
    a = p.parse_args()
    if os.path.abspath(a.out) in {os.path.join(REPO, "models", n) for n in
                                  ("yolo11n.pt", "vehicles_yolo11n.pt", "vehicles_yolo11n_v1.pt")}:
        sys.exit("refusing to overwrite an existing model file; choose another --out")
    if not os.path.isfile(a.data):
        sys.exit(f"No dataset {a.data}: run sim/scripts/collect_people.sh first")
    os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

    from ultralytics import YOLO
    t0 = time.time()
    run = os.path.join(REPO, "runs", "detect")
    YOLO(a.weights).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                          workers=a.workers, patience=a.patience, project=run, name="people", exist_ok=True,
                          seed=0, deterministic=False, flipud=0.5, fliplr=0.5, max_det=500,
                          amp=False, plots=True, verbose=True)
    best = os.path.join(run, "people", "weights", "best.pt")
    shutil.copy(best, a.out)
    m = YOLO(a.out).val(data=a.data, imgsz=a.imgsz, batch=a.batch, device=a.device, plots=False,
                        project=run, name="people_val", exist_ok=True, verbose=False, max_det=500)
    metrics = {"weights": os.path.relpath(a.out, REPO), "start_weights": os.path.relpath(a.weights, REPO),
               "data": os.path.relpath(a.data, REPO), "epochs": a.epochs, "imgsz": a.imgsz,
               "train_minutes": round((time.time() - t0) / 60, 1),
               "all": {"precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
                       "mAP50": round(m.box.map50, 4), "mAP50-95": round(m.box.map, 4)},
               "run_dir": "runs/detect/people"}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(metrics, f, indent=2)
    v = metrics["all"]
    print(f"\nTRAINED in {metrics['train_minutes']} min -> {metrics['weights']}")
    print(f"  person  precision {v['precision']:.3f}  recall {v['recall']:.3f}  "
          f"mAP50 {v['mAP50']:.3f}  mAP50-95 {v['mAP50-95']:.3f}")


if __name__ == "__main__":
    main()
