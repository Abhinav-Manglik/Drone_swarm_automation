"""YOLO model manager: picks the weights for a mode and a source, loads each file once, runs it.

Which model (surveillance/config/surveillance.json, "modes" -> "model"):
    simulator cameras -> the model trained on simulator images (vehicles: models/vehicles_yolo11n.pt;
                         people: models/people_yolo11n.pt)
    video / photos    -> the pretrained COCO model models/yolo11n.pt (real-world images)
If a mode's model file is missing (e.g. the people model is not trained yet) its "fallback_model"
is used and a warning is shown on the page. The class names come from each model file itself; a
mode only keeps the classes listed for that model. Weights are only read, never written.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from common.yolo_util import REPO


class ModelManager:
    def __init__(self, models_cfg: dict, device: Optional[str] = None):
        self.cfg, self.device = models_cfg, device
        self._models: Dict[str, object] = {}
        self._lock = threading.Lock()

    def path(self, key: str) -> str:
        w = self.cfg[key]["weights"]
        return w if os.path.isabs(w) else os.path.join(REPO, w)

    def exists(self, key: str) -> bool:
        return key in self.cfg and os.path.isfile(self.path(key))

    def resolve(self, mode_cfg: dict, source_kind: str) -> Tuple[Optional[str], Optional[str]]:
        """(model key, warning) for a mode on a source kind ("sim" or "video")."""
        key = mode_cfg.get("model", {}).get(source_kind)
        if key and self.exists(key):
            return key, None
        fb = mode_cfg.get("fallback_model")
        if fb and self.exists(fb):
            return fb, (f"{self.cfg.get(key, {}).get('weights', key)} not found: using the fallback model "
                        f"{self.cfg[fb]['weights']} (pretrained on real photos; weak on simulator images). "
                        f"Train the people model: sim/scripts/collect_people.sh, then python -m tools.train_people.")
        return None, f"no model file for this mode ({key})"

    def get(self, key: str):
        with self._lock:
            if key not in self._models:
                from common.yolo_util import load_yolo
                self._models[key] = load_yolo(self.cfg[key]["weights"])
            return self._models[key]

    def names(self, key: str) -> Dict[int, str]:
        return {int(k): str(v) for k, v in self.get(key).names.items()}

    def detect(self, key: str, frame, conf: float, keep: Sequence[str]) -> List[dict]:
        from common.yolo_util import predict
        names = self.names(key)
        ids = [k for k, v in names.items() if v in keep] if keep else None
        model = self.get(key)
        with self._lock:                                   # one inference at a time
            dets = predict(model, frame, conf, ids, int(self.cfg[key].get("imgsz", 960)), self.device)
        return [{"box": [round(v, 1) for v in b], "conf": round(c, 3), "cls_id": k, "cls": n}
                for b, c, k, n in dets]

    def info(self) -> List[dict]:
        out = []
        for key, m in self.cfg.items():
            item = {"key": key, "weights": m["weights"], "exists": self.exists(key), "note": m.get("note", ""),
                    "loaded": key in self._models}
            if key in self._models:
                item["classes"] = list(self.names(key).values())
            out.append(item)
        return out
