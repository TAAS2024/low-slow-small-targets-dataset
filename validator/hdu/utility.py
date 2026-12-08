"""U 层 — 训练价值打分（不否决）。

用**任务检测器**（下游在真实数据上训好的 YOLO，如 runs_v2/A0_s*/weights/last.pt）代替 COCO yolov8n。
对每张合成图：取与 GT IoU ≥ iou_thr 的最高置信 conf_hit（无则 0）。
  hardness = 1 − conf_hit         （A0 漏检/低分 → 难正样本，信息量大）
可训练性：U 的打分器本身就是闭环里被训练的那个检测器 —— 每轮用「真实 + 上一轮选出的合成」
重训后，再给下一批合成打分，hardness 随检测器变强而迁移（curriculum）。
"""
from __future__ import annotations

import numpy as np


def iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class TaskUtility:
    def __init__(self, weights: list[str], imgsz: int = 640, iou_thr: float = 0.3, device=0):
        from ultralytics import YOLO
        self.models = [YOLO(w) for w in weights]
        self.imgsz, self.iou_thr, self.device = imgsz, iou_thr, device

    def score(self, img_paths: list[str], boxes: list, batch: int = 16) -> list[dict]:
        out = []
        for i in range(0, len(img_paths), batch):
            ps, bs = img_paths[i:i + batch], boxes[i:i + batch]
            per_model = []
            for m in self.models:
                res = m.predict(ps, imgsz=self.imgsz, conf=0.001, iou=0.6, device=self.device, verbose=False, max_det=50)
                hits = []
                for r, gt in zip(res, bs):
                    best = 0.0
                    if r.boxes is not None and len(r.boxes):
                        xy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
                        for b, c in zip(xy, cf):
                            if iou_xyxy(b, gt) >= self.iou_thr:
                                best = max(best, float(c))
                    hits.append(best)
                per_model.append(hits)
            arr = np.array(per_model)          # (n_models, batch)
            for j in range(arr.shape[1]):
                c = float(arr[:, j].mean())
                out.append({"u_conf": round(c, 4), "u_conf_sd": round(float(arr[:, j].std()), 4),
                            "u_hard": round(1.0 - c, 4)})
        return out
