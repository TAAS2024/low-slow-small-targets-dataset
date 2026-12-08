#!/usr/bin/env python3
"""框内目标检出率：用 A0（纯真实）检测器在合成图上检测，统计 GT 框被检出的比例（IoU>=0.3, conf>=0.1）。
同一组随机框：a1_rand（粘贴） vs a_sd（vanilla SD inpaint），按 GT 短边@640 分档。"""
import json, sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO
DS = Path(__file__).resolve().parents[1]
W = DS / "runs_v2/A0_s0/weights/last.pt"
m = YOLO(str(W))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0
def tier(s):
    return "tiny" if s < 16 else "small" if s < 24 else "medium" if s < 32 else "large"
res = {}
for arm in ["a1_rand", "a_sd", "a1_cp"]:
    d = DS / "data/syn" / arm
    imgs = sorted((d / "images").glob("*.jpg"))
    stat = {t: [0, 0] for t in ["tiny", "small", "medium", "large"]}
    for i in range(0, len(imgs), 32):
        batch = imgs[i:i+32]
        for p, r in zip(batch, m.predict([str(x) for x in batch], imgsz=640, conf=0.1, verbose=False)):
            H, W_ = r.orig_shape; sc = 640 / max(H, W_)
            pred = r.boxes.xyxy.cpu().numpy().tolist()
            lab = d / "labels" / (p.stem + ".txt")
            for ln in lab.read_text().split("\n"):
                if not ln.strip(): continue
                _, cx, cy, w, h = map(float, ln.split())
                g = [(cx-w/2)*W_, (cy-h/2)*H, (cx+w/2)*W_, (cy+h/2)*H]
                t = tier(min(w*W_, h*H) * sc)
                stat[t][1] += 1
                stat[t][0] += any(iou(g, q) >= 0.3 for q in pred)
    tot = [sum(v[0] for v in stat.values()), sum(v[1] for v in stat.values())]
    res[arm] = {"tiers": stat, "total": tot}
    print(arm, {k: f"{v[0]}/{v[1]}={v[0]/max(v[1],1):.3f}" for k, v in stat.items()}, f"ALL {tot[0]}/{tot[1]}={tot[0]/tot[1]:.3f}", flush=True)
(DS / "eval_dut/presence_check.json").write_text(json.dumps({"weights": str(W), "iou": 0.3, "conf": 0.1, "res": res}, indent=1))
