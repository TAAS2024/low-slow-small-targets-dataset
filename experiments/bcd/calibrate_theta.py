#!/usr/bin/env python3
"""C 线 θmax 标定（CPU，不碰 GPU）。

在一个已完成 run 的 round-0 样本上：
  · 有 cycle_*/scored.jsonl → 用其中 passed 记录的 brisque；
  · 没有（A1_v2 是在落盘补丁之前启动的）→ 对 manifest 中 round-0 的 final_rgb
    离线重算 BRISQUE，取 brisque ≤ θ0 的样本（即 V6 这一关当前通过的集合）。
θmax.brisque = 让「当前通过集」只保留 keep 比例的阈值（默认 0.5 → 中位数）。
conf_thr：无原始量落盘，固定 +0.05；kl/size/iou 不收紧（保持 θ0）。
用法: python3 calibrate_theta.py out_B_A1_v2 [--keep 0.5]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_driver as LD  # noqa: E402  (sys.path)
from loop.ratchet import calibrate_theta_max  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--keep", type=float, default=0.5)
a = ap.parse_args()
run = HERE / a.run

# build_pipeline() 全部用构造默认值（RGBQualityChecker 45.0 / DetectionValidator 0.25）；
# 这里不加载 YOLO（省内存）。只写这两个键，其余键由 closed_loop_driver 用 θ0 补齐。
TH0 = {"brisque_thr": 45.0, "conf_thr": 0.25}

vals = []
for cd in sorted(run.glob("cycle_*")):
    sj = cd / "scored.jsonl"
    if sj.exists():
        for line in sj.read_text().splitlines():
            r = json.loads(line)
            if r.get("round") == 0 and r.get("passed"):
                vals.append(r["brisque"])
        continue
    m = json.loads((cd / "manifest.json").read_text())
    for e in (m["samples"] if isinstance(m, dict) else m):
        if not e["sample_id"].endswith("_r0"):
            continue
        b = float(LD.brisque_score(np.array(Image.open(cd / e["rgb"]).convert("RGB"))))
        if b <= TH0["brisque_thr"]:
            vals.append(b)
if not vals:
    sys.exit("no samples")
tm = calibrate_theta_max([{"brisque": v} for v in vals], {"brisque_thr": TH0["brisque_thr"]},
                         floor_rate=a.keep, steps=200, margin=1.0)
out = dict(TH0); out.update(tm); out["conf_thr"] = round(TH0["conf_thr"] + 0.05, 4)
dst = HERE / "_reports" / "theta_max.json"; dst.parent.mkdir(exist_ok=True)
dst.write_text(json.dumps(out, indent=1))
print(f"n={len(vals)} brisque median={np.median(vals):.2f}\nθ0={TH0}\nθmax={out}\n→ {dst}")
