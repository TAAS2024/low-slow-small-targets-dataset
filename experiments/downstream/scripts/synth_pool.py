#!/usr/bin/env python3
"""synth_pool.py — 一次生成、逐样本记录 V 裁决的合成池（A2 / A2nf / A2g 共用）
=============================================================================
2026-12-03 新增，取代 synth.py 用于 M0 的「校验器有没有下游价值」判定。

为什么不用 synth.py
-------------------
1. synth.py 不调用校验器 → a2_cdff 与 a2_nofilter 两次合成只差随机性，无法隔离 V。
2. synth.py 把输出强制 resize 到 1024²，但 CDFF 实际输出是背景原分辨率
   （例 1280×721），bbox 又按 1024 归一化 → 宽高比被拉伸且标注偏移。

本脚本的设计：**同一批样本只生成一次**，每条都过完整 V（S6→S7→S8→S9，θ0），
把 passed / failure_code / 背景 BRISQUE 写进 manifest。下游臂从同一个池里取：
  A2nf = 池中随机 N 张（V 关）
  A2   = 池中 V 通过的随机 N 张
  A2g  = V2 背景闸门通过 ∧ V 通过（A4 架构的产出口径）
→ 三臂共享同一生成分布，唯一变量是「选不选」，这是 A2 vs A2nf 能给因果的前提。

YOLO 标签按图像**自身** W/H 归一化；图像以原分辨率存 JPEG（训练时 imgsz 统一缩放）。
中间产物逐批删除，只留 JPEG + txt + manifest（峰值占用 < 1 GB）。

用法
----
  python synth_pool.py --n 1600 --distances 60,90,120,180 --seed 7 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构")
WS = ROOT / "0-workspace"
BCD = WS / "experiments" / "bcd"
DOWN = WS / "experiments" / "downstream"
sys.path.insert(0, str(BCD))
sys.path.insert(0, str(WS))

JPEG_Q = 92


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=7)          # ≠ bcd 的 seed 0，避免与闭环 run 共用背景序列
    ap.add_argument("--distances", default="")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--start-session", type=int, default=400000)
    ap.add_argument("--out", default=str(DOWN / "data" / "syn" / "pool"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    import harness
    import loop_driver as LD
    from adapters import to_validator_sample
    from PIL import Image

    if a.distances:
        harness.DISTANCES = [float(x) for x in a.distances.split(",") if x.strip()]
        print(f"[pool] DISTANCES = {harness.DISTANCES}", flush=True)
    items = harness.plan(n=a.n, seed=a.seed)

    out = Path(a.out)
    raw = out / "_raw"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    man_p = out / "manifest.json"
    idx = {}
    if a.resume and man_p.exists():
        idx = {r["sample_id"]: r for r in json.loads(man_p.read_text())["samples"]}
        print(f"[pool] resume：已有 {len(idx)}", flush=True)

    engine = harness.load_engine()
    pipe = LD.build_pipeline()
    theta0 = pipe.get_thresholds()
    rgbq = pipe.s0.rgb
    t0, n_new = time.time(), 0

    for i in range(0, len(items), a.chunk):
        batch = [it for it in items[i:i + a.chunk] if it["sample_id"] not in idx]
        if not batch:
            continue
        ents = harness.generate_batch(engine, batch, raw, flush_every=len(batch),
                                      start_session=a.start_session + i)
        by_id = {it["sample_id"]: it for it in batch}
        for e in ents:
            sid = e["sample_id"]
            if not e.get("bbox") or not e.get("rgb"):
                continue
            s = to_validator_sample(e, raw)
            r = pipe.validate(s)
            H, W = s["rgb"].shape[:2]
            bgp = raw / "samples" / sid / "bg.png"
            bg_bq = None
            if bgp.exists():
                import numpy as np
                bg_bq = round(float(rgbq.brisque_score(np.array(Image.open(bgp).convert("RGB")))), 2)
            src = raw / e["rgb"]
            with Image.open(src) as im:
                im.convert("RGB").save(out / "images" / f"{sid}.jpg", "JPEG", quality=JPEG_Q)
            x0, y0, x1, y1 = [float(v) for v in e["bbox"]]
            w, h = x1 - x0, y1 - y0
            if w <= 1 or h <= 1:
                continue
            (out / "labels" / f"{sid}.txt").write_text(
                f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {w / W:.6f} {h / H:.6f}\n")
            it = by_id.get(sid, {})
            idx[sid] = {
                "sample_id": sid, "image": f"images/{sid}.jpg", "W": W, "H": H,
                "scene": e.get("scene"), "weather": e.get("weather"),
                "time_of_day": e.get("time_of_day"), "distance": e.get("distance"),
                "target_px": e.get("target_px"), "bbox_px": [round(v, 2) for v in (x0, y0, x1, y1)],
                # 统一尺度：imgsz=640 下的目标短边（与 real 侧同口径，见 build_arms_v2.py）
                "short_640": round(min(w, h) * 640.0 / max(W, H), 2),
                "passed": bool(r.passed), "failure_code": r.failure_code,
                "stage": LD.stage_of(r.failure_code), "bg_brisque": bg_bq,
                "gate_ok": (bg_bq is not None and bg_bq <= theta0["brisque_thr"] - 1.0),
                "background": it.get("background"), "gen_seed": e.get("gen_seed"),
            }
            n_new += 1
        for it in batch:
            shutil.rmtree(raw / "samples" / it["sample_id"], ignore_errors=True)
        man_p.write_text(json.dumps({"theta0": theta0, "seed": a.seed,
                                     "distances": harness.DISTANCES,
                                     "samples": sorted(idx.values(), key=lambda r: r["sample_id"])},
                                    indent=1))
        el = time.time() - t0
        npass = sum(r["passed"] for r in idx.values())
        print(f"[pool] {len(idx)}/{a.n} (V pass {npass}) {el / max(n_new, 1):.1f}s/样本 "
              f"ETA {el / max(n_new, 1) * (a.n - len(idx)) / 3600:.1f} h", flush=True)

    shutil.rmtree(raw / "samples", ignore_errors=True)
    print(f"[pool] done {len(idx)} → {man_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
