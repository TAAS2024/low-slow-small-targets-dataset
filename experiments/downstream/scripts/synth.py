#!/usr/bin/env python3
"""CDFF 合成 + 立即转 YOLO 格式 + 删中间产物（D 盘空间受限的硬约束）。

为什么必须边生成边转
--------------------
一对 CDFF 样本落盘 11 张 PNG（final_rgb / drone_clean / drone_rgba / bg /
bg_depth / bg_seg / ir / bbox ...），单对约 10–20 MB。2,400 对要 24–48 GB，
而 D 盘只剩 17 GB。所以每生成 CHUNK 对就立刻转成 640px JPEG + YOLO txt，
然后删掉 _raw 里的样本目录，峰值占用控制在 1 GB 内。

可断点续跑
----------
已转换的 sample_id 记录在 <out>/manifest.json，重跑自动跳过。

用法
----
  python synth.py --arm a2_cdff --n 2400 --seed 0 --distances 30,40,55,75,95,120,150,180
  python synth.py --arm a2_cdff --n 2400 --seed 0 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

# harness 会自己设置离线变量，但要在 import 之前设好才生效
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
EDGE = 1024  # CDFF 输出画布


def harvest(raw_dir: Path, out_dir: Path, allowed: set[str]) -> int:
    """读 _raw/manifest.json，把 allowed 里的样本转成 YOLO 格式。"""
    import numpy as np
    from PIL import Image

    man_p = raw_dir / "manifest.json"
    if not man_p.exists():
        return 0
    man = json.loads(man_p.read_text())
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    idx = {}
    idx_p = out_dir / "manifest.json"
    if idx_p.exists():
        idx = {r["sample_id"]: r for r in json.loads(idx_p.read_text()).get("samples", [])}

    n = 0
    for rec in man.get("samples", []):
        sid = rec["sample_id"]
        if sid not in allowed or sid in idx:
            continue
        bbox = rec.get("bbox")
        rgb_rel = rec.get("rgb")
        if not bbox or not rgb_rel:
            continue
        src = raw_dir / rgb_rel
        if not src.exists():
            continue

        dst_img = img_dir / f"{sid}.jpg"
        with Image.open(src) as im:
            im = im.convert("RGB")
            if im.size != (EDGE, EDGE):
                im = im.resize((EDGE, EDGE), Image.LANCZOS)
            im.save(dst_img, "JPEG", quality=JPEG_Q, optimize=True)

        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        if w <= 2 or h <= 2:
            continue
        cx, cy = (x0 + x1) / 2 / EDGE, (y0 + y1) / 2 / EDGE
        (lbl_dir / f"{sid}.txt").write_text(
            f"0 {cx:.6f} {cy:.6f} {w / EDGE:.6f} {h / EDGE:.6f}\n")

        idx[sid] = {
            "sample_id": sid,
            "image": f"images/{sid}.jpg",
            "scene": rec.get("scene"),
            "time_of_day": rec.get("time_of_day"),
            "weather": rec.get("weather"),
            "distance": rec.get("distance"),
            "target_px": rec.get("target_px"),
            "bbox_px": [round(v, 2) for v in bbox],
            "short_px": round(min(w, h), 2),
            "gen_seed": rec.get("gen_seed"),
        }
        n += 1

    idx_p.write_text(json.dumps({
        "arm": out_dir.name,
        "canvas": EDGE,
        "samples": sorted(idx.values(), key=lambda r: r["sample_id"]),
    }, indent=1))
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="a2_cdff / a2_nofilter / ...")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distances", default="",
                    help="逗号分隔，覆盖 harness.DISTANCES；留空用默认")
    ap.add_argument("--chunk", type=int, default=40, help="每批生成多少对后转存并清理")
    ap.add_argument("--start-session", type=int, default=200000)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from harness import generate_batch, load_engine, plan

    out_dir = DOWN / "data" / "syn" / a.arm
    raw_dir = out_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 构造计划
    dists = [float(x) for x in a.distances.split(",") if x.strip()] or None
    if dists:
        import harness
        harness.DISTANCES = dists
        print(f"[synth] 覆盖 DISTANCES = {dists}")
        print(f"[synth] 对应目标 px  = {[round(3600 / max(d, 25), 1) for d in dists]}")
    items = plan(n=a.n, seed=a.seed)

    done: set[str] = set()
    if a.resume and (out_dir / "manifest.json").exists():
        done = {r["sample_id"] for r in json.loads((out_dir / "manifest.json").read_text())["samples"]}
        print(f"[synth] resume：已有 {len(done)} 对，跳过")

    engine = load_engine()
    t0 = time.time()
    total_new = 0

    for i in range(0, len(items), a.chunk):
        batch = [it for it in items[i:i + a.chunk] if it["sample_id"] not in done]
        if not batch:
            continue
        ids = {it["sample_id"] for it in batch}
        generate_batch(engine, batch, raw_dir, flush_every=len(batch),
                       start_session=a.start_session + i)

        n_new = harvest(raw_dir, out_dir, ids)
        total_new += n_new

        # 删掉这一批的中间产物，只留 manifest 记录
        for sid in ids:
            shutil.rmtree(raw_dir / "samples" / sid, ignore_errors=True)
        done |= ids

        el = time.time() - t0
        rate = el / max(total_new, 1)
        eta = rate * (a.n - len(done)) / 60
        print(f"[synth] {len(done)}/{a.n} 已转存 {total_new} 张, "
              f"{rate:.1f}s/对, ETA {eta:.0f} min", flush=True)

    # 收尾：删空的 samples 目录与残留
    shutil.rmtree(raw_dir / "samples", ignore_errors=True)
    print(f"\n[OK] {out_dir} 共 {len(done)} 对，用时 {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
