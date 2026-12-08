#!/usr/bin/env python3
"""synth_copypaste.py — A1 Copy-Paste 硬粘贴基线（2026-12-04，13 号笔记，验收③）
=====================================================================
设计：与合成池 pool/ 的 1200 张**逐样本配对**，只去掉 CDFF 融合这一个变量：
  同一张背景      app/output_images/session_{400000+i}_bg.png
  同一个无人机    session_{400000+i}_drone_rgba_0.png（alpha 裁到前景外接框）
  同一位置/尺寸   pool manifest 的 bbox_px（resize 到该框后 alpha 合成）
  不做            光照匹配 / 深度一致 / 模糊衰减 / 色彩协调（即 CDFF 的全部「融合」环节）
标签直接复用 bbox_px → 与 pool 同一 YOLO 标签，尺寸分布逐样本一致。
输出 data/syn/a1_cp/{images,labels,manifest.json}，manifest 字段与 pool 对齐（passed/gate_ok 置 None）。
用法：python synth_copypaste.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

DOWN = Path(__file__).resolve().parent.parent
POOL = DOWN / "data" / "syn" / "pool"
OUT = DOWN / "data" / "syn" / "a1_cp"
SRC = DOWN.parents[1] / "app" / "output_images"
START, JPEG_Q = 400000, 92


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pm = json.loads((POOL / "manifest.json").read_text())["samples"]
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    rows, miss = [], 0
    for r in pm[: a.limit or None]:
        i = int(r["sample_id"][1:])
        bg_p, fg_p = SRC / f"session_{START + i}_bg.png", SRC / f"session_{START + i}_drone_rgba_0.png"
        if not (bg_p.exists() and fg_p.exists()):
            miss += 1; continue
        bg = Image.open(bg_p).convert("RGBA")
        if bg.size != (r["W"], r["H"]):
            miss += 1; continue
        fg = Image.open(fg_p).convert("RGBA")
        fg = fg.crop(fg.split()[-1].getbbox())
        x0, y0, x1, y1 = [int(round(v)) for v in r["bbox_px"]]
        fg = fg.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.LANCZOS)
        bg.alpha_composite(fg, (x0, y0))
        bg.convert("RGB").save(OUT / "images" / f"{r['sample_id']}.jpg", "JPEG", quality=JPEG_Q)
        (OUT / "labels" / f"{r['sample_id']}.txt").write_text(
            (POOL / "labels" / f"{r['sample_id']}.txt").read_text())
        rows.append({**r, "image": f"images/{r['sample_id']}.jpg", "passed": None, "gate_ok": None,
                     "stage": "CP", "failure_code": None, "paired_pool_stage": r["stage"]})
    (OUT / "manifest.json").write_text(json.dumps({"arm": "a1_cp", "paired_with": str(POOL),
                                                   "samples": rows}, indent=1))
    print(f"[OK] a1_cp {len(rows)} 张，缺失 {miss}")
    return 0 if miss == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
