#!/usr/bin/env python3
"""synth_cp_variants.py — 外部对照 / 可控性臂的 Copy-Paste 变体（2026-12-05，20 号笔记）
==========================================================================
与 synth_copypaste.py（A1 = CDFF-cp）共用同一批前景 RGBA 与背景，只改「条件」：

  --mode rand   A1rand：Ghiasi 2021 Simple Copy-Paste 式的**无指定**粘贴
                  背景  = 从 pool 全部背景中随机抽（打破 CDFF 的背景配对）
                  尺寸  = short_640 ~ log-uniform[4, 96]（不用 CDFF 尺寸规划）
                  位置  = 图内均匀随机（不用 CDFF 的天空区域放置）
  --mode tgt    Atgt：CDFF 的**指定条件**演示 —— 把 600 张全部投放到 tiny 档
                  背景  = 与 A1 相同（同 sample_id 配对）
                  中心  = 与 A1 相同
                  尺寸  = short_640 ~ log-uniform[4, 16]（只改尺寸这一个条件）

随机数按 sample_id 确定性派生 → 与训练 seed 无关、可复现。
short_640 = bbox 短边 × 640 / max(W, H)（与 pool manifest 同口径）。
输出 data/syn/{a1_rand|a_tgt}/{images,labels,manifest.json}
用法：python synth_cp_variants.py --mode rand|tgt [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image

DOWN = Path(__file__).resolve().parent.parent
POOL = DOWN / "data" / "syn" / "pool"
SRC = DOWN.parents[1] / "app" / "output_images"
START, JPEG_Q = 400000, 92
CFG = {
    "rand": {"out": "a1_rand", "lo": 4.0, "hi": 96.0},
    "tgt": {"out": "a_tgt", "lo": 4.0, "hi": 16.0},
}


def rng_for(sid: str, mode: str) -> random.Random:
    h = hashlib.sha256(f"{mode}:{sid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def logu(r: random.Random, lo: float, hi: float) -> float:
    return math.exp(r.uniform(math.log(lo), math.log(hi)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(CFG))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    c = CFG[a.mode]
    out = DOWN / "data" / "syn" / c["out"]
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    pm = json.loads((POOL / "manifest.json").read_text())["samples"]
    bg_ids = [int(r["sample_id"][1:]) for r in pm if (SRC / f"session_{START + int(r['sample_id'][1:])}_bg.png").exists()]
    rows, miss = [], 0
    for r in pm[: a.limit or None]:
        sid = r["sample_id"]; i = int(sid[1:])
        R = rng_for(sid, a.mode)
        fg_p = SRC / f"session_{START + i}_drone_rgba_0.png"
        bg_i = R.choice(bg_ids) if a.mode == "rand" else i
        bg_p = SRC / f"session_{START + bg_i}_bg.png"
        if not (bg_p.exists() and fg_p.exists()):
            miss += 1; continue
        bg = Image.open(bg_p).convert("RGBA"); W, H = bg.size
        fg = Image.open(fg_p).convert("RGBA")
        fg = fg.crop(fg.split()[-1].getbbox())
        fw, fh = fg.size
        s640 = logu(R, c["lo"], c["hi"])
        short_px = s640 * max(W, H) / 640.0
        k = short_px / min(fw, fh)
        bw, bh = max(1, round(fw * k)), max(1, round(fh * k))
        if bw >= W or bh >= H:  # 极端情况缩回图内
            k2 = min((W - 2) / bw, (H - 2) / bh); bw, bh = max(1, int(bw * k2)), max(1, int(bh * k2))
        if a.mode == "rand":
            x0 = R.randint(0, W - bw); y0 = R.randint(0, H - bh)
        else:
            cx = (r["bbox_px"][0] + r["bbox_px"][2]) / 2; cy = (r["bbox_px"][1] + r["bbox_px"][3]) / 2
            x0 = int(round(min(max(cx - bw / 2, 0), W - bw))); y0 = int(round(min(max(cy - bh / 2, 0), H - bh)))
        bg.alpha_composite(fg.resize((bw, bh), Image.LANCZOS), (x0, y0))
        bg.convert("RGB").save(out / "images" / f"{sid}.jpg", "JPEG", quality=JPEG_Q)
        xc, yc = (x0 + bw / 2) / W, (y0 + bh / 2) / H
        (out / "labels" / f"{sid}.txt").write_text(f"0 {xc:.6f} {yc:.6f} {bw / W:.6f} {bh / H:.6f}\n")
        rows.append({"sample_id": sid, "image": f"images/{sid}.jpg", "W": W, "H": H, "bg_from": f"d{bg_i:04d}",
                     "bbox_px": [x0, y0, x0 + bw, y0 + bh], "short_640": round(min(bw, bh) * 640 / max(W, H), 2),
                     "stage": f"CP_{a.mode}", "paired_pool_stage": r["stage"]})
    (out / "manifest.json").write_text(json.dumps({"arm": c["out"], "mode": a.mode, "size_range_s640": [c["lo"], c["hi"]],
                                                   "samples": rows}, indent=1))
    s = sorted(x["short_640"] for x in rows)
    print(f"[OK] {c['out']} {len(rows)} 张，缺失 {miss}；short_640 p5/p50/p95 = "
          f"{s[len(s)//20]:.1f}/{s[len(s)//2]:.1f}/{s[len(s)*19//20]:.1f}")
    return 0 if miss == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
