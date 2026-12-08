#!/usr/bin/env python3
"""synth_sd_vanilla.py — Asd：通用 AIGC 对照（vanilla SD1.5 inpaint，2026-12-05，20 号笔记）
=====================================================================================
对照设定（刻意「无 CDFF」）：
  - 背景 / 框：直接复用 a1_rand 的 manifest（随机背景、随机位置、log-uniform 尺寸）→ 无缺口匹配、无尺寸规划
  - 渲染：SD1.5 基座 + StableDiffusionInpaintPipeline（4 通道 UNet，diffusers legacy 掩膜混合）
          无 LoRA、无 ControlNet、无质量门；固定通用 prompt
  - 小框处理：以框为中心取边长 max(3×长边, 96) 的方形上下文 → 缩放到 512 → 重绘 → 缩回贴回
  - 标签 = 指定框（黑盒 AIGC 的通常做法：「要求它画在这里」，不核验画没画出来）
→ 后续用 control_fidelity.py 统计「指定框内是否真的出现目标」，作为可控性对比证据。
用法：python synth_sd_vanilla.py [--limit N] [--steps 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

DOWN = Path(__file__).resolve().parent.parent
SRC = DOWN.parents[1] / "app" / "output_images"
SD15 = DOWN.parents[2] / "0-model" / "stable-diffusion-v1-5"
RAND = DOWN / "data" / "syn" / "a1_rand"
OUT = DOWN / "data" / "syn" / "a_sd"
START, JPEG_Q = 400000, 92
PROMPT = "a small quadcopter drone flying in the sky, photo, realistic"
NEG = "text, watermark, blurry, cartoon"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seeds", default="", help="如 0,1,2：只生成这些 seed 的 A1 臂用到的 sample_id")
    a = ap.parse_args()
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(SD15), torch_dtype=torch.float16,
                                                          safety_checker=None, requires_safety_checker=False,
                                                          local_files_only=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    (OUT / "images").mkdir(parents=True, exist_ok=True); (OUT / "labels").mkdir(parents=True, exist_ok=True)
    rs = json.loads((RAND / "manifest.json").read_text())["samples"]
    if a.seeds:  # 只生成这些 seed 的 A1 臂真正用到的 sample_id（省掉一半以上 GPU 时间）
        need = set()
        for s in [int(x) for x in a.seeds.split(",")]:
            t = DOWN / ("arms_v2" if s == 0 else f"arms_v2_s{s}") / "A1" / "train.txt"
            need |= {Path(l).stem for l in t.read_text().split() if "/syn/a1_cp/" in l}
        rs = [r for r in rs if r["sample_id"] in need]
        print(f"[sd] seeds {a.seeds} 需要 {len(rs)} 张", flush=True)
    rows = []
    import time; t0 = time.time()
    for k, r in enumerate(rs[: a.limit or None]):
        sid = r["sample_id"]
        if (OUT / "images" / f"{sid}.jpg").exists() and (OUT / "labels" / f"{sid}.txt").exists():
            rows.append({**r, "stage": "SD_vanilla"}); continue
        bg_i = int(r["bg_from"][1:])
        bg = Image.open(SRC / f"session_{START + bg_i}_bg.png").convert("RGB"); W, H = bg.size
        x0, y0, x1, y1 = r["bbox_px"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = int(min(max(3 * max(x1 - x0, y1 - y0), 96), W, H))
        cx0 = int(min(max(cx - side / 2, 0), W - side)); cy0 = int(min(max(cy - side / 2, 0), H - side))
        crop = bg.crop((cx0, cy0, cx0 + side, cy0 + side)).resize((512, 512), Image.LANCZOS)
        s = 512 / side
        m = Image.new("L", (512, 512), 0)
        mx0, my0, mx1, my1 = [int(round(v)) for v in ((x0 - cx0) * s, (y0 - cy0) * s, (x1 - cx0) * s, (y1 - cy0) * s)]
        m.paste(255, (max(mx0 - 4, 0), max(my0 - 4, 0), min(mx1 + 4, 512), min(my1 + 4, 512)))
        g = torch.Generator("cuda").manual_seed(int(sid[1:]))
        gen = pipe(prompt=PROMPT, negative_prompt=NEG, image=crop, mask_image=m, num_inference_steps=a.steps,
                   guidance_scale=7.5, strength=1.0, generator=g).images[0]
        # 只把掩膜区域（羽化）贴回，避免 VAE 重建改动整个上下文
        mf = m.filter(ImageFilter.GaussianBlur(2))
        merged = Image.composite(gen, crop, mf).resize((side, side), Image.LANCZOS)
        bg.paste(merged, (cx0, cy0))
        bg.save(OUT / "images" / f"{sid}.jpg", "JPEG", quality=JPEG_Q)
        (OUT / "labels" / f"{sid}.txt").write_text((RAND / "labels" / f"{sid}.txt").read_text())
        rows.append({**r, "stage": "SD_vanilla", "ctx_side": side})
        if k % 50 == 0:
            print(f"[sd] {k}/{len(rs)} {(time.time() - t0) / (k + 1):.1f}s/张", flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"arm": "a_sd", "prompt": PROMPT, "steps": a.steps,
                                                   "boxes_from": str(RAND), "samples": rows}, indent=1))
    print(f"[OK] a_sd {len(rows)} 张")
    return 0 if len(rows) == len(rs[: a.limit or None]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
