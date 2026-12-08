#!/usr/bin/env python3
"""render_gap.py — CDFF-G：缺口条件化重渲染（12-05，17 号笔记 §G）

复用 synth_pool 已生成的中间件（app/output_images/session_4000xx_{bg,drone_rgba_0}.png），
不再挑样本，而是把 D 层诊断出的差距变成**渲染条件**：

  G-geom   每个样本配一帧随机真实参考帧 ref，目标的 (short_640, log_ar, cx, cy) 取 ref（+抖动）
           → drone_rgba 各向异性缩放到 ref 的宽高比，按 ref 的位置/尺寸粘贴
  G-blur   目标局部光学/运动模糊（只作用于目标 patch，环区不动）→ 修正 sharp/edge_ratio
  G-sensor 整图成像链（gap_condition.sensor_model）：去饱和/色调/极性/模糊/噪声/JPEG

与 A2nf 共享同一批背景和同一批无人机外观 → A2G vs A2nf 的唯一变量是「条件化渲染」。

用法：
  python render_gap.py --out data/syn/pool_g --variant full          # 生成 1200 张
  python render_gap.py --audit 400 --variant full,geom,geom_blur      # 只算 AUC/KS，不落盘
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DOWN = Path(__file__).resolve().parent.parent
WS = DOWN.parents[1]
sys.path.insert(0, str(WS)); sys.path.insert(0, str(WS / "generator"))
from gap_condition import RealRef, sensor_model, warp_rgba_aspect  # noqa: E402

POOL = DOWN / "data" / "syn" / "pool"
CACHE = POOL / "_hdu_feat_cache.json"
INTER = WS / "app" / "output_images"
START = 400000

VARIANTS = {
    #           geom   tblur          sensor-cfg
    "geom":      (True, None,         None),
    "geom_blur": (True, (0.5, 1.4),   None),
    "full":      (True, (0.5, 1.4),   {"pol_follow": 1.0}),
    "full_tb2":  (True, (0.8, 2.0),   {"pol_follow": 1.0}),
    "sens_only": (False, (0.5, 1.4),  {"pol_follow": 1.0}),
}


def render_one(i: int, rec: dict, ref: dict, rng: random.Random, variant: str):
    geom, tblur, scfg = VARIANTS[variant]
    bg = Image.open(INTER / f"session_{START + i}_bg.png").convert("RGB")
    W, H = bg.size
    rgba = Image.open(INTER / f"session_{START + i}_drone_rgba_0.png").convert("RGBA")
    if geom:
        j = 0.04
        cx = float(np.clip(ref["cx"] + rng.uniform(-j, j), 0.06, 0.94))
        cy = float(np.clip(ref["cy"] + rng.uniform(-j, j), 0.06, 0.90))
        lar = float(np.clip(ref["log_ar"] + rng.uniform(-0.08, 0.08), -0.4, 1.6))
        s640 = float(np.clip(ref["short_640"] * rng.uniform(0.9, 1.1), 6, 80))
    else:
        x0, y0, x1, y1 = rec["bbox_px"]
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        lar = math.log(max(x1 - x0, 1) / max(y1 - y0, 1))
        s640 = rec["short_640"]
    crop = warp_rgba_aspect(rgba, lar)            # 前景外接框 + 各向异性缩放
    cw, chh = crop.size
    short = s640 * max(W, H) / 640.0
    sc = short / max(1, min(cw, chh))
    nw, nh = max(2, round(cw * sc)), max(2, round(chh * sc))
    ds_ratio = max(cw, chh) / max(nw, nh)
    patch = crop.resize((nw, nh), Image.BILINEAR if ds_ratio >= 3 else Image.LANCZOS)
    if tblur:
        sig = rng.uniform(*tblur) * max(1.0, short / 20.0) ** 0.5
        # 目标局部模糊：RGB 与 alpha 一起糊，边界自然软化（离焦 / 大气 / 运动的综合近似）
        pad = int(math.ceil(3 * sig)) + 1
        big = Image.new("RGBA", (nw + 2 * pad, nh + 2 * pad), (0, 0, 0, 0))
        big.paste(patch, (pad, pad))
        # 预乘 alpha 防止黑边
        a = np.asarray(big).astype(np.float32) / 255.0
        pm = Image.fromarray((np.dstack([a[..., :3] * a[..., 3:4], a[..., 3:4]]) * 255).astype(np.uint8), "RGBA")
        pm = np.asarray(pm.filter(ImageFilter.GaussianBlur(sig))).astype(np.float32) / 255.0
        al = pm[..., 3:4]
        rgb = np.where(al > 1e-3, pm[..., :3] / np.maximum(al, 1e-3), 0)
        patch = Image.fromarray((np.dstack([np.clip(rgb, 0, 1), al]) * 255).astype(np.uint8), "RGBA")
        nw, nh = patch.size
    else:
        pad = 0
    px, py = round(cx * W - nw / 2), round(cy * H - nh / 2)
    px = int(np.clip(px, 0, W - nw)); py = int(np.clip(py, 0, H - nh))
    comp = bg.copy(); comp.paste(patch, (px, py), patch)
    alpha = np.asarray(patch)[..., 3]
    mask = np.zeros((H, W), np.uint8); mask[py:py + nh, px:px + nw] = alpha
    ys, xs = np.where(mask > 64)
    box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else \
          [px + pad, py + pad, px + nw - pad, py + nh - pad]
    img = np.asarray(comp)
    if scfg is not None:
        img = sensor_model(img, box, ref, rng, scfg, mask=mask)
    return img, box, W, H


def audit(rows_idx, man, variants, real, seed=0):
    from validator.hdu.features import FEATURE_NAMES, target_features
    from validator.hdu.critic import DomainCritic, batch_distance
    res = {}
    for v in variants:
        ref = RealRef(CACHE, seed=1); rng = random.Random(seed)
        S = []
        for i in rows_idx:
            img, box, *_ = render_one(i, man[i], ref.draw(), rng, v)
            S.append(target_features(img, box))
        c = DomainCritic(names=list(FEATURE_NAMES))
        c.fit_crossfit(real, S, real_groups=[r["video"] for r in real])
        bd = batch_distance(real, S, dims=FEATURE_NAMES)
        res[v] = {"auc_all13": c.report["auc_oof"], "top_imp": c.report["importance"][:4], "ks_mean13": bd["ks_mean"],
                  **{k: bd[k] for k in bd if k.startswith("ks_") and k != "ks_mean"}}
        print(v, json.dumps(res[v], ensure_ascii=False), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--audit", type=int, default=0)
    ap.add_argument("--out", default=str(DOWN / "data" / "syn" / "pool_g"))
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    man = json.loads((POOL / "manifest.json").read_text())["samples"]
    assert all(r["sample_id"] == f"d{k:04d}" for k, r in enumerate(man))
    real = json.loads(CACHE.read_text())["real"]
    if a.audit:
        idx = random.Random(0).sample(range(len(man)), a.audit)
        res = audit(idx, man, a.variant.split(","), real)
        p = DOWN / "eval_v2" / "gap_render_audit.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(res); p.write_text(json.dumps(old, indent=1, ensure_ascii=False))
        return 0
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True); (out / "labels").mkdir(exist_ok=True)
    ref = RealRef(CACHE, seed=a.seed); rng = random.Random(a.seed)
    samples = []
    for i, rec in enumerate(man):
        r = ref.draw()
        img, box, W, H = render_one(i, rec, r, rng, a.variant)
        sid = rec["sample_id"]
        Image.fromarray(img).save(out / "images" / f"{sid}.jpg", "JPEG", quality=92)
        x0, y0, x1, y1 = box
        (out / "labels" / f"{sid}.txt").write_text(
            f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
        samples.append({**{k: rec[k] for k in ("sample_id", "W", "H", "scene", "weather", "time_of_day", "background")},
                        "image": f"images/{sid}.jpg", "bbox_px": [round(v, 2) for v in box],
                        "short_640": round(min(x1 - x0, y1 - y0) * 640.0 / max(W, H), 2),
                        "ref_stem": r["stem"], "variant": a.variant, "passed": True, "gate_ok": True})
        if i % 100 == 0:
            print(f"[g] {i}/{len(man)}", flush=True)
    (out / "manifest.json").write_text(json.dumps({"variant": a.variant, "seed": a.seed, "samples": samples}, indent=1))
    print("done", len(samples))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
