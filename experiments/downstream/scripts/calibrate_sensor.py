#!/usr/bin/env python3
"""calibrate_sensor.py — 用 D 判别器袋外 AUC 标定 G-sensor 参数（12-05）

对池中 n 张合成图施加 sensor_model（逐样本随机真实参考帧），重算 13 维目标特征，
与真实训练帧做 GroupKFold 判别 → AUC / KS / gap。AUC 越接近 0.5 = 越不可分。
输出 eval_v2/sensor_calib.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DOWN = Path(__file__).resolve().parent.parent
WS = DOWN.parents[1]
sys.path.insert(0, str(WS)); sys.path.insert(0, str(WS / "generator"))
from validator.hdu.features import FEATURE_NAMES, target_features  # noqa: E402
from validator.hdu.critic import DomainCritic, batch_distance  # noqa: E402
from gap_condition import RealRef, sensor_model  # noqa: E402

POOL = DOWN / "data" / "syn" / "pool"
CACHE = POOL / "_hdu_feat_cache.json"

GRID = {
    "none": None,
    "blur_only": {"sat_follow": 0, "tone_follow": 0, "pol_follow": 0},
    "tone_only": {"blur_sigma": (0, 0), "noise_sigma": (0, 0), "jpeg_q": (95, 95), "pol_follow": 0},
    "full_default": {},
    "full_strong_blur": {"blur_sigma": (1.0, 2.4)},
    "full_pol1": {"pol_follow": 1.0},
}


def feats_for(cfg, rows, ref: RealRef, seed=0):
    rng = random.Random(seed)
    out = []
    for r in rows:
        im = np.array(Image.open(POOL / r["image"]).convert("RGB"))
        box = r["bbox_px"]
        if cfg is not None:
            im = sensor_model(im, box, ref.draw(), rng, cfg)
        out.append(target_features(im, box))
    return out


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(GRID)
    pool = json.loads((POOL / "manifest.json").read_text())["samples"]
    rng = random.Random(0); rows = rng.sample(pool, n)
    real = json.loads(CACHE.read_text())["real"]
    ref = RealRef(CACHE, seed=1)
    res = {}
    for name in only:
        S = feats_for(GRID[name], rows, ref)
        c = DomainCritic(names=list(FEATURE_NAMES))
        c.fit_crossfit(real, S, real_groups=[r["video"] for r in real])
        bd = batch_distance(real, S, dims=FEATURE_NAMES)
        res[name] = {"auc_all13": c.report["auc_oof"], "top_imp": c.report["importance"][:4],
                     "ks_mean13": bd["ks_mean"], **{k: bd[k] for k in ("ks_sharp", "ks_img_mean", "ks_contrast", "ks_sat_ring", "ks_edge_ratio")}}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    (DOWN / "eval_v2" / "sensor_calib.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
