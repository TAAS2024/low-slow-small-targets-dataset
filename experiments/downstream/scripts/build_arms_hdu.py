#!/usr/bin/env python3
"""build_arms_hdu.py — HDU 校验器下游臂（2026-12-04，14 号笔记 §6 Step 3）

在 arms_v2{,_s1,_s2}/ 下**新增**臂，不碰既有 A0/A1/A2/A2nf/A2g：
  A2H    过 H 均匀随机 600                     → H 层本身（对照 A2nf）
  A2HD   过 H + D realism 加权 600             → 分布对齐价值
  A2HU   过 H + U hardness 加权 600            → 难样本价值
  A2HDU  过 H + realism × hardness 加权 600    → 合并
真实部分与 val 与 A2nf 完全相同（同一 seed 根目录下复用 A0/train.txt 与 val.txt）。
抽样 seed = 数据 seed（0/1/2），与训练 seed 一致，口径同 build_arms_v2。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DOWN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DOWN.parents[1]))
from validator.hdu.selector import select  # noqa: E402

POOL = DOWN / "data" / "syn" / "pool"
MODES = {"A2H": "H", "A2HD": "HD", "A2HU": "HU", "A2HDU": "HDU"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-syn", type=int, default=600)
    ap.add_argument("--arms", default="A2H,A2HD,A2HU,A2HDU")
    ap.add_argument("--gamma", type=float, default=1.0)
    a = ap.parse_args()
    lab = json.loads((POOL / "hdu_labels.json").read_text())
    rows = lab["samples"]
    for seed, root in [(0, "arms_v2"), (1, "arms_v2_s1"), (2, "arms_v2_s2")]:
        R = DOWN / root
        real = (R / "A0" / "train.txt").read_text().split()
        for arm in a.arms.split(","):
            syn = select(rows, a.n_syn, MODES[arm], seed=seed, gamma=a.gamma)
            d = R / arm
            d.mkdir(exist_ok=True)
            (d / "train.txt").write_text("\n".join(real + [str(POOL / r["image"]) for r in syn]) + "\n")
            (d / "data.yaml").write_text(f"path: {DOWN}\ntrain: {d / 'train.txt'}\nval: {R / 'val.txt'}\nnc: 1\nnames: ['drone']\n")
            s = np.array([r["short_640"] for r in syn])
            meta = {"arm": arm, "mode": MODES[arm], "seed": seed, "n_real": len(real), "n_syn": len(syn),
                    "gamma": a.gamma, "critic": {k: lab["critic"].get(k) for k in ("auc_oof", "tau", "ess_frac")},
                    "size_syn": {"p10": round(float(np.percentile(s, 10)), 1), "median": round(float(np.median(s)), 1),
                                 "p90": round(float(np.percentile(s, 90)), 1)},
                    "old_stage_mix": dict(Counter(r["old_stage"] for r in syn)),
                    "u_conf_median": round(float(np.median([r.get("u_conf", np.nan) for r in syn])), 4),
                    "realism_median": round(float(np.median([r["d_realism"] for r in syn])), 4),
                    "sample_ids": [r["sample_id"] for r in syn]}
            (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
            print(f"[OK] {root}/{arm}: real {len(real)} + syn {len(syn)} stage {meta['old_stage_mix']} "
                  f"u_conf {meta['u_conf_median']} realism {meta['realism_median']} size {meta['size_syn']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
