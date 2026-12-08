#!/usr/bin/env python3
"""multiseed_agg.py — 下游四臂多 seed 汇总（2026-12-03，对应 11 号笔记 §6）
=====================================================================
为什么需要：单 seed 的配对 bootstrap 只估测试集抽样误差，不估训练侧数据扰动方差
（A2 与 A2g 只差 ~45/600 张图就差 1.77 pp）。这里每个 seed 对应一套独立抽样的训练子集
（build_arms_v2 --seed N）+ 独立训练 seed。

输出三层证据：
  1. 每臂 AP50/R@0.25/P@0.25 的 seed 均值 ± SD
  2. 每对比较的逐 seed Δ（方向是否一致）
  3. seed 合并的按视频配对 bootstrap：每轮重采样同一组视频，Δ 取各 seed 的平均
     → CI 同时反映测试抽样误差 + 训练侧（子集/seed）变异的点估计
     另给 seed 间 SD 与 Δ_mean/SD 的 sign-consistency，作为保守判据
判定（保守）：pooled CI 不含 0 **且** 所有 seed 同号 → improves / degrades；否则 no measurable difference
用法：python multiseed_agg.py [--seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from eval_v2 import OUT, N_BOOT, by_video, metrics_on  # noqa: E402

ARMS = ["A0", "A2nf", "A2", "A2g"]
PAIRS = [("A2", "A0"), ("A2nf", "A0"), ("A2", "A2nf"), ("A2g", "A2nf"), ("A2g", "A2")]
KEYS = ["AP50", "R@0.25", "P@0.25"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    seeds = [s for s in seeds if all((OUT / f"{arm}_s{s}.npz").exists() for arm in ARMS)]
    if len(seeds) < 2:
        print(f"[FATAL] 完整 seed 不足 2 个：{seeds}")
        return 1
    V = {(arm, s): by_video(f"{arm}_s{s}") for arm in ARMS for s in seeds}
    vids = sorted(set.intersection(*(set(v) for v in V.values())))

    # 1. 每臂
    arm_tab = {}
    for arm in ARMS:
        ms = [metrics_on(V[(arm, s)], vids) for s in seeds]
        arm_tab[arm] = {k: {"per_seed": [m[k] for m in ms],
                            "mean": round(float(np.mean([m[k] for m in ms])), 4),
                            "sd": round(float(np.std([m[k] for m in ms], ddof=1)), 4)} for k in KEYS}

    # 2+3. 每对
    rng = np.random.default_rng(0)
    boots = [[vids[i] for i in rng.integers(0, len(vids), len(vids))] for _ in range(N_BOOT)]
    pair_tab = []
    for x, y in PAIRS:
        rec = {"pair": f"{x} - {y}"}
        for k in ("AP50", "R@0.25"):
            per = [metrics_on(V[(x, s)], vids)[k] - metrics_on(V[(y, s)], vids)[k] for s in seeds]
            dist = []
            for ks in boots:
                dist.append(np.mean([metrics_on(V[(x, s)], ks)[k] - metrics_on(V[(y, s)], ks)[k]
                                     for s in seeds]))
            lo, hi = np.percentile(dist, [2.5, 97.5])
            same_sign = all(d > 0 for d in per) or all(d < 0 for d in per)
            verdict = ("improves" if lo > 0 and same_sign else
                       "degrades" if hi < 0 and same_sign else "no measurable difference")
            rec[k] = {"per_seed": [round(d, 4) for d in per], "mean": round(float(np.mean(per)), 4),
                      "seed_sd": round(float(np.std(per, ddof=1)), 4),
                      "pooled_ci95": [round(float(lo), 4), round(float(hi), 4)],
                      "all_seeds_same_sign": same_sign, "verdict": verdict}
        pair_tab.append(rec)

    res = {"seeds": seeds, "n_videos": len(vids), "n_boot": N_BOOT, "arms": arm_tab, "pairs": pair_tab,
           "note": "pooled = 每轮同一组视频重采样、Δ 取 seed 平均；判定要求 CI 不含 0 且所有 seed 同号"}
    (OUT / "multiseed_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    L = [f"# 下游四臂多 seed 汇总（seeds={seeds}, {len(vids)} 视频, bootstrap N={N_BOOT}）", "",
         "| 臂 | AP50 mean±sd | R@.25 mean±sd | P@.25 mean±sd | AP50 per-seed |", "|:--|--:|--:|--:|:--|"]
    for arm in ARMS:
        t = arm_tab[arm]
        L.append(f"| {arm} | {t['AP50']['mean']:.4f}±{t['AP50']['sd']:.4f} | {t['R@0.25']['mean']:.4f}±"
                 f"{t['R@0.25']['sd']:.4f} | {t['P@0.25']['mean']:.4f}±{t['P@0.25']['sd']:.4f} | "
                 f"{t['AP50']['per_seed']} |")
    L += ["", "| 比较 | ΔAP50 mean (seed sd) | per-seed | pooled CI95 | verdict | ΔR@.25 mean | pooled CI95 | verdict |",
          "|:--|--:|:--|:--|:--|--:|:--|:--|"]
    for r in pair_tab:
        p, q = r["AP50"], r["R@0.25"]
        L.append(f"| {r['pair']} | {p['mean']:+.4f} ({p['seed_sd']:.4f}) | {p['per_seed']} | {p['pooled_ci95']} | "
                 f"{p['verdict']} | {q['mean']:+.4f} | {q['pooled_ci95']} | {q['verdict']} |")
    md = "\n".join(L) + "\n"
    (OUT / "multiseed_summary.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
