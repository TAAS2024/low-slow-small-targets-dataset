#!/usr/bin/env python3
"""size_strata.py — 按目标尺寸分档的下游评测 + 多 seed 配对 bootstrap（2026-12-03，11 号笔记 §9-2）
=====================================================================================
为什么：全局 AP50 被 16–32 px 的中等目标主导（占 65%），低慢小真正难的是 ≤16 px 远小目标，
全局指标会把合成数据在远小目标上的差异掩盖掉。

为什么不按距离档（50/60/75/90/110 m）：测试集是真实视频，没有距离标注；
按 640 尺度的 GT 短边分档是距离的单调代理（同一机型下，距离越远短边越小）。

分档（640 尺度 GT 短边，像素）：tiny ≤16 | small 16–24 | medium 24–32 | large >32
  测试集 GT 计数：1441 / 2047 / 1863 / 639
COCO 式 area-range 规则：
  - GT 计入其所在档；
  - TP 计入其匹配 GT 所在档；
  - FP 按**检测框自身**短边归档（与 COCO 一致；否则 FP 无档可归）。
统计：每档 AP50 / R@0.25；比较对按视频配对 bootstrap，Δ 在多个 seed 上取平均；
判定：CI 不含 0 且所有 seed 同号才算 improves/degrades。

数据源：eval_v2/{arm}_s{seed}.npz（需含 det_gt/det_s640/gt_s640 字段；
         老 npz 没有时自动回退到 {arm}_s{seed}_sz.npz）
用法：python size_strata.py [--seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v2 import OUT, N_BOOT, OP_CONF, ap50  # noqa: E402

ARMS = ["A0", "A2nf", "A2", "A2g"]
PAIRS = [("A2", "A0"), ("A2nf", "A0"), ("A2", "A2nf"), ("A2g", "A2nf"), ("A2g", "A2")]
BINS = [("tiny<=16", 0, 16), ("small16-24", 16, 24), ("medium24-32", 24, 32), ("large>32", 32, 1e9)]
FIELDS = ("det_gt", "det_s640", "gt_s640")


def bin_of(x):
    out = np.full(len(x), -1, np.int8)
    for b, (_, lo, hi) in enumerate(BINS):
        out[(x > lo) & (x <= hi)] = b
    return out


def load(arm, s):
    for tag in (f"{arm}_s{s}", f"{arm}_s{s}_sz"):
        p = OUT / f"{tag}.npz"
        if p.exists():
            z = np.load(p)
            if all(f in z.files for f in FIELDS):
                return z
    return None


def per_video(z):
    """→ {video: [(score, tp, det_bin) arrays, gt_bin counts per bin]}"""
    gb = bin_of(z["gt_s640"])
    db = np.where(z["det_gt"] >= 0, gb[np.maximum(z["det_gt"], 0)], bin_of(z["det_s640"]))
    D = {}
    for v in np.unique(z["gt_vid"]):
        m, g = z["vid"] == v, z["gt_vid"] == v
        D[v] = (z["score"][m], z["tp"][m], db[m], np.bincount(gb[g], minlength=len(BINS)))
    return D


def metrics(D, keys):
    s = np.concatenate([D[k][0] for k in keys]); t = np.concatenate([D[k][1] for k in keys])
    b = np.concatenate([D[k][2] for k in keys]); n = np.sum([D[k][3] for k in keys], 0)
    out = {}
    for i, (name, _, _) in enumerate(BINS):
        m = b == i
        rec = float((t[m] & (s[m] >= OP_CONF)).sum()) / max(int(n[i]), 1)
        out[name] = {"AP50": ap50(s[m], t[m], int(n[i])), "R@0.25": rec, "n_gt": int(n[i])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    Z = {(arm, s): load(arm, s) for arm in ARMS for s in seeds}
    seeds = [s for s in seeds if all(Z[(arm, s)] is not None for arm in ARMS)]
    if not seeds:
        print("[FATAL] 没有任何 seed 的四臂都带尺寸字段"); return 1
    V = {k: per_video(Z[k]) for k in Z if k[1] in seeds}
    vids = sorted(set.intersection(*(set(v) for v in V.values())))
    rng = np.random.default_rng(0)
    boots = [[vids[i] for i in rng.integers(0, len(vids), len(vids))] for _ in range(N_BOOT)]
    base = {k: metrics(V[k], vids) for k in V}
    BM = {k: [metrics(V[k], ks) for ks in boots] for k in V}   # 每个 (arm,seed) 的 bootstrap 指标缓存

    arms_out = {arm: {b: {m: {"mean": round(float(np.mean([base[(arm, s)][b][m] for s in seeds])), 4),
                              "per_seed": [round(base[(arm, s)][b][m], 4) for s in seeds]}
                          for m in ("AP50", "R@0.25")} | {"n_gt": base[(arm, seeds[0])][b]["n_gt"]}
                      for b, _, _ in BINS} for arm in ARMS}
    pairs_out = []
    for x, y in PAIRS:
        rec = {"pair": f"{x} - {y}"}
        for b, _, _ in BINS:
            rec[b] = {}
            for m in ("AP50", "R@0.25"):
                per = [base[(x, s)][b][m] - base[(y, s)][b][m] for s in seeds]
                dist = np.array([np.mean([BM[(x, s)][i][b][m] - BM[(y, s)][i][b][m] for s in seeds])
                                 for i in range(N_BOOT)])
                dist = dist[np.isfinite(dist)]          # 重采样中该档无 GT → AP 为 nan，剔除
                lo, hi = np.percentile(dist, [2.5, 97.5]) if len(dist) else (np.nan, np.nan)
                same = all(d > 0 for d in per) or all(d < 0 for d in per)
                v = ("improves" if lo > 0 and (same or len(seeds) == 1) else
                     "degrades" if hi < 0 and (same or len(seeds) == 1) else "n.s.")
                rec[b][m] = {"mean": round(float(np.mean(per)), 4), "per_seed": [round(d, 4) for d in per],
                             "ci95": [round(float(lo), 4), round(float(hi), 4)], "verdict": v}
        pairs_out.append(rec)

    res = {"seeds": seeds, "n_videos": len(vids), "bins": [b[0] for b in BINS], "arms": arms_out,
           "pairs": pairs_out}
    tag = "".join(map(str, seeds))
    (OUT / f"size_strata_s{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = [f"# 按 GT 短边(640) 分档 · seeds={seeds} · {len(vids)} 视频 · bootstrap N={N_BOOT}", "",
         "| 臂 | " + " | ".join(f"{b} AP50 (n={arms_out['A0'][b]['n_gt']})" for b, _, _ in BINS) + " |",
         "|:--|" + "--:|" * len(BINS)]
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(f"{arms_out[arm][b]['AP50']['mean']:.4f}" for b, _, _ in BINS) + " |")
    L += ["", "| 比较 | " + " | ".join(f"{b} ΔAP50 [CI95] verdict" for b, _, _ in BINS) + " |",
          "|:--|" + ":--|" * len(BINS)]
    for r in pairs_out:
        L.append(f"| {r['pair']} | " + " | ".join(
            f"{r[b]['AP50']['mean']:+.4f} {r[b]['AP50']['ci95']} {r[b]['AP50']['verdict']}" for b, _, _ in BINS) + " |")
    md = "\n".join(L) + "\n"
    (OUT / f"size_strata_s{tag}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
