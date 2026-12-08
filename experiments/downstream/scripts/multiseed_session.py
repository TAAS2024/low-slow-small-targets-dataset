#!/usr/bin/env python3
"""multiseed_session.py — 按「录像 session」聚类的多 seed 复核（2026-12-04，13 号笔记）
=====================================================================
为什么需要：测试集 91 个 clip 只来自 10 段独立录像（如 20190925_124000_1_4 … _1_8 同源）。
multiseed_agg.py 按 clip 重采样 → 把同 session 的强相关 clip 当独立样本 → CI 偏窄。
本脚本：
  --cluster session（默认）/ clip     聚类单元
  --suffix ''|'_last'                  用 best.pt 还是 last.pt 的评测（tag = {arm}_s{seed}{suffix}）
判定同 multiseed_agg：pooled CI 不含 0 且所有 seed 同号 → improves/degrades，否则 n.s.
另报：配对 t（seed 级，df=n-1），作为训练侧方差的显式检验。
只读：不改任何既有 npz / json。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v2 import OUT, N_BOOT, by_video, metrics_on  # noqa: E402

ARMS = ["A0", "A2nf", "A2", "A2g"]
PAIRS = [("A2", "A0"), ("A2nf", "A0"), ("A2", "A2nf"), ("A2g", "A2nf"), ("A2g", "A2")]


def session(clip: str) -> str:
    return re.sub(r"_\d+_\d+$", "", clip)


def t_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return None
    from math import sqrt
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n, 2.0)
    m, se = x.mean(), x.std(ddof=1) / sqrt(n)
    return [round(float(m - tcrit * se), 4), round(float(m + tcrit * se), 4)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--cluster", default="session", choices=["session", "clip"])
    ap.add_argument("--with-a1", action="store_true", help="加入 A1 臂与 A1 相关三组比较（验收③）")
    ap.add_argument("--arms", default="", help="覆盖臂列表，逗号分隔（12-04 HDU 新增）")
    ap.add_argument("--pairs", default="", help="覆盖比较，形如 A2H-A2nf,A2HD-A2nf")
    ap.add_argument("--tag", default="", help="输出文件名后缀（配合 --arms 使用，防覆盖）")
    a = ap.parse_args()
    global ARMS, PAIRS
    if a.arms:
        ARMS = a.arms.split(",")
        PAIRS = [tuple(p.split("-", 1)) for p in a.pairs.split(",") if p]
    elif a.with_a1:
        ARMS = ARMS + ["A1"]
        PAIRS = PAIRS + [("A1", "A0"), ("A2nf", "A1"), ("A2", "A1")]
    seeds = [int(s) for s in a.seeds.split(",")]
    seeds = [s for s in seeds if all((OUT / f"{arm}_s{s}{a.suffix}.npz").exists() for arm in ARMS)]
    if len(seeds) < 2:
        print(f"[FATAL] 完整 seed 不足 2：{seeds}"); return 1
    V = {(arm, s): by_video(f"{arm}_s{s}{a.suffix}") for arm in ARMS for s in seeds}
    clips = sorted(set.intersection(*(set(v) for v in V.values())))
    groups: dict[str, list[str]] = {}
    for c in clips:
        groups.setdefault(session(c) if a.cluster == "session" else c, []).append(c)
    units = sorted(groups)

    arm_tab = {}
    for arm in ARMS:
        v = [metrics_on(V[(arm, s)], clips)["AP50"] for s in seeds]
        arm_tab[arm] = {"per_seed": [round(x, 4) for x in v], "mean": round(float(np.mean(v)), 4),
                        "sd": round(float(np.std(v, ddof=1)), 4)}

    rng = np.random.default_rng(0)
    boots = [[c for i in rng.integers(0, len(units), len(units)) for c in groups[units[i]]] for _ in range(N_BOOT)]
    pair_tab = []
    for x, y in PAIRS:
        per = [metrics_on(V[(x, s)], clips)["AP50"] - metrics_on(V[(y, s)], clips)["AP50"] for s in seeds]
        d = [np.mean([metrics_on(V[(x, s)], ks)["AP50"] - metrics_on(V[(y, s)], ks)["AP50"] for s in seeds])
             for ks in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        same = all(p > 0 for p in per) or all(p < 0 for p in per)
        verdict = ("improves" if lo > 0 else "degrades" if hi < 0 else "n.s.") if same else "n.s."
        pair_tab.append({"pair": f"{x} - {y}", "mean": round(float(np.mean(per)), 4),
                         "per_seed": [round(p, 4) for p in per], "seed_sd": round(float(np.std(per, ddof=1)), 4),
                         "boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
                         "seed_t_ci95": t_ci(per), "verdict": verdict})

    tag = f"{a.cluster}{a.suffix or '_best'}_s{''.join(map(str, seeds))}{'_a1' if a.with_a1 and not a.arms else ''}{('_' + a.tag) if a.tag else ''}"
    res = {"cluster": a.cluster, "n_units": len(units), "n_clips": len(clips), "suffix": a.suffix or "(best.pt)",
           "seeds": seeds, "arms": arm_tab, "pairs": pair_tab}
    (OUT / f"multiseed_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = [f"# multiseed 复核 — cluster={a.cluster}（{len(units)} 单元 / {len(clips)} clip），权重={res['suffix']}，seeds={seeds}", "",
         "| 臂 | AP50 mean±sd | per-seed |", "|:--|--:|:--|"]
    L += [f"| {k} | {v['mean']:.4f} ± {v['sd']:.4f} | {v['per_seed']} |" for k, v in arm_tab.items()]
    L += ["", "| 比较 | ΔAP50 mean | per-seed | seed sd | boot CI95 | seed-t CI95 | verdict |", "|:--|--:|:--|--:|:--|:--|:--|"]
    L += [f"| {p['pair']} | {p['mean']:+.4f} | {p['per_seed']} | {p['seed_sd']:.4f} | {p['boot_ci95']} | {p['seed_t_ci95']} | {p['verdict']} |" for p in pair_tab]
    (OUT / f"multiseed_{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
