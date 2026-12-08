"""按 H/D/U 产出训练子集：H 过滤 → 按权重无放回加权抽样（Efraimidis–Spirakis）。

mode:
  "H"    过 H 均匀随机
  "HD"   过 H，权重 = realism（D 密度比）
  "HU"   过 H，权重 = (hard + eps)^gamma（U 难度）
  "HDU"  过 H，权重 = realism × (hard + eps)^gamma
"""
from __future__ import annotations

import numpy as np


def weighted_sample(w: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    w = np.asarray(w, float)
    keys = rng.random(len(w)) ** (1.0 / np.maximum(w, 1e-12))
    return np.argsort(-keys)[:n]


def select(rows: list[dict], n: int, mode: str, seed: int = 0, gamma: float = 1.0, eps: float = 0.1,
           u_cap: float = 0.98) -> list[dict]:
    rng = np.random.default_rng(seed)
    cand = [r for r in rows if r["h_pass"]]
    if mode != "H" and "U" in mode:
        # 极端难（≈A0 完全检不到且对比度极低）可能是隐性坏样本 → 截顶，避免全选最难
        pass
    if len(cand) < n:
        raise ValueError(f"过 H 只有 {len(cand)} < {n}")
    w = np.ones(len(cand))
    if "D" in mode:
        w = w * np.array([r["d_realism"] for r in cand])
    if "U" in mode:
        h = np.minimum(np.array([r["u_hard"] for r in cand]), u_cap)
        w = w * (h + eps) ** gamma
    idx = weighted_sample(w, n, rng)
    return [cand[i] for i in idx]
