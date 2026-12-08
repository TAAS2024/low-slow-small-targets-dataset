"""A4 臂（2026-12-03）：V2 背景闸门 + 失败码驱动重试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "validator"):
    sys.path.insert(0, str(p))

from loop.retry_policy import should_retry  # noqa: E402
from v2_bg_gate import BackgroundGate  # noqa: E402


@pytest.mark.parametrize("code,exp", [
    ("S9_UNDETECTABLE (1/1 GT missed, IoU thr=0.5)", True),
    ("A4_COLOR_CAST", True),
    ("S6_RGB_LOW_QUALITY(brisque=52.8>45.0)", False),   # 背景决定：0/126 重试成功
    ("lighting(KL=8.417)", False),                      # V7
    (None, False), ("PASS", False), ("garbage", False),
])
def test_should_retry(code, exp):
    assert should_retry(code) is exp


def _img(tmp_path, name, val):
    p = tmp_path / name
    Image.fromarray(np.full((8, 8, 3), val, np.uint8)).save(p)
    return str(p)


def test_gate_threshold_margin_and_cache(tmp_path):
    calls = []

    def scorer(arr):
        calls.append(1)
        return float(arr.mean()) / 2.0          # 伪分数：像素值 / 2

    g = BackgroundGate(scorer=scorer, thr=45.0, margin=1.0)
    good, edge, bad = _img(tmp_path, "g.png", 80), _img(tmp_path, "e.png", 89), _img(tmp_path, "b.png", 100)
    assert g.check(good).ok                      # 40 ≤ 44
    assert not g.check(edge).ok                  # 44.5 > 44（阈值边缘被前移拦截）
    r = g.check(bad)
    assert not r.ok and r.code.startswith("V2_BG_LOW_QUALITY")
    n = len(calls)
    g.check(bad)
    assert len(calls) == n                       # 缓存命中
    g.set_threshold(60.0)
    assert g.check(bad).ok                       # 与 θ_brisque 同步


def test_gate_does_not_import_loop():
    import ast
    tree = ast.parse((ROOT / "validator" / "v2_bg_gate.py").read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(str(m).split(".")[0] in ("loop", "experiments") for m in mods)   # 05 规范 §2


def test_retry_stats_learns_and_gates():
    from loop.retry_policy import RetryStats
    rs = RetryStats(tau=0.35, n_min=5)
    v9 = "S9_UNDETECTABLE (1/1 GT missed)"
    assert rs.decide(v9, 180)                    # 无数据：探索
    assert not rs.decide("S6_RGB_LOW_QUALITY(brisque=50>45)", 30)   # 阶段过滤优先
    for i in range(10):
        rs.update(v9, 180, i < 1)                # 远场 1/10
        rs.update(v9, 30, i < 6)                 # 近场 6/10
    assert not rs.decide(v9, 150)                # 同档（150–180）p̂=2/12 < τ
    assert rs.decide(v9, 40)                     # 近场 p̂=7/12 ≥ τ
    snap = rs.snapshot()
    assert snap["V9|b3"]["n"] == 10 and snap["V9|b0"]["succ"] == 6
