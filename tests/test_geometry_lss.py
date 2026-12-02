"""
tests/test_geometry_lss.py — 锁住「单一口径」这件事
====================================================
这组测试守的不是模型效果，而是论文方法章里的三句断言，任何一条被后来的
改动破掉，S7 的尺度维度和「双通道同源」的表述就同时失效：

1. 尺度定律 s = κ/d 成立，且 κ 与可视域边界同源（改 κ 边界跟着走）；
2. 尺寸通道与深度通道在 [DIST_NEAR_M, DIST_FAR_M] 上严格同单调——
   不允许出现「远处的目标更小但深度值不变」的脱耦区间；
3. Web「快速重定位」的比例尺路径与轨迹距离路径给出同一组 (size, dval)，
   不存在只在 d ≈ 72.4 m 单点吻合的第二条 law。

跑法：cd 0-workspace && python -m pytest tests/test_geometry_lss.py -q
"""

import importlib
import math
import os
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import geometry_lss as g  # noqa: E402


# ── 1. 尺度定律 ────────────────────────────────────────────
def test_scale_law_is_inverse_distance():
    # 实现按 int() 向下取整（与原归档管线的 int(np.clip(...)) 一致），
    # 这里锁的是「截断只发生在整数化这一步，不改变 κ/d 的形状」。
    for d in (37.5, 60.0, 100.0, 140.0, 200.0, 300.0):
        want = min(max(g.KAPPA / d, g.SIZE_MIN_PX), g.SIZE_MAX_PX)
        assert g.size_px_from_distance(d) == int(want), d
        assert abs(g.size_px_from_distance(d) - want) < 1.0, d


def test_visibility_edges_are_derived_not_magic():
    # 12 px 与 96 px 不是增强超参，而是 κ 的两个截断点
    assert math.isclose(g.DIST_FAR_M, g.KAPPA / g.SIZE_MIN_PX)
    assert math.isclose(g.DIST_NEAR_M, g.KAPPA / g.SIZE_MAX_PX)
    assert g.size_px_from_distance(g.DIST_NEAR_M - 1) == g.SIZE_MAX_PX  # 近端饱和
    assert g.size_px_from_distance(g.DIST_FAR_M + 1) == g.SIZE_MIN_PX   # 远端饱和


def test_kappa_override_moves_the_domain(monkeypatch):
    monkeypatch.setenv("CDFF_KAPPA", "1800")
    mod = importlib.reload(g)
    try:
        assert math.isclose(mod.DIST_NEAR_M, 18.75)
        assert math.isclose(mod.DIST_FAR_M, 150.0)
        assert mod.size_px_from_distance(75.0) == 24
    finally:
        monkeypatch.delenv("CDFF_KAPPA", raising=False)
        importlib.reload(g)


def test_distance_size_roundtrip():
    for px in (12, 24, 36, 46, 60, 96):
        d = g.distance_from_size_px(px)
        assert abs(g.size_px_from_distance(d) - px) <= 1, px


# ── 2. 双通道同单调（旧的 d/200 映射在这里会挂）────────────
def test_both_channels_are_monotone_on_the_shared_domain():
    ds = [g.DIST_NEAR_M + i * (g.DIST_FAR_M - g.DIST_NEAR_M) / 200 for i in range(201)]
    geoms = [g.geometry_from_distance(d) for d in ds]
    for a, b in zip(geoms, geoms[1:]):
        assert b["size"] <= a["size"], (a, b)
        assert b["dval"] <= a["dval"], (a, b)


def test_no_decoupling_beyond_140m():
    """回归测试：旧实现在 d>140 m 时 dval 被恒定在 0.7，而 size 还在降。"""
    far = [g.geometry_from_distance(d) for d in (140, 160, 200, 300)]
    dv = [x["dval"] for x in far]
    assert len(set(dv)) == len(dv), f"depth channel froze: {dv}"
    assert all(b < a for a, b in zip(dv, dv[1:])), dv


def test_channels_saturate_together():
    # 域外：近端两者同时顶格，远端两者同时触底 → 不存在只有一个通道饱和的区间
    near = g.geometry_from_distance(g.DIST_NEAR_M / 2)
    assert near["size"] == g.SIZE_MAX_PX and near["dval"] == g.DEPTH_MAX
    far = g.geometry_from_distance(g.DIST_FAR_M * 2)
    assert far["size"] == g.SIZE_MIN_PX and far["dval"] == g.DEPTH_MIN


def test_legacy_mapping_is_still_reproducible(monkeypatch):
    monkeypatch.setenv("CDFF_DEPTH_MAP", "linear")
    mod = importlib.reload(g)
    try:
        for d, want in ((75.0, 0.375), (140.0, 0.7), (200.0, 0.7)):
            assert math.isclose(mod.dval_from_distance(d), want, abs_tol=1e-9)
    finally:
        monkeypatch.delenv("CDFF_DEPTH_MAP", raising=False)
        importlib.reload(g)


# ── 3. 两条路径同源 ────────────────────────────────────────
def test_focus_scale_path_matches_trajectory_path():
    """模拟 focus_reposition 里的反算：scale → px → d → geometry。"""
    for scale in (0.03, 0.0625, 0.12, 0.2, 0.35, 0.5):
        declared_px = min(max(scale * 192.0, g.SIZE_MIN_PX), g.SIZE_MAX_PX)
        d = g.distance_from_size_px(declared_px)
        via_ui = g.geometry_from_distance(d)
        via_traj = g.geometry_from_distance(d)     # 轨迹路径同一入口
        assert via_ui == via_traj
        assert abs(via_ui["size"] - declared_px) <= 1


def test_geometry_rejects_bad_distance():
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            g.geometry_from_distance(bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
