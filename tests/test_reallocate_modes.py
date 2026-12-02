#!/usr/bin/env python3
"""采样预算重分配的模式门控测试。

要求：
1. 默认（CDFF_ALLOC_MODE 未设 / =rate）与历史实现逐位一致 —— 论文已报数字不受影响；
2. mode=failure 只在可修复阶段失败上加权，结构性失败（V9）不加权；
3. 两种模式都满足 30% 覆盖下限与归一化。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "bcd"))

spec = importlib.util.spec_from_file_location(
    "loop_driver", ROOT / "experiments" / "bcd" / "loop_driver.py")
ld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ld)

FLOOR = ld.FLOOR_RATIO / len(ld.STRATA)


def legacy_reallocate(weights, pass_stats, alpha=2.0, beta=1.0):
    """改动前的实现，原样保留作为回归基线。"""
    tot_p = sum(v[0] for v in pass_stats.values())
    tot_n = sum(v[1] for v in pass_stats.values())
    g = (tot_p + alpha) / (tot_n + 2 * alpha) if tot_n else 0.5
    raw = {}
    for s in ld.STRATA:
        p, n = pass_stats.get(s, (0, 0))
        rate = (p + alpha) / (n + 2 * alpha) if n else g
        raw[s] = weights.get(s, 1.0 / len(ld.STRATA)) * (max(rate / max(g, 1e-6), 1e-3) ** beta)
    raw = {s: max(v, FLOOR) for s, v in raw.items()}
    z = sum(raw.values())
    return {s: v / z for s, v in raw.items()}


def _stats(pattern):
    """构造一组确定性 pass_stats：pattern(s) -> (passes, attempts)。"""
    w = ld.uniform_weights()
    ps = {s: pattern(s) for s in ld.STRATA}
    return w, ps


def test_default_matches_legacy():
    os.environ.pop("CDFF_ALLOC_MODE", None)
    w, ps = _stats(lambda s: (8, 20) if s[0] <= 100 else (2, 20))
    got, want = ld.reallocate(w, ps), legacy_reallocate(w, ps)
    assert set(got) == set(want)
    worst = max(abs(got[s] - want[s]) for s in want)
    assert worst < 1e-15, worst
    print(f"  default == legacy (max |Δ| = {worst:.2e})")


def test_explicit_rate_matches_default():
    w, ps = _stats(lambda s: (5, 15))
    os.environ.pop("CDFF_ALLOC_MODE", None)
    a = ld.reallocate(w, ps)
    b = ld.reallocate(w, ps, mode="rate")
    assert max(abs(a[s] - b[s]) for s in a) < 1e-15
    print("  mode='rate' == default")


def test_failure_mode_ignores_structural_failures():
    w, ps = _stats(lambda s: (4, 20))
    near, far = ld.STRATA[0], ld.STRATA[-1]
    # 远端层 20 个样本全部因 V9（目标缺失）失败；近端层全部因 V6 失败
    hist = {far: {"V9_ABSENT": 20}, near: {"V6_BRISQUE": 20}}
    out = ld.reallocate(w, ps, mode="failure", fail_hist=hist)
    assert out[near] > out[far], (out[near], out[far])
    print(f"  V6 层 {out[near]:.4f} > V9 层 {out[far]:.4f}（结构性失败不加权）")


def test_both_modes_respect_floor_and_normalise():
    w, ps = _stats(lambda s: (0, 25))          # 全部失败
    hist = {s: {"V4_COLLAPSE": 25} for s in ld.STRATA}
    for mode in ("rate", "failure"):
        out = ld.reallocate(w, ps, mode=mode, fail_hist=hist)
        assert abs(sum(out.values()) - 1.0) < 1e-12
        assert min(out.values()) >= FLOOR - 1e-15, min(out.values())
        print(f"  {mode}: Σ=1, min share {min(out.values()):.5f} >= floor {FLOOR:.5f}")


def test_unknown_mode_raises():
    w, ps = _stats(lambda s: (1, 2))
    try:
        ld.reallocate(w, ps, mode="bogus")
    except ValueError as e:
        print(f"  拒绝未知模式: {e}")
        return
    raise AssertionError("unknown mode should raise")


if __name__ == "__main__":
    for fn in (test_default_matches_legacy, test_explicit_rate_matches_default,
               test_failure_mode_ignores_structural_failures,
               test_both_modes_respect_floor_and_normalise, test_unknown_mode_raises):
        print(fn.__name__)
        fn()
    print("\nall reallocation-mode tests passed")
