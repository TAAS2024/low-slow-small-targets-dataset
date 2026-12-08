#!/usr/bin/env python3
"""kappa_sensitivity.py — κ 的解析敏感性，不依赖真实图像。

背景
----
尺度定律 s = κ/d 把像素尺寸 s 和距离 d 绑成一个自由度。κ = f_px·L 由两个物理量
合成，因此单靠「让合成尺寸匹配真实尺寸分布」无法验证 κ：任何 κ 都能通过调整 d
的排布去拟合同一组尺寸分位（循环性）。能检验的只有两件事——

1. κ 隐含什么样的目标物理尺寸 L（需要给定传感器 f_px）；
2. κ 变化时，被反推出的距离排布是否仍落在有效域 [κ/96, κ/12] 内、是否与声明
   的采样距离区间相容。

本脚本输出这两点，供 Appendix A.5 / Table A1 引用。

用法: python3 kappa_sensitivity.py [--kappa 3600]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
APP = HERE.parents[2] / "app"
sys.path.insert(0, str(APP))

try:
    from geometry_lss import KAPPA, SIZE_MAX_PX, SIZE_MIN_PX
except Exception:  # pragma: no cover
    KAPPA, SIZE_MIN_PX, SIZE_MAX_PX = 3600.0, 12.0, 96.0

# 真实可见光框尺寸分位（1024 px 短边，Anti-UAV 可见光测试集，n = 300，单位 px）
REAL_QUANTILES = {
    "p50": 46.4,
    "p75": 51.2,
    "p90": 54.9,
    "p95": 58.2,
    "p99": 68.0,
}

# 声明并被实际采样的距离区间（Section 4.6 / 轨迹规划）
SAMPLED_RANGE_M = (65.6, 122.9)

# 传感器假设：(名称, f_px 单位 px)
SENSORS = (
    ("1/2.3-inch, 4.5 mm lens", 3.0e3),
    ("1-inch, 9.0 mm lens", 3.75e3),
    ("50 mm lens on 3.9 um pixels (ground station)", 1.28e4),
)

KAPPAS = (1800.0, 2700.0, 3600.0, 5400.0)


def plan(kappa: float) -> dict:
    d_near = kappa / SIZE_MAX_PX
    d_far = kappa / SIZE_MIN_PX
    d_of_q = {k: kappa / s for k, s in REAL_QUANTILES.items()}
    lo, hi = SAMPLED_RANGE_M
    return {
        "kappa": kappa,
        "d_near_m": round(d_near, 1),
        "d_far_m": round(d_far, 1),
        "implied_range_p50_m": round(d_of_q["p50"], 1),
        "implied_range_p99_m": round(d_of_q["p99"], 1),
        "sampled_range_inside_window": bool(d_near <= lo and hi <= d_far),
        "extent_m": {name: round(kappa / f, 3) for name, f in SENSORS},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=KAPPA)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = [plan(k) for k in sorted(set(KAPPAS) | {float(args.kappa)})]

    print(f"# kappa_sensitivity  (baseline kappa = {KAPPA:g} px*m)")
    print(f"# real box quantiles @1024 px: "
          + ", ".join(f"{k}={v}" for k, v in REAL_QUANTILES.items()))
    print(f"# sampled distance range: {SAMPLED_RANGE_M[0]}-{SAMPLED_RANGE_M[1]} m\n")
    hdr = (f"{'kappa':>7} {'d_near':>7} {'d_far':>7} {'range@p50':>10} "
           f"{'range@p99':>10} {'contains':>9}   implied target extent (m)")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ext = "  ".join(f"{v:.2f}" for v in r["extent_m"].values())
        print(f"{r['kappa']:>7.0f} {r['d_near_m']:>7.1f} {r['d_far_m']:>7.1f} "
              f"{r['implied_range_p50_m']:>10.1f} {r['implied_range_p99_m']:>10.1f} "
              f"{str(r['sampled_range_inside_window']):>9}   {ext}")

    print("\nsensor assumptions (left to right in the extent column):")
    for name, f in SENSORS:
        print(f"  f_px = {f:>8.0f} px   {name}")
    print("\nNote: kappa is *not* identifiable from size matching alone -- any kappa "
          "can fit the same size quantiles by re-arranging d. Only the physical "
          "extent (given a sensor) and the validity window can be checked.")

    if args.json:
        out = HERE.parent / "data" / "kappa_sensitivity.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"rows": rows,
                                   "quantiles": REAL_QUANTILES,
                                   "sensors": dict(SENSORS)}, indent=2))
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
