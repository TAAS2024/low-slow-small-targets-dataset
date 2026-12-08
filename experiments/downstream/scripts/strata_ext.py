#!/usr/bin/env python3
"""strata_ext.py — 20 号笔记：任意臂对的分尺寸档 AP50 对比（tiny/small/medium/large，GT 短边@640）
用法：python strata_ext.py --pairs Atgt-A1,A1-A1rand,A1-A0dup --seeds 0,1,2 > ../eval_dut/strata_ext.md
缺 npz 的 seed 自动跳过；每档报 mean Δ 与逐 seed Δ 同号计数。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strata_g import BINS, load, strata_ap  # noqa: E402  (strata_g 顶层会打印 A2GR 表，重定向即可)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    print("\n\n# strata_ext 分档对比\n")
    for d, lab in [("eval_v2", "AntiUAV 同域"), ("eval_dut", "DUT 跨域")]:
        for pr in a.pairs.split(","):
            x, y = pr.split("-")
            ok = [s for s in seeds if (Path("..") / d / f"{x}_s{s}_last.npz").exists()
                  and (Path("..") / d / f"{y}_s{s}_last.npz").exists()]
            print(f"\n## {lab}：{x} − {y}（seeds {ok}）\n\n| 档 | {x} | {y} | Δ | 同号 |\n|:--|--:|--:|--:|:--|")
            if not ok:
                print("| — | 无数据 | | | |"); continue
            for n, lo, hi in BINS:
                vx = np.array([strata_ap(load(d, f"{x}_s{s}_last"), lo, hi) or 0 for s in ok])
                vy = np.array([strata_ap(load(d, f"{y}_s{s}_last"), lo, hi) or 0 for s in ok])
                dd = vx - vy; pos = int((dd > 0).sum())
                print(f"| {n} | {vx.mean():.4f} | {vy.mean():.4f} | {dd.mean():+.4f} | {pos}/{len(ok)} 正 |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
