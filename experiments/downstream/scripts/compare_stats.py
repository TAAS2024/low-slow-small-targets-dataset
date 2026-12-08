#!/usr/bin/env python3
"""两臂的配对比较：逐图配对 bootstrap 95% CI + Wilcoxon signed-rank。

为什么必须配对
--------------
测试帧是同一批。A0 在某张暗光图上漏检，A2 在同一张图上可能检出。不配对就把
「图难不难」的方差算进 Δ 里，CI 宽到没意义。配对后只剩「同一张图上两臂的差」，
方差小一个量级。

统计口径（论文 §4.7 必须照这个写）
----------------------------------
- 主统计量：每图**漏检数 FN** 的均值差（A - B），负值表示 A 更好
- 1,000 次重采样测试帧（有放回），取 2.5% / 97.5% 分位
- **CI 不跨 0 才能写 "improves"**；跨 0 一律写 "no measurable difference"
- Wilcoxon signed-rank 作为非参数佐证，报 p 值不报显著性星号

用法
----
  python compare_stats.py --a ../eval/A2_s0_antiuav.json --b ../eval/A0_s0_antiuav.json
  python compare_stats.py --all --pair A2:A0,A2:A1,A2:A2nf --subset antiuav
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent.parent / "eval"
N_BOOT = 1000
SEED = 0


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def paired(a: dict, b: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    pa, pb = a.get("per_image", {}), b.get("per_image", {})
    keys = sorted(set(pa) & set(pb))
    fa = np.array([pa[k]["fn"] for k in keys], dtype=np.float64)
    fb = np.array([pb[k]["fn"] for k in keys], dtype=np.float64)
    return keys, fa, fb


def boot_ci(diff: np.ndarray, n: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    k = len(diff)
    if k == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, k, size=(n, k))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    try:
        from scipy.stats import wilcoxon as wz
        nz = diff[diff != 0]
        if len(nz) < 10:
            return float("nan"), float("nan")
        r = wz(nz, zero_method="wilcox")
        return float(r.statistic), float(r.pvalue)
    except Exception:
        return float("nan"), float("nan")


def compare(a: dict, b: dict, label_a: str, label_b: str) -> dict:
    keys, fa, fb = paired(a, b)
    diff = fa - fb  # 负值 = A 漏检更少 = A 更好
    mean, lo, hi = boot_ci(diff)
    stat, p = wilcoxon(diff)
    sig = (lo < 0 and hi < 0) or (lo > 0 and hi > 0)
    verdict = ("improves" if (lo < 0 and hi < 0) else
               "degrades" if (lo > 0 and hi > 0) else "no measurable difference")
    return {
        "pair": f"{label_a} vs {label_b}",
        "n_images": len(keys),
        "FN_per_image": {label_a: round(float(fa.mean()), 4),
                         label_b: round(float(fb.mean()), 4)},
        "delta_FN": round(mean, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "ci_excludes_zero": bool(sig),
        "wilcoxon_p": round(p, 5) if p == p else None,
        "verdict": verdict,
        "note": "ΔFN<0 表示前者更好。CI 跨 0 时不得写 improves。",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pair", default="", help="形如 A2:A0,A2:A1")
    ap.add_argument("--subset", default="", help="只比较 tag 含该子串的结果")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.a and args.b:
        r = compare(load(Path(args.a)), load(Path(args.b)),
                    Path(args.a).stem, Path(args.b).stem)
        print(json.dumps(r, indent=2, ensure_ascii=False))
        if args.out:
            Path(args.out).write_text(json.dumps([r], indent=2, ensure_ascii=False))
        return 0

    if not args.all:
        ap.error("需要 --a/--b 或 --all")

    files = sorted(EVAL.glob("*.json"))
    if args.subset:
        files = [f for f in files if args.subset in f.stem]
    by_arm: dict[str, list[Path]] = {}
    for f in files:
        arm = f.stem.split("_s")[0]
        by_arm.setdefault(arm, []).append(f)

    pairs = []
    if args.pair:
        for spec in args.pair.split(","):
            x, y = spec.split(":")
            pairs.append((x.strip(), y.strip()))
    else:
        for x, y in combinations(sorted(by_arm), 2):
            if "A0" in (x, y) or "A2" in (x, y):
                pairs.append((x, y))

    results = []
    for x, y in pairs:
        if not by_arm.get(x) or not by_arm.get(y):
            continue
        # 同臂多 seed 时先取第一个（完整比较用 --a/--b 逐对跑）
        r = compare(load(by_arm[x][0]), load(by_arm[y][0]), x, y)
        results.append(r)
        print(json.dumps(r, indent=2, ensure_ascii=False))

    if results:
        dest = Path(args.out) if args.out else EVAL / "comparison.json"
        dest.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\n[OK] -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
