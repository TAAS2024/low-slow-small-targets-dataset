#!/usr/bin/env python3
"""用真实训练图的实测尺寸分布，反推 CDFF 合成时该用的 distance 序列。

为什么必须做这一步
------------------
S7 铁律：`size_px = clip(κ / d, 12, 96)`，即目标像素尺寸完全由 `distance` 决定
（κ 的来历与标定方式见 app/geometry_lss.py）。而 Equal-budget 公平性要求
「合成臂与真实臂的目标尺寸分布一致」。所以不能凭感觉挑 distance，必须先从
真实图测出分位数，再解方程反推。

注意循环性：这条反解把 κ 当成已知常数在用，而 κ 本身又是用同一批真实 bbox
的分位匹配标定出来的。所以本脚本产出的 distance 序列是 κ 的**派生物**，不是
独立测量。论文必须声明 κ 是标定常数，并给出对 κ ±50% 的敏感性（见
experiments/downstream/scripts/kappa_sensitivity.py）。

用法
----
  python fit_size_plan.py --real ../data/real/manifest.json --bins 8
  # 输出一段可直接粘进 synth.py --distances 的 JSON

设计说明
--------
真实图的目标短边像素来自 gt_rect 的 min(w,h)，需要按**图像自身分辨率**归一化
到 1024 画布才能与 CDFF 的 target_px 可比（CDFF 输出固定 1024×1024）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CDFF_CANVAS = 1024

# 与生成器共用同一份 κ 口径；导入失败时退回归档常数，保证老脚本可独立跑。
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "app"))
    from geometry_lss import KAPPA, SIZE_MIN_PX, SIZE_MAX_PX  # noqa: E402
except Exception:  # pragma: no cover
    KAPPA, SIZE_MIN_PX, SIZE_MAX_PX = 3600.0, 12, 96


def cdf_size(d: float) -> float:
    """与 app/geometry_lss.py 的尺寸换算保持逐字一致（含 κ/d 形状与截断）。"""
    return max(float(SIZE_MIN_PX), min(float(SIZE_MAX_PX), KAPPA / max(d, 1e-6)))


def distance_for(px: float) -> float:
    """cdf_size 的反函数，落在 [SIZE_MIN_PX, SIZE_MAX_PX] 之外时钳到端点。"""
    px = max(float(SIZE_MIN_PX), min(float(SIZE_MAX_PX), px))
    return KAPPA / px


def quantiles(vals: list[float], n: int) -> list[float]:
    vals = sorted(vals)
    if not vals:
        return []
    out = []
    for k in range(n):
        q = (k + 0.5) / n
        out.append(vals[min(len(vals) - 1, int(q * len(vals)))])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="extract_real.py 产出的 manifest.json")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--out", default="", help="写入文件（默认只打印）")
    args = ap.parse_args()

    man = json.loads(Path(args.real).read_text())
    rows = man.get("images", man.get("samples", []))
    if not rows:
        print("[FATAL] manifest 里没有 images/samples", file=sys.stderr)
        return 1

    # 归一化到 1024 画布：CDFF 的 target_px 是 1024 画布上的像素
    norm_px: list[float] = []
    for r in rows:
        bb = r.get("bbox_px")
        if not bb:
            continue
        w = r.get("src_w") or 1920
        short = min(bb[2], bb[3]) * (CDFF_CANVAS / max(w, 1))
        norm_px.append(short)

    if not norm_px:
        print("[FATAL] 没有可用的 bbox_px", file=sys.stderr)
        return 1

    qs = quantiles(norm_px, args.bins)
    dists = [round(distance_for(p), 1) for p in qs]
    # 去重并保持顺序（反函数单调，重复只会在端点出现）
    seen, uniq = set(), []
    for d in dists:
        if d not in seen:
            seen.add(d)
            uniq.append(d)

    payload = {
        "source": str(args.real),
        "n_images": len(norm_px),
        "canvas": CDFF_CANVAS,
        "real_short_side_px": {
            "min": round(min(norm_px), 1),
            "p25": round(quantiles(norm_px, 4)[0], 1),
            "median": round(quantiles(norm_px, 2)[0], 1),
            "p75": round(quantiles(norm_px, 4)[2], 1),
            "max": round(max(norm_px), 1),
        },
        "bin_centres_px": [round(q, 1) for q in qs],
        "distances": uniq,
        "resulting_px": [round(cdf_size(d), 1) for d in uniq],
    }
    txt = json.dumps(payload, indent=2)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)
        print(f"\n[OK] -> {args.out}")
    print("\n把 distances 数组粘给 synth.py：")
    print(f"  --distances '{','.join(str(d) for d in uniq)}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
