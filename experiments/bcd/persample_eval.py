"""逐样本指标落盘 + 配对统计（2026-11-01 E4 权重组补跑配套）。

用途：metrics.json 只有均值，无法做配对检验。本脚本对指定输出目录逐样本
重算 iou / pos_err_px / scale_err / brisque，落盘 per_sample.json，
并支持任意两两目录的配对比较（Wilcoxon 符号秩检验）。

用法：
    python3 persample_eval.py --dirs out_E4_both,out_E4_depth,out_E4_seg
    python3 persample_eval.py --dirs A,B --pair A:B
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WS = ROOT / "0-workspace"
EVAL_DIR = ROOT / "experiments" / "new test"
for p in [str(HERE), str(WS), str(WS / "app"), str(WS / "generator"),
          str(WS / "loop"), str(WS / "validator"),
          str(WS / "validator" / "v6_quality"),
          str(WS / "validator" / "v7_consistency"), str(EVAL_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_core import brisque_score, compute_alignment  # noqa: E402


def eval_dir(out: Path, write: bool = True) -> dict:
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for s in man.get("samples", []):
        sid = s["sample_id"]
        rec = {"sample_id": sid, "target_px": s.get("target_px")}
        rgb = out / s["rgb"] if s.get("rgb") else None
        if s.get("bbox") and rgb and rgb.exists():
            img = np.asarray(Image.open(rgb).convert("RGB"))
            H, W = img.shape[:2]
            al = compute_alignment(np.asarray(s["bbox"], dtype=np.float64), W, H,
                                   s["nu"], s["nv"], float(s["target_px"]))
            br = float(brisque_score(img))
            rec.update({
                "iou": round(float(al["iou"]), 6),
                "pos_err_px": round(float(al["pos_err_px"]), 4),
                "scale_err": round(float(al["scale_err"]), 6),
                "brisque": round(br, 3),
                "pass45": bool(br <= 45.0),
            })
        rows.append(rec)
    agg = {
        "dir": out.name,
        "n": len(rows),
        "n_scored": sum(1 for r in rows if "iou" in r),
        "iou_mean": round(float(np.mean([r["iou"] for r in rows if "iou" in r])), 4),
        "iou_sd": round(float(np.std([r["iou"] for r in rows if "iou" in r], ddof=1)), 4),
        "pos_err_mean_px": round(float(np.mean([r["pos_err_px"] for r in rows if "iou" in r])), 3),
        "pos_err_sd": round(float(np.std([r["pos_err_px"] for r in rows if "iou" in r], ddof=1)), 3),
        "scale_err_mean": round(float(np.mean([r["scale_err"] for r in rows if "iou" in r])), 6),
        "scale_err_sd": round(float(np.std([r["scale_err"] for r in rows if "iou" in r], ddof=1)), 6),
        "brisque_mean": round(float(np.mean([r["brisque"] for r in rows if "iou" in r])), 2),
        "brisque_sd": round(float(np.std([r["brisque"] for r in rows if "iou" in r], ddof=1)), 2),
        "brisque_pass_rate": round(sum(1 for r in rows if r.get("pass45")) / max(1, len(rows)), 4),
    }
    if write:
        (out / "per_sample.json").write_text(
            json.dumps({"aggregate": agg, "samples": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return agg


def wilcoxon_pair(a_rows, b_rows, key):
    from scipy.stats import wilcoxon
    sa = {r["sample_id"]: r[key] for r in a_rows if key in r}
    sb = {r["sample_id"]: r[key] for r in b_rows if key in r}
    ids = sorted(set(sa) & set(sb))
    x = np.array([sa[i] for i in ids], dtype=float)
    y = np.array([sb[i] for i in ids], dtype=float)
    d = y - x
    if np.allclose(d, 0):
        return {"n_pair": len(ids), "delta_mean": 0.0, "p": 1.0, "note": "all differences zero"}
    stat, p = wilcoxon(x, y, zero_method="wilcox")
    # 秩双列效应量 r = Z / sqrt(N)
    try:
        from scipy.stats import norm
        n = len(ids)
        z = norm.isf(p / 2.0)
        r_eff = float(z / math.sqrt(n))
    except Exception:
        r_eff = float("nan")
    return {"n_pair": len(ids), "delta_mean": round(float(np.mean(d)), 6),
            "delta_median": round(float(np.median(d)), 6),
            "p": float(f"{p:.3g}"), "effect_r": round(r_eff, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", required=True, help="逗号分隔输出目录")
    ap.add_argument("--pair", default="", help="配对比较 A:B，可多个逗号分隔")
    a = ap.parse_args()

    dirs = [HERE / d.strip() for d in a.dirs.split(",") if d.strip()]
    aggs, allrows = [], {}
    for d in dirs:
        if not (d / "manifest.json").exists():
            print(f"!! skip {d.name}: no manifest")
            continue
        agg = eval_dir(d)
        aggs.append(agg)
        rows = json.loads((d / "per_sample.json").read_text(encoding="utf-8"))["samples"]
        allrows[d.name] = rows
        print(json.dumps(agg, ensure_ascii=False))

    print("\n=== 配对检验 ===")
    pairs = [p.strip() for p in a.pair.split(",") if p.strip()]
    if not pairs and len(dirs) >= 2:
        pairs = [f"{dirs[0].name}:{dirs[1].name}"]
    results = {}
    for pr in pairs:
        left, right = [x.strip() for x in pr.split(":")]
        if left not in allrows or right not in allrows:
            print(f"!! pair {pr}: missing dir")
            continue
        print(f"\n{left}  vs  {right}")
        res = {}
        for key in ("iou", "pos_err_px", "scale_err", "brisque"):
            res[key] = wilcoxon_pair(allrows[left], allrows[right], key)
            print(f"  {key:13} {res[key]}")
        results[pr] = res
    if results:
        (HERE / "_pair_stats.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n写入 _pair_stats.json")


if __name__ == "__main__":
    main()
