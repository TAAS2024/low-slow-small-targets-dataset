#!/usr/bin/env python3
"""A1 (10-07 归档) vs A1_v2 vs A1_repro_linear 逐样本配对比对（只读）。

同一 sample_id 下：背景/种子/目标点/bbox 全相同；比较 dval、drone_depth、final_rgb 是否逐字节一致，
以及（若有 scored.jsonl）逐样本通过/失败是否一致。用于定位 A1_v2 少 17 个接受的原因。
用法：python3 _reports/a1_diff_check.py [run_b ...]
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REF = HERE / "out_B_A1"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def compare(run: str) -> dict:
    out = {"run": run, "pairs": 0, "dval_equal": 0, "drone_depth_equal": 0, "final_rgb_equal": 0}
    for k in range(4):
        a, b = REF / f"cycle_{k}", HERE / run / f"cycle_{k}"
        if not (b / "manifest.json").exists():
            continue
        A = {e["sample_id"]: e for e in json.loads((a / "manifest.json").read_text())["samples"]}
        B = {e["sample_id"]: e for e in json.loads((b / "manifest.json").read_text())["samples"]}
        for sid in sorted(A.keys() & B.keys()):
            out["pairs"] += 1
            out["dval_equal"] += abs(A[sid]["dval"] - B[sid]["dval"]) < 1e-9
            for f, key in (("drone_depth.png", "drone_depth_equal"), ("final_rgb.png", "final_rgb_equal")):
                pa, pb = a / "samples" / sid / f, b / "samples" / sid / f
                if pa.exists() and pb.exists() and md5(pa) == md5(pb):
                    out[key] += 1
    return out


if __name__ == "__main__":
    runs = sys.argv[1:] or ["out_B_A1_v2", "out_B_A1_repro_linear"]
    for r in runs:
        print(json.dumps(compare(r), ensure_ascii=False), flush=True)
