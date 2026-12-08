#!/usr/bin/env python3
"""build_arm_a1.py — 为 arms_v2 / arms_v2_s1 / arms_v2_s2 补 A1 臂（2026-12-04，13 号笔记）
A1 = A2nf 的 train.txt 中合成行 pool/images/dXXXX.jpg → a1_cp/images/dXXXX.jpg（同 sample_id）
→ A1 vs A2nf 逐样本配对：同背景、同无人机、同位置尺寸、同标签，唯一变量 = CDFF 融合。
不改任何既有臂文件。
"""
from __future__ import annotations

import json
from pathlib import Path

DOWN = Path(__file__).resolve().parent.parent
POOL, CP = DOWN / "data" / "syn" / "pool" / "images", DOWN / "data" / "syn" / "a1_cp" / "images"

import sys
for root in (sys.argv[1:] or ["arms_v2", "arms_v2_s1", "arms_v2_s2"]):
    R = DOWN / root
    src = (R / "A2nf" / "train.txt").read_text().split()
    out, n = [], 0
    for p in src:
        if p.startswith(str(POOL)):
            q = CP / Path(p).name
            assert q.exists(), q
            out.append(str(q)); n += 1
        else:
            out.append(p)
    d = R / "A1"; d.mkdir(exist_ok=True)
    (d / "train.txt").write_text("\n".join(out) + "\n")
    (d / "data.yaml").write_text(f"path: {DOWN}\ntrain: {d / 'train.txt'}\nval: {R / 'val.txt'}\nnc: 1\nnames: ['drone']\n")
    (d / "meta.json").write_text(json.dumps({"arm": "A1", "n_real": len(out) - n, "n_syn": n,
                                             "selection": "A1 = A2nf 同 sample_id 的 Copy-Paste 版本",
                                             "paired_with": str(R / "A2nf")}, indent=1, ensure_ascii=False))
    print(f"[OK] {root}/A1 real {len(out) - n} + cp {n}")
