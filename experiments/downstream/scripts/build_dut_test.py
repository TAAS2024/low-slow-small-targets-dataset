#!/usr/bin/env python3
"""build_dut_test.py — DUT Anti-UAV detection/test（2200 张独立图）→ eval_v2 可用的跨域测试集（12-05）

为什么要它：AntiUAV 测试集 91 clip 只有 10 个独立录像 session，三 seed 下 MDE≈3.2 pp，
所有 <1 pp 的选样效应在这个测试集上原理上测不出来。DUT 是另一所学校、另一批相机、
单帧独立采样的可见光无人机检测集，且训练侧从未见过 → 同时充当「跨域泛化」与「高功效」测试。

聚类单元：DUT 未给视频归属，按连续编号 20 张一块作为 pseudo-session（保守，防止相邻帧同源导致 CI 过窄）。
输出：data/test/dut_test/{images(符号链接), labels, manifest.json}
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path("/mnt/d/learning/ObsidianVault/Paper-低慢小数据集生成架构/0-database/DUT-Anti-UAV/test")
DOWN = Path(__file__).resolve().parent.parent
OUT = DOWN / "data" / "test" / "dut_test"
BLOCK = 20


def main() -> int:
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    img_link = OUT / "images"
    if not img_link.exists():
        os.symlink(SRC / "img", img_link)
    rows, n_box, n_empty = [], 0, 0
    for x in sorted((SRC / "xml").glob("*.xml")):
        r = ET.parse(x).getroot()
        W = float(r.find("size/width").text); H = float(r.find("size/height").text)
        lines = []
        for o in r.findall("object"):
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2 = max(0, x1), min(W, x2); y1, y2 = max(0, y1), min(H, y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        if not lines:
            n_empty += 1
            continue                      # eval_v2 的 loadtxt 不支持空标签；无目标图不计入（只评检出能力）
        n_box += len(lines)
        (OUT / "labels" / f"{x.stem}.txt").write_text("\n".join(lines) + "\n")
        idx = int(x.stem)
        rows.append({"stem": x.stem, "video": f"dutblk_{(idx - 1) // BLOCK:03d}_0_0", "src_w": W, "src_h": H})
    (OUT / "manifest.json").write_text(json.dumps({"source": str(SRC), "n_images": len(rows),
                                                   "n_boxes": n_box, "n_empty_skipped": n_empty,
                                                   "cluster": f"pseudo-session = {BLOCK} 连号图",
                                                   "images": rows}, indent=0))
    print(f"[dut] images={len(rows)} boxes={n_box} empty_skipped={n_empty} blocks={len({r['video'] for r in rows})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
