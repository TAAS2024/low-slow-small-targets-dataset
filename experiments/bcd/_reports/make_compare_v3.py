#!/usr/bin/env python3
"""make_compare_v3.py — 按「同口径」分组生成 A 线对照表（只读，替代过期的 compare_v2.md）

口径规则（12-02 A1 差异排查结论，见 笔记 08-工作日志-LOG.md）：
  * 归档 out_B_A1/A2/A3（10-07, V23 论文）     → dval = linear
  * out_B_A1_repro_linear                      → linear，当前代码（复现校验）
  * out_B_*_v2 / *_v3 / A2_failure             → dval = disparity（当前默认）
  不同口径之间**不得**直接比较通过率；只在同组内比。

用法：python3 _reports/make_compare_v3.py  [> 写入 _reports/compare_v3.md]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # experiments/bcd
sys.path.insert(0, str(HERE.parent.parent))
from loop.router import stage_of  # noqa: E402

GROUPS = [
    ("linear（归档 V23 口径）", [
        ("A1", "out_B_A1"), ("A2", "out_B_A2"), ("A3", "out_B_A3"),
        ("A1 复现(当前代码)", "out_B_A1_repro_linear"),
    ]),
    ("disparity（当前默认口径，升级后对照）", [
        ("A1", "out_B_A1_v2"), ("A1 复跑", "out_B_A1_v3"),
        ("A2", "out_B_A2_v2"), ("A3", "out_B_A3_v2"),
        ("A2 failure-alloc", "out_B_A2_failure"),
    ]),
]


def summarize(run: str):
    p = HERE / run / "curve.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text(encoding="utf-8"))
    res = c.get("results", [])
    stages = Counter()
    r0 = []
    for r in res:
        r0.append(r.get("round0_pass_rate"))
        for code, n in (r.get("round0_failure_hist") or {}).items():
            stages[stage_of(code)] += n
    cum = c.get("cumulative") or {}
    done = len(res) == c.get("cycles")
    return {
        "cycles": f"{len(res)}/{c.get('cycles')}" + ("" if done else " (未完成)"),
        "attempts": cum.get("attempts"), "accepted": cum.get("accepted"),
        "yield": cum.get("yield"),
        "r0_mean": round(sum(x for x in r0 if x is not None) / max(1, len(r0)), 4) if r0 else None,
        "r0": r0, "stages": dict(sorted(stages.items())),
        "brisque": [r.get("brisque_mean") for r in res],
    }


def main():
    out = ["# A 线对照表 v3（按 dval 口径分组；compare_v2.md 已作废）", "",
           "> 自动生成：`python3 _reports/make_compare_v3.py`。组间通过率**不可直接比较**。", ""]
    hdr = "| 臂 | run | cycles | attempts | accepted | yield | round0 均值 | round0 逐 cycle | round0 阶段分布 | brisque 均值 |"
    for title, runs in GROUPS:
        out += [f"## {title}", "", hdr, "|" + "---|" * 10]
        for arm, run in runs:
            s = summarize(run)
            if s is None:
                out.append(f"| {arm} | {run} | (未运行) | | | | | | | |")
                continue
            out.append(f"| {arm} | {run} | {s['cycles']} | {s['attempts']} | {s['accepted']} | "
                       f"{s['yield']} | {s['r0_mean']} | {s['r0']} | {s['stages']} | {s['brisque']} |")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
