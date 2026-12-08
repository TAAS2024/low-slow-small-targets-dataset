#!/usr/bin/env python3
"""旧 run（V23 数字来源）vs 升级后 run 的数字对照表 → _reports/compare_v2.md"""
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loop_driver import stage_of  # noqa: E402

PAIRS = [("A1", "out_B_A1", "out_B_A1_v2"), ("A2", "out_B_A2", "out_B_A2_v2"),
         ("A3", "out_B_A3", "out_B_A3_v2"), ("A2 failure", "out_B_A2", "out_B_A2_failure")]


def stats(run):
    p = HERE / run / "curve.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    res = d.get("results", [])
    st = Counter()
    for r in res:
        for c, n in (r.get("round0_failure_hist") or {}).items():
            st[stage_of(None if c == "PASS" else c)] += n
    r0 = [r.get("round0_pass_rate") for r in res if r.get("round0_pass_rate") is not None]
    cum = d.get("cumulative") or {}
    return {"cycles": len(res), "attempts": cum.get("attempts"), "accepted": cum.get("accepted"),
            "yield": cum.get("yield"), "r0_pass_mean": round(sum(r0) / len(r0), 4) if r0 else None,
            "r0_curve": r0, "stage": dict(st)}


def closed(run):
    p = HERE / run / "curve.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return [{k: r.get(k) for k in ("cycle", "attempts", "n_accepted", "yield_per_attempt", "round0_pass_rate",
                                   "probe", "theta", "ratchet_event", "guard", "finetune", "adapter_hash",
                                   "params", "raw_gate_rejects", "clip_drone_accepted")} for r in d["results"]]


lines = ["# 数字变更对照（旧 = V23 论文数字来源；新 = 升级后重跑）\n",
         "| 臂 | run | cycles | attempts | accepted | yield | round0 通过率均值 | round0 逐 cycle | round0 阶段分布 |",
         "|---|---|---|---|---|---|---|---|---|"]
for name, old, new in PAIRS:
    for tag, run in (("旧", old), ("新", new)):
        s = stats(run)
        if s is None:
            lines.append(f"| {name} | {tag} {run} | (未完成) | | | | | | |")
            continue
        lines.append(f"| {name} | {tag} {run} | {s['cycles']} | {s['attempts']} | {s['accepted']} | {s['yield']} | "
                     f"{s['r0_pass_mean']} | {s['r0_curve']} | {s['stage']} |")
for run in sys.argv[1:]:
    c = closed(run)
    if c:
        lines += [f"\n## 闭环 {run}\n", "```json", json.dumps(c, ensure_ascii=False, indent=1, default=str), "```"]
dst = HERE / "_reports" / "compare_v2.md"
dst.parent.mkdir(exist_ok=True)
dst.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:14]))
