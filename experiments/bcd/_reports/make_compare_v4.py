#!/usr/bin/env python3
"""make_compare_v4.py — 架构升级 A4 系列 vs A 线四臂（只读，disparity 口径，seed 0）
=====================================================================================
输出 _reports/compare_v4.md + compare_v4.json。

指标
----
  quota       = accepted / targets（配额完成率）
  yield       = accepted / attempts（单次尝试产出率）
  r0          = round0 通过率（不受重试影响，衡量「第一次就画对」）
  att/acc     = 每接受 1 张消耗的渲染次数（算力口径）
  wasted      = 重试中前一轮失败码为 V6/V7（换种子不可能翻盘）的尝试数
  stage mix   = 被接受样本的距离分布（闸门/重试过滤会不会把远场挤掉）
  z / p       = 与 A1 的两比例 z 检验（09 §8 公式）

验收（04 §5 第 1 条）：quota↑ 且 yield↑ 相对 A1，均需 p<0.05。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ARMS = [("A1", "out_B_A1_v2"), ("A2", "out_B_A2_v2"), ("A3", "out_B_A3_v2"),
        ("A2_failure", "out_B_A2_failure"), ("A2U", "out_B_A2U_v3"), ("A1G", "out_B_A1G_v3"),
        ("A4", "out_B_A4_v3"), ("A4L", "out_B_A4L_v3")]


def stage(c):
    if not c:
        return "PASS"
    h = c.split("_")[0].split("(")[0].split(" ")[0].upper()
    if len(h) == 2 and h[0] in "SVA" and h[1].isdigit():
        return "V" + h[1]
    return "V7"


def z_test(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    z = (p2 - p1) / se
    pv = math.erfc(abs(z) / math.sqrt(2))
    return round(z, 2), round(pv, 4)


def load(d: Path):
    if not (d / "curve.json").exists():
        return None
    c = json.loads((d / "curve.json").read_text())
    if len(c["results"]) < c["cycles"]:
        return None
    rows = []
    for k in range(c["cycles"]):
        p = d / f"cycle_{k}" / "scored.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.open()]
    return c, rows


def analyse(name, d):
    got = load(HERE / d)
    if not got:
        return None
    c, rows = got
    R = c["results"]
    tgt = sum(r["n_targets"] for r in R)
    att = sum(r["attempts"] for r in R)
    acc = sum(r["n_accepted"] for r in R)
    r0 = [x for x in rows if x["round"] == 0]
    r0p = sum(x["passed"] for x in r0)
    if not rows:  # A1_v2 早于 scored.jsonl 落盘：从 curve 回退（A1 无重试，round0 = 全部尝试）
        r0 = [None] * sum(r["n_targets"] for r in R)
        r0p = round(sum(r["round0_pass_rate"] * r["n_targets"] for r in R))
    by = defaultdict(dict)
    for x in rows:
        by[(x["gid"])][x["round"]] = x
    wasted = 0
    retry_tab = defaultdict(lambda: [0, 0])
    for g, rs in by.items():
        for rn in rs:
            if rn == 0:
                continue
            st = stage(rs[rn - 1]["failure_code"])
            retry_tab[st][1] += 1
            retry_tab[st][0] += int(rs[rn]["passed"])
            if st in ("V6", "V7"):
                wasted += 1
    accepted = [x for x in rows if x["passed"]]
    dist_acc = Counter(x["distance"] for x in accepted)
    far = sum(v for k, v in dist_acc.items() if k >= 120)
    gates = [r.get("bg_gate") for r in R if r.get("bg_gate")]
    sec = sum(r["gen_sec"] for r in R) + sum(g["sec"] for g in gates)
    return {
        "arm": name, "targets": tgt, "attempts": att, "accepted": acc,
        "quota": round(acc / tgt, 4), "yield": round(acc / max(att, 1), 4),
        "r0": round(r0p / max(len(r0), 1), 4), "r0_pass": r0p, "r0_n": len(r0),
        "att_per_acc": round(att / max(acc, 1), 2), "gpu_sec_per_acc": round(sec / max(acc, 1), 1),
        "wasted_retries": wasted,
        "retry_success": {k: f"{v[0]}/{v[1]}" for k, v in sorted(retry_tab.items())},
        "r0_stage": dict(Counter(stage(x["failure_code"]) for x in r0 if x)),
        "far_share_acc": round(far / len(accepted), 3) if accepted else None,
        "gate_rejected": sum(g["rejected"] for g in gates) if gates else None,
        "gate_checked": sum(g["checked"] for g in gates) if gates else None,
        "per_cycle": [(r["n_accepted"], r["attempts"]) for r in R],
    }


def main():
    res = [r for r in (analyse(n, d) for n, d in ARMS) if r]
    base = next(r for r in res if r["arm"] == "A1")
    for r in res:
        r["z_quota_vs_A1"] = z_test(base["accepted"], base["targets"], r["accepted"], r["targets"])
        r["z_yield_vs_A1"] = z_test(base["accepted"], base["attempts"], r["accepted"], r["attempts"])
        r["z_r0_vs_A1"] = z_test(base["r0_pass"], base["r0_n"], r["r0_pass"], r["r0_n"])
        qz, qp = r["z_quota_vs_A1"]
        yz, yp = r["z_yield_vs_A1"]
        r["criterion1"] = bool(r["arm"] != "A1" and qz > 0 and yz > 0 and qp < 0.05 and yp < 0.05)
    L = ["# compare_v4 — 架构升级 A4 系列（disparity 口径，seed 0，4×60）", "",
         "| 臂 | acc/tgt | attempts | 配额 | yield | r0 | att/acc | GPU s/acc | 浪费重试(V6/V7) | 远场占比(≥120m) | z配额 (p) | z yield (p) | 验收①|",
         "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|:--|:--:|"]
    for r in res:
        L.append(f"| {r['arm']} | {r['accepted']}/{r['targets']} | {r['attempts']} | {r['quota']:.4f} | "
                 f"{r['yield']:.4f} | {r['r0']:.4f} | {r['att_per_acc']} | {r['gpu_sec_per_acc']} | "
                 f"{r['wasted_retries']} | {r['far_share_acc']} | {r['z_quota_vs_A1'][0]} ({r['z_quota_vs_A1'][1]}) | "
                 f"{r['z_yield_vs_A1'][0]} ({r['z_yield_vs_A1'][1]}) | {'✅' if r['criterion1'] else '—'} |")
    L += ["", "## 重试成功率（前一轮失败阶段 → 下一轮通过）", ""]
    for r in res:
        L.append(f"- **{r['arm']}**：{r['retry_success']}；round0 阶段分布 {r['r0_stage']}"
                 + (f"；闸门拒 {r['gate_rejected']}/{r['gate_checked']}" if r['gate_checked'] else ""))
    L += ["", "> 验收①：相对 A1，配额与 yield 同时上升且两比例 z 检验均 p<0.05。"]
    out = HERE / "_reports"
    (out / "compare_v4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "compare_v4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("\n".join(L))


if __name__ == "__main__":
    main()
