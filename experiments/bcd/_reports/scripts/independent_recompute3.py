#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复算 第 3 部分：T8 解析器、T2 吞吐、E2 验证池、附录"""
import json, sys, statistics as st
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

REPO = Path(sys.argv[1]).resolve()
BCD = REPO / "experiments/bcd"
OK = BAD = 0
FAILS = []


def chk(name, got, want, tol=None):
    global OK, BAD
    if isinstance(got, dict):
        good = dict(got) == dict(want)
    elif isinstance(got, (tuple, list)):
        good = list(map(str, got)) == list(map(str, want))
    elif isinstance(got, str) or isinstance(want, str):
        good = str(got) == str(want)
    else:
        good = abs(got - want) <= (tol if tol is not None else 1e-9)
    if good:
        OK += 1
    else:
        BAD += 1
        FAILS.append(f"{name}: 复算={got} 论文={want}")
        print(f"  ✗ {name}: 复算={got} 论文={want}")


def R(x, n=3):
    q = Decimal("1." + "0" * n) if n else Decimal("1")
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


L = lambda p: json.loads(Path(p).read_text())

print("=" * 70)
print("【T8】experiments/llm_eval/results.json")
print("=" * 70)
Q = L(REPO / "experiments/llm_eval/results.json")
ov = Q["overall"]
for f, items, llm, tpl, diff in [
        ("scene_type", 95, "0.979", "0.821", "+0.158"),
        ("time_of_day", 92, "1.000", "0.804", "+0.196"),
        ("weather", 91, "0.967", "0.868", "+0.099"),
        ("camera_position", 94, "1.000", "0.862", "+0.138"),
        ("action", 95, "0.979", "0.895", "+0.084")]:
    ni = ov["llm"]["field_n"][f]
    a = ov["llm"]["field_accuracy"][f]
    b = ov["template"]["field_accuracy"][f]
    d = a - b
    print(f"  · {f:<16} n={ni:<3} llm={a:.4f} tpl={b:.4f} Δ={d:+.4f}")
    chk(f"T8 {f} items", ni, items)
    chk(f"T8 {f} LLM 准确率", R(a), llm)
    chk(f"T8 {f} 模板准确率", R(b), tpl)
    chk(f"T8 {f} 差值", f"{d:+.3f}", diff)

cm_l = ov["llm"]["complete_match_rate"]
cm_t = ov["template"]["complete_match_rate"]
print(f"  · 完整 schema: llm={cm_l:.4f} tpl={cm_t:.4f} Δ={cm_l-cm_t:+.4f}")
chk("T8 完整 schema LLM", R(cm_l), "0.930")
chk("T8 完整 schema 模板", R(cm_t), "0.570")
chk("T8 完整 schema 差值", f"{cm_l-cm_t:+.3f}", "+0.360")

ir = Q["invalid_rate"]
print("  · invalid_rate:", json.dumps(ir)[:400])
print()

print("=" * 70)
print("【T2】吞吐 out_D/timing.json")
print("=" * 70)
T = L(BCD / "out_D/timing.json")
sec = [t["sec"] for t in T]
print(f"  · n={len(sec)} mean={st.mean(sec):.3f} median={st.median(sec):.3f} "
      f"min={min(sec):.2f} max={max(sec):.2f}  ok={sum(1 for t in T if t['ok'])}")
chk("T2 n=300", len(sec), 300)
chk("T2 均值 14.58 s", R(st.mean(sec), 2), "14.58")
chk("T2 中位 14.57 s", R(st.median(sec), 2), "14.57")
chk("T2 下界 12.37 s", R(min(sec), 2), "12.37")
chk("T2 上界 18.30 s", R(max(sec), 2), "18.30")

print()
print("=" * 70)
print("【§4.4 / T-C1】out_E2/metrics.json —— 验证链 vs 单一标量")
print("=" * 70)
E2 = L(BCD / "out_E2/metrics.json")
rows = E2["rows"]
n = len(rows)
w = {i for i, r in enumerate(rows) if r["brisque_pass"]}
s = {i for i, r in enumerate(rows) if r["validator_pass"]}
b = w & s
onlyD = [r for r in rows if r["src"] == "out_D"]
print(f"  · n={n}  weak={len(w)} ({len(w)/n*100:.1f}%)  strong={len(s)} ({len(s)/n*100:.1f}%)  both={len(b)}")
chk("§4.4 池 n=302", n, 302)
chk("§4.4 仅 BRISQUE 接受 267", len(w), 267)
chk("§4.4 仅 BRISQUE 接受 88.4%", f"{len(w)/n*100:.1f}%", "88.4%")
chk("§4.4 链接受 161", len(s), 161)
chk("§4.4 链接受 53.3%", f"{len(s)/n*100:.1f}%", "53.3%")
chk("§4.4 链拒绝 141", n - len(s), 141)
chk("§4.4 链拒绝 46.7%", f"{(n-len(s))/n*100:.1f}%", "46.7%")
chk("§4.4 标量拒绝 35", n - len(w), 35)
jac = len(b) / len(w | s)
print(f"  · 两者同时接受={len(b)}  Jaccard={jac:.4f}")
chk("§4.4 同时接受 158", len(b), 158)
chk("§4.4 Jaccard 0.585", R(jac), "0.585")
both_rej = n - len(w | s)
print(f"  · 同时拒绝={both_rej}  一致率={(len(b)+both_rej)/n:.4f}")
# 摘要：109 of 267 (40.8%)
rej_of_accepted = len(w) - len(b)
print(f"  · 在被标量接受的 267 中，链再拒 {rej_of_accepted} ({rej_of_accepted/len(w)*100:.1f}%)")
chk("摘要 109/267 被链再拒", rej_of_accepted, 109)
chk("摘要 109/267 = 40.8%", f"{rej_of_accepted/len(w)*100:.1f}%", "40.8%")
# 300-only 口径
n2 = len(onlyD)
w2 = sum(1 for r in onlyD if r["brisque_pass"])
s2 = sum(1 for r in onlyD if r["validator_pass"])
b2 = sum(1 for r in onlyD if r["brisque_pass"] and r["validator_pass"])
u2 = w2 + s2 - b2
print(f"  · 300-only: n={n2} weak={w2} strong={s2} both={b2} Jaccard={b2/u2:.3f}")
chk("§4.4 300-only 池构成", (n2, w2, s2, b2), (300, 265, 161, 158))
srcs = __import__("collections").Counter(r["src"] for r in rows)
print(f"  · 池来源: {dict(srcs)}")
chk("§4.4 池 = out_D 300 + 两条难例", dict(srcs), {"out_D": 300, "out_E1_full": 1, "out_E1_paste": 1})

print()
print(f"通过 {OK} / {OK+BAD}   失败 {BAD}")
if FAILS:
    print("\n失败清单：")
    for f in FAILS:
        print("  -", f)
sys.exit(1 if BAD else 0)
