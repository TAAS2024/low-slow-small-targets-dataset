#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复算 第 2 部分：T4/T5边界/T6/T8/T2 + 附录"""
import json, sys, math, statistics as st
from collections import Counter
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

BCD = Path(sys.argv[1]).resolve()
OK = BAD = 0
FAILS = []


def chk(name, got, want, tol=None):
    global OK, BAD
    if isinstance(got, (tuple, list)):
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


L = lambda p: json.loads((BCD / p).read_text())

print("=" * 70)
print("【T4 / §4.5.1】out_E1_fusion/fusion.json")
print("=" * 70)
F = L("out_E1_fusion/fusion.json")
res = {r["dir"]: r["metrics"] for r in F["results"]}
pr = {p["pair"]: p["metrics"] for p in F["pairs"]}
P = pr["out_E1_full vs out_E1_paste"]
for metric, cols in [("lcr", ("1.338", "1.655", "-0.317", "4.9e-05")),
                     ("rlj", ("0.243", "0.247", "-0.004", "9.5e-01")),
                     ("bge", ("2.153", "2.253", "-0.100", "9.6e-01"))]:
    a = res["out_E1_full"][metric]["mean"]
    b = res["out_E1_paste"][metric]["mean"]
    d = P[metric]["mean_diff"]
    p = P[metric]["wilcoxon_p"]
    print(f"  · {metric}: full={a:.4f} paste={b:.4f} diff={d:.4f} p={p:.4g}")
    chk(f"T4 {metric} repaint", R(a), cols[0])
    chk(f"T4 {metric} paste", R(b), cols[1])
    chk(f"T4 {metric} 配对差", R(d), cols[2])
chk("T4 LCR Wilcoxon p", f"{P['lcr']['wilcoxon_p']:.1e}", "4.9e-05")
chk("T4 RLJ Wilcoxon p", f"{P['rlj']['wilcoxon_p']:.1e}", "9.5e-01")
chk("T4 BGE Wilcoxon p", f"{P['bge']['wilcoxon_p']:.1e}", "9.6e-01")

# §4.5.1 正文 [119] 的几何/质量等同性声明
m1, m2 = L("out_E1_full/metrics.json"), L("out_E1_paste/metrics.json")
print(f"  · E1 几何: pos {m1['pos_err_mean_px']} / {m2['pos_err_mean_px']}, "
      f"IoU {m1['iou_mean']} / {m2['iou_mean']}, "
      f"BRISQUE {m1['brisque_mean']} / {m2['brisque_mean']}, "
      f"pass {m1['brisque_pass_rate']} / {m2['brisque_pass_rate']}")
chk("§4.5.1 两臂位置误差均 1.241", (R(m1["pos_err_mean_px"]), R(m2["pos_err_mean_px"])), ("1.241", "1.241"))
chk("§4.5.1 两臂 IoU 均 0.706", (R(m1["iou_mean"]), R(m2["iou_mean"])), ("0.706", "0.706"))
chk("§4.5.1 BRISQUE 差 0.03", R(abs(m1["brisque_mean"] - m2["brisque_mean"]), 2), "0.03")
chk("§4.5.1 两臂通过率均 88.7%", (f"{m1['brisque_pass_rate']*100:.1f}%", f"{m2['brisque_pass_rate']*100:.1f}%"), ("88.7%", "88.7%"))

print()
print("=" * 70)
print("【T5 边界部分 / §4.5.2】out_fusion_e1e4/fusion.json")
print("=" * 70)
G = L("out_fusion_e1e4/fusion.json")
gres = {r["dir"]: r["metrics"] for r in G["results"]}
gpr = {p["pair"]: p["metrics"] for p in G["pairs"]}
for metric, want in [("bge", ("2.286", "2.114", "2.316")), ("lcr", ("1.302", "1.268", "1.258"))]:
    v = [gres[d][metric]["mean"] for d in ("out_E4_both", "out_E4_depth", "out_E4_seg")]
    print(f"  · {metric}: both={v[0]:.4f} depth={v[1]:.4f} seg={v[2]:.4f}   论文 {want}")
    chk(f"§4.5.2 {metric} dual", R(v[0]), want[0])
    chk(f"§4.5.2 {metric} depth-only", R(v[1]), want[1])
    chk(f"§4.5.2 {metric} seg-only", R(v[2]), want[2])

pb = gpr["out_E4_both vs out_E4_depth"]["bge"]["wilcoxon_p"]
ps = gpr["out_E4_both vs out_E4_seg"]["bge"]["wilcoxon_p"]
db = gpr["out_E4_both vs out_E4_depth"]["bge"]["mean_diff"]
ds = gpr["out_E4_both vs out_E4_seg"]["bge"]["mean_diff"]
print(f"  · BGE 配对: dual-depth Δ={db:+.4f} p={pb:.2e} | dual-seg Δ={ds:+.4f} p={ps:.2e}")
chk("§4.5.2 BGE p(dual vs depth)", f"{pb:.1e}", "1.1e-05")
chk("§4.5.2 BGE p(dual vs seg)", f"{ps:.2e}", "5.95e-03")

# ★ 派生论断核验：论文称「dual 臂在 BGE 上最差」
vals = {d: gres[d]["bge"]["mean"] for d in gres}
worst = max(vals, key=vals.get)
print(f"\n  ★ 派生论断核验：论文称『dual 臂 BGE 最差』")
print(f"    BGE 均值排序（高=差）: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(vals.items(), key=lambda x: -x[1])))
print(f"    实测最差臂 = {worst}   → 论文宣称 dual 最差")
dual_is_worst = worst == "out_E4_both"
chk("★ 派生论断：'dual 臂 BGE 最差' 成立", dual_is_worst, True)
if not dual_is_worst:
    print(f"    ⚠ 且 dual-seg 的配对差为 {ds:+.4f}（p={ps:.3e}）：dual 显著**优于** seg-only，方向与句子相反")

print()
print("=" * 70)
print("【T6 / §4.6】out_B_A1, A2, A3")
print("=" * 70)
T6 = [("A1 open loop", "out_B_A1", ["0.583", "0.583", "0.567", "0.567"], 240, 138),
      ("A2 rejection resampling", "out_B_A2", ["0.750", "0.667", "0.717", "0.733"], 720, 172),
      ("A3 full loop + curriculum", "out_B_A3", ["0.750", "0.667", "0.717", "0.733"], 704, 172)]
tinfo = {}
for label, key, cyc, att, acc in T6:
    C = L(f"{key}/curve.json")
    rs = C["results"]
    a1 = key == "out_B_A1"
    field = "yield_per_attempt" if a1 else "acceptance_over_targets"
    got = [R(r[field]) for r in rs]
    tot_att = sum(r["attempts"] for r in rs)
    tot_acc = sum(r["n_accepted"] for r in rs)
    gt = sum(r["gen_sec"] for r in rs)
    print(f"  · {key}: {field} = {got}   attempts={tot_att} accepted={tot_acc} gen_sec={gt:.0f}")
    chk(f"T6 {label} 四周期值", got, cyc)
    chk(f"T6 {label} 累计尝试", tot_att, att)
    chk(f"T6 {label} 累计接受", tot_acc, acc)
    tinfo[key] = (tot_att, gt)

# §4.6 派生：A3 vs A2 时间与每尝试时间
a2_att, a2_gen = tinfo["out_B_A2"]
a3_att, a3_gen = tinfo["out_B_A3"]
print(f"  · A3 gen={a3_gen:.0f}s  A2 gen={a2_gen:.0f}s   Δ={a3_gen-a2_gen:+.0f}s ({(a3_gen/a2_gen-1)*100:+.1f}%)")
chk("§4.6 A3 总时长 14,596 s", f"{round(a3_gen):,}", "14,596")
chk("§4.6 A2 总时长 12,854 s", f"{round(a2_gen):,}", "12,854")
chk("§4.6 A3 每次尝试 20.73 s", R(a3_gen / a3_att, 2), "20.73")
chk("§4.6 A2 每次尝试 17.85 s", R(a2_gen / a2_att, 2), "17.85")
chk("§4.6 每尝试 +16.1%", f"{(a3_gen/a3_att)/(a2_gen/a2_att)*100-100:+.1f}%", "+16.1%")
chk("§4.6 总时长 +13.5%", f"{(a3_gen/a2_gen)*100-100:+.1f}%", "+13.5%")
chk("§4.6 尝试数 -2.2%", f"{(a3_att/a2_att)*100-100:+.1f}%", "-2.2%")

# 71% A1 拒绝携带 undetectable 码
C1 = L("out_B_A1/curve.json")
codes = Counter()
for r in C1["results"]:
    for rd in r.get("rounds", []):
        for k, v in rd.get("failure_hist", {}).items():
            codes[k.split(" ")[0]] += v
print("  · A1 失败码分布:", dict(codes))
tot = sum(codes.values())
und = sum(v for k, v in codes.items() if "UNDETECTABLE" in k)
print(f"    undetectable {und}/{tot} = {und/tot*100:.0f}%")
chk("§4.6 A1 undetectable 占 71%", f"{und/tot*100:.0f}%", "71%")

print()
print("=" * 70)
print("【T8 / §4.7】解析器对比")
print("=" * 70)
cands = list(BCD.glob("**/*pars*")) + list(BCD.glob("**/*llm*")) + list(BCD.glob("**/*schema*"))
print("  候选产物:", [str(c.relative_to(BCD)) for c in cands][:10])
print()
print("=" * 70)
print("【T2】吞吐（out_D/timing.json）")
print("=" * 70)
T = L("out_D/timing.json")
print("  keys:", list(T.keys())[:10])
print(json.dumps(T, indent=1)[:600])

print()
print(f"通过 {OK} / {OK+BAD}   失败 {BAD}")
if FAILS:
    print("\n失败清单：")
    for f in FAILS:
        print("  -", f)
sys.exit(1 if BAD else 0)
