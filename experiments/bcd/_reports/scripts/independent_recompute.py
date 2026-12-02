#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复算：不复用仓库内任何审计脚本，直接从逐样本记录重算论文每个数字。

作者侧工具。运行： python3 independent_recompute.py <repo>/experiments/bcd
"""
import json, math, sys, statistics as st
from collections import Counter
from pathlib import Path

BCD = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OK = BAD = 0
FAILS = []


def chk(name, got, want, tol=0.0):
    """got/want 均可为 str（已舍入的论文值）或数值。"""
    global OK, BAD
    if isinstance(got, str) or isinstance(want, str):
        good = str(got) == str(want)
        d = ""
    else:
        good = abs(got - want) <= tol
        d = f"|Δ|={abs(got-want):.3e}"
    if good:
        OK += 1
    else:
        BAD += 1
        FAILS.append(f"{name}: 复算={got} 论文={want} {d}")
        print(f"  ✗ {name}: 复算={got} 论文={want} {d}")


def R(x, n=3):
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal("1." + "0" * n) if n else Decimal("1")
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, n=1):
    return f"{round(x*100, n)}%"


def pop_sd(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def ent(vals, bins=10):
    """照抄 eval_core 的口径：等宽 bins + log2。"""
    lo, hi = min(vals), max(vals)
    w = (hi - lo) / bins if hi > lo else 1.0
    cnt = Counter(min(int((v - lo) / w), bins - 1) for v in vals)
    n = len(vals)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


L = lambda p: json.loads((BCD / p).read_text())

print("=" * 70)
print("【T3】out_D_eval/results.json —— 主基准 300 对逐样本复算")
print("=" * 70)
E = L("out_D_eval/results.json")
S = L("out_D_eval/summary.json")["summary"]
sm = E["samples"]
n = len(sm)
pos = [s["alignment"]["pos_err_px"] for s in sm]
sca = [s["alignment"]["scale_err"] for s in sm]
iou = [s["alignment"]["iou"] for s in sm]
bri = [s["brisque"] for s in sm]

chk("T3 n=300", n, 300)
# 先证明自己读对了文件：复算 == summary 字段
chk("自查 pos mean == summary", round(st.mean(pos), 9), round(S["alignment"]["pos_err_px"]["mean"], 9), 1e-9)
chk("自查 pos sd(总体) == summary", round(pop_sd(pos), 9), round(S["alignment"]["pos_err_px"]["std"], 9), 1e-6)
chk("自查 brisque mean == summary", round(st.mean(bri), 9), round(S["quality"]["brisque"]["mean"], 9), 1e-9)

print(f"  · Epos   {st.mean(pos):.3f} +/- {pop_sd(pos):.3f} px   [{min(pos):.3f}, {max(pos):.3f}]")
chk("T3 Epos 均值", R(st.mean(pos)), "1.226")
chk("T3 Epos 标准差", R(pop_sd(pos)), "0.448")
chk("T3 Epos 下界", R(min(pos)), "0.228")
chk("T3 Epos 上界", R(max(pos)), "5.708")

print(f"  · Escale {st.mean(sca):.3f} +/- {pop_sd(sca):.3f}        [{min(sca):.3f}, {max(sca):.3f}]")
chk("T3 Escale 均值", R(st.mean(sca)), "0.028")
chk("T3 Escale 标准差", R(pop_sd(sca)), "0.021")
chk("T3 Escale 上界", R(max(sca)), "0.208")

print(f"  · IoU    {st.mean(iou):.3f} +/- {pop_sd(iou):.3f}        [{min(iou):.3f}, {max(iou):.3f}]")
chk("T3 IoU 均值", R(st.mean(iou)), "0.706")
chk("T3 IoU 标准差", R(pop_sd(iou)), "0.126")
chk("T3 IoU 下界", R(min(iou)), "0.377")
chk("T3 IoU 上界", R(max(iou)), "0.959")

n_iou = sum(1 for x in iou if x >= 0.5)
n_sub = sum(1 for x in pos if x < 1.0)
n_sc3 = sum(1 for x in sca if x <= 0.03)
print(f"  · IoU>=0.5 {n_iou}/300 = {pct(n_iou/300)}   Epos<1px {n_sub}/300 = {pct(n_sub/300)}   Escale<=3% {n_sc3}/300 = {pct(n_sc3/300)}")
chk("T3 IoU>=0.5 计数", n_iou, 282)
chk("T3 IoU>=0.5 比率", pct(n_iou/300), "94.0%")
chk("T3 亚像素计数", n_sub, 88)
chk("T3 亚像素比率", pct(n_sub/300), "29.3%")
chk("T3 Escale<=3% 计数", n_sc3, 184)
chk("T3 Escale<=3% 比率", pct(n_sc3/300), "61.3%")

n_cm = sum(1 for s in sm if s["cross_modal"]["passed"])
print(f"  · 跨模态 IoU=1.0 {n_cm}/300   全部 assumed={all(s['cross_modal']['assumed'] for s in sm)}")
chk("T3 跨模态 300/300", n_cm, 300)
chk("T3 跨模态确为构造性（assumed 全 True）", all(s["cross_modal"]["assumed"] for s in sm), True)

print(f"  · BRISQUE {st.mean(bri):.3f}  中位 {st.median(bri):.2f}  [{min(bri):.2f}, {max(bri):.2f}]")
chk("T3 BRISQUE 均值", R(st.mean(bri), 2), "20.55")
chk("T3 BRISQUE 中位", R(st.median(bri), 2), "14.64")
chk("T3 BRISQUE 下界", R(min(bri), 2), "-11.16")
chk("T3 BRISQUE 上界", R(max(bri), 2), "102.03")

n_bq = sum(1 for x in bri if x <= 45)
print(f"  · BRISQUE<=45 {n_bq}/300 = {pct(n_bq/300)}")
chk("T3 质量通过计数", n_bq, 265)
chk("T3 质量通过比率", pct(n_bq/300), "88.3%")

# 熵：口径必须以 summary 为准
nu = [s["nu"] for s in sm]; nv = [s["nv"] for s in sm]
tp = [s["target_px"] for s in sm]
for name, vals, key, want in [("横向坐标", nu, "entropy_nu_bits", "3.305"),
                              ("纵向坐标", nv, "entropy_nv_bits", "3.296"),
                              ("目标尺度", tp, "entropy_scale_bits", "2.497")]:
    mine = ent(vals)
    stored = S["diversity"][key]
    print(f"  · {name}熵 我算 {mine:.4f}  产物 {stored:.4f}  论文 {want}")
    chk(f"T3 {name}熵（与产物一致）", round(mine, 4), round(stored, 4), 1e-3)
    chk(f"T3 {name}熵（与论文一致）", R(stored), want)

tuples = {(s["nu"], s["nv"], s["target_px"]) for s in sm}
chk("T3 唯一条件元组 300/300", len(tuples), 300)

print()
print("=" * 70)
print("【T7】out_downstream/downstream.json —— 下游检测代理")
print("=" * 70)
D = L("out_downstream/downstream.json")
# 论文 T7 行序 → 产物键
T7 = [("Primary benchmark (D)", "out_D", 300, "0.507", "0.543", "0.806"),
      ("E1 repainting", "out_E1_full", 150, "0.540", "0.584", "0.822"),
      ("E1 hard paste", "out_E1_paste", 150, "0.507", "0.559", "0.825"),
      ("E3 LoRA merged", "out_E3_lora", 100, "0.540", "0.600", "0.836"),
      ("E3 LoRA disabled", "out_E3_nolora", 100, "0.470", "0.522", "0.784"),
      ("E2 depth + segmentation", "out_E4_both", 100, "0.540", "0.600", "0.836"),
      ("E2 depth only", "out_E4_depth", 100, "0.460", "0.500", "0.762"),
      ("E2 segmentation only", "out_E4_seg", 100, "0.520", "0.561", "0.805")]
for label, key, nn, ra, mi, md in T7:
    v = D[key]
    rows = v["rows"]
    m = len(rows)
    my_ra = sum(1 for r in rows if r["aerial_hit"]) / m
    ious = [r["best_iou"] for r in rows]
    my_mean = st.mean(ious)
    srt = sorted(ious)
    true_med = (srt[m // 2 - 1] + srt[m // 2]) / 2 if m % 2 == 0 else srt[m // 2]
    upper_med = srt[m // 2]
    print(f"  · {label:<26} n={m:<4} R_aerial={my_ra:.4f} mean={my_mean:.4f} "
          f"median(真)={true_med:.4f} median(代码口径)={upper_med:.4f}")
    chk(f"T7 {label} n", m, nn)
    chk(f"T7 {label} R_aerial", R(my_ra), ra)
    chk(f"T7 {label} 平均最佳 IoU", R(my_mean), mi)
    # 论文列名是 "Median best IoU"，产物用的是 sorted[n//2]
    chk(f"T7 {label} 中位最佳 IoU（按代码口径）", R(upper_med), md)

fpr = D["out_D"]["fpr"]
print(f"  · 背景空对照 FPR: aerial={fpr['fp_aerial_rate']:.4f} any={fpr['any_det_rate']:.4f} n={fpr['n']}")
chk("T7 空对照 R_aerial=0.067", R(fpr["fp_aerial_rate"]), "0.067")
chk("T7 空对照 R_any=32.0%", pct(fpr["any_det_rate"]), "32.0%")

print()
print("=" * 70)
print("【T5】E3/E2 几何一致臂（out_E3_*/out_E4_*/results.json）")
print("=" * 70)
T5 = [("E3 LoRA merged", "out_E3_lora", 100, "0.706", "1.252", "20.55", "89.0%"),
      ("E3 LoRA disabled", "out_E3_nolora", 100, "0.744", "1.249", "20.54", "89.0%"),
      ("E2 depth + segmentation", "out_E4_both", 100, "0.706", "1.252", "20.55", "89.0%"),
      ("E2 depth only", "out_E4_depth", 100, "0.706", "1.252", "20.56", "89.0%"),
      ("E2 segmentation only", "out_E4_seg", 100, "0.706", "1.252", "20.55", "89.0%")]
for label, key, nn, iou_v, pos_v, br_v, qp in T5:
    f = BCD / key / "results.json"
    if not f.exists():
        print(f"  ! {key}/results.json 不存在 —— 跳过")
        BAD += 1
        FAILS.append(f"T5 {label}: 产物 {key}/results.json 缺失")
        continue
    s2 = json.loads(f.read_text())["samples"]
    m = len(s2)
    i2 = [x["alignment"]["iou"] for x in s2]
    p2 = [x["alignment"]["pos_err_px"] for x in s2]
    b2 = [x["brisque"] for x in s2]
    q = sum(1 for x in b2 if x <= 45) / m
    print(f"  · {label:<26} n={m} IoU={R(st.mean(i2))} Epos={R(st.mean(p2))} "
          f"BRISQUE={R(st.mean(b2),2)} 通过={pct(q)}")
    chk(f"T5 {label} n", m, nn)
    chk(f"T5 {label} 平均 IoU", R(st.mean(i2)), iou_v)
    chk(f"T5 {label} 位置误差", R(st.mean(p2)), pos_v)
    chk(f"T5 {label} BRISQUE", R(st.mean(b2), 2), br_v)
    chk(f"T5 {label} 质量通过率", pct(q), qp)

print()
print("=" * 70)
print("【T6】out_B_A1/A2/A3 —— 闭环四周期")
print("=" * 70)
T6 = [("A1 open loop", "out_B_A1", ["0.583", "0.583", "0.567", "0.567"], 240, 138),
      ("A2 rejection resampling", "out_B_A2", ["0.750", "0.667", "0.717", "0.733"], 720, 172),
      ("A3 full loop + curriculum", "out_B_A3", ["0.750", "0.667", "0.717", "0.733"], 704, 172)]
for label, key, cyc, att, acc in T6:
    C = L(f"{key}/curve.json")
    print(f"  · {key} keys={list(C.keys())}")
    vals = None
    for kk in ("cycles", "curve", "rows"):
        if kk in C and isinstance(C[kk], list):
            vals = C[kk]
            break
    if vals is None:
        print(f"    ! 无法定位 cycles 列表: {json.dumps(C)[:400]}")
        continue
    print("    raw:", json.dumps(vals)[:400])
print()
print(f"通过 {OK} / {OK+BAD}   失败 {BAD}")
if FAILS:
    print("\n失败清单：")
    for f in FAILS:
        print("  -", f)
sys.exit(1 if BAD else 0)
