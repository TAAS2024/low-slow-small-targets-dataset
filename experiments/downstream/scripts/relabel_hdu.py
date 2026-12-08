#!/usr/bin/env python3
"""relabel_hdu.py — 用 H/D/U 训练感知校验器离线重标注合成池（2026-12-04，14 号笔记 §6 Step 1）

不重新生成、不改 pool/ 任何文件。输出：
  data/syn/pool/hdu_labels.json     每张：H 判定/告警、12 维特征、D realism、U hardness
  data/syn/pool/hdu_thresholds.json H 阈值（真实帧标定）
  data/syn/pool/hdu_critic.pkl(.json) D 判别器（可复用到闭环）
  eval_v2/hdu_relabel_report.md     报告：H 失败率、与旧 stage 交叉表、D 距离、U 分布

用法：python relabel_hdu.py [--workers 4] [--no-u] [--real-brisque-n 300]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

DOWN = Path(__file__).resolve().parent.parent
WS = DOWN.parents[1]
sys.path.insert(0, str(WS))
from validator.hdu.features import CRITIC_DIMS, D_DIMS, FEATURE_NAMES, RENDER_DIMS, target_features  # noqa: E402
from validator.hdu.hard import HardChecker, HardThresholds, calibrate_from_real  # noqa: E402
from validator.hdu.critic import DomainCritic, batch_distance
from validator.hdu.selector import select  # noqa: E402

DATA = DOWN / "data"
POOL = DATA / "syn" / "pool"
SRC = WS / "app" / "output_images"
START = 400000


def real_feat(r):
    p = DATA / "real" / "images" / f"{r['stem']}.jpg"
    rgb = np.asarray(Image.open(p).convert("RGB"))
    x, y, w, h = r["bbox_px"]; s = rgb.shape[1] / r["src_w"]
    f = target_features(rgb, [x * s, y * s, (x + w) * s, (y + h) * s])
    return {"stem": r["stem"], "video": r["video"], **f}


def syn_feat(r):
    rgb = np.asarray(Image.open(POOL / r["image"]).convert("RGB"))
    return {"sample_id": r["sample_id"], **target_features(rgb, r["bbox_px"])}


TH = None


def _init(th):
    global TH
    TH = th


def syn_hard(args):
    r, f = args
    i = START + int(r["sample_id"][1:])
    hc = HardChecker(TH)
    fin = np.asarray(Image.open(SRC / f"session_{i}_final_rgb_0.png").convert("RGB"))
    bg = np.asarray(Image.open(SRC / f"session_{i}_bg.png").convert("RGB"))
    seg = np.asarray(Image.open(SRC / f"session_{i}_bg_seg.png").convert("RGB"))
    dep = np.asarray(Image.open(SRC / f"session_{i}_bg_depth.png").convert("L"))
    # 目标近度：dval 0=近 1=远（geometry_lss），bg_depth PNG 远=白 → 近度 = 1 − 灰度/255
    from_geom = None
    try:
        sys.path.insert(0, str(WS / "app"))
        from geometry_lss import dval_from_distance
        from_geom = 1.0 - dval_from_distance(r["distance"])
    except Exception:
        pass
    o = hc.check(syn_rgb=fin, bg_rgb=bg, box_xyxy=r["bbox_px"], feats=f, expected_px=r.get("target_px"),
                 bg_seg=seg, bg_depth=dep, target_nearness=from_geom, bg_brisque=r.get("bg_brisque"))
    return r["sample_id"], o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-u", action="store_true")
    ap.add_argument("--real-brisque-n", type=int, default=300)
    ap.add_argument("--u-weights", default="A0_s0,A0_s1,A0_s2")
    a = ap.parse_args()
    t0 = time.time()
    pm = json.loads((POOL / "manifest.json").read_text())["samples"]
    rm = json.loads((DATA / "real" / "manifest.json").read_text())["images"]

    cache = POOL / "_hdu_feat_cache.json"
    if cache.exists():
        c = json.loads(cache.read_text()); RF, SF = c["real"], c["syn"]
        print(f"[feat] cache {len(RF)} real / {len(SF)} syn", flush=True)
    else:
        with Pool(a.workers) as P:
            RF = P.map(real_feat, rm, chunksize=16); print(f"[feat] real {len(RF)} {time.time()-t0:.0f}s", flush=True)
            SF = P.map(syn_feat, pm, chunksize=8); print(f"[feat] syn {len(SF)} {time.time()-t0:.0f}s", flush=True)
        cache.write_text(json.dumps({"real": RF, "syn": SF}))

    # ---- 真实帧 BRISQUE（H6 标定）：与 V6 同一打分器 ----
    bq_p = POOL / "_hdu_real_brisque.json"
    if bq_p.exists():
        rbq = json.loads(bq_p.read_text())
    else:
        from validator.v6_quality.rgb_quality import RGBQualityChecker
        q = RGBQualityChecker()
        rng = np.random.default_rng(0)
        idx = rng.choice(len(rm), min(a.real_brisque_n, len(rm)), replace=False)
        rbq = [float(q.brisque_score(np.asarray(Image.open(DATA / "real" / "images" / f"{rm[k]['stem']}.jpg").convert("RGB"))))
               for k in idx]
        bq_p.write_text(json.dumps(rbq))
    print(f"[bq] real BRISQUE median {np.median(rbq):.1f} p95 {np.percentile(rbq,95):.1f} p99 {np.percentile(rbq,99):.1f}", flush=True)

    th = calibrate_from_real(RF, rbq, HardThresholds())
    (POOL / "hdu_thresholds.json").write_text(json.dumps(th.to_dict(), indent=1))
    print(f"[H] thresholds ar[{th.h4_ar_lo:.2f},{th.h4_ar_hi:.2f}] contrast≥{th.h5_contrast_min:.3f} brisque≤{th.h6_brisque_max:.1f}", flush=True)

    sf_by = {f["sample_id"]: f for f in SF}
    with Pool(a.workers, initializer=_init, initargs=(th,)) as P:
        H = dict(P.map(syn_hard, [(r, sf_by[r["sample_id"]]) for r in pm], chunksize=8))
    print(f"[H] done {time.time()-t0:.0f}s", flush=True)

    # ---- D：可训练判别器，袋外 p(real) ----
    critic = DomainCritic(names=list(CRITIC_DIMS))
    p_real = critic.fit_crossfit(RF, SF, real_groups=[r["video"] for r in RF])
    w = critic.density_ratio(p_real, len(RF), len(SF))
    critic.save(str(POOL / "hdu_critic.pkl"))
    gaps = critic.gap_table(RF, SF)
    print(f"[D] AUC_oof={critic.report['auc_oof']} top-imp {critic.report['importance'][:4]}", flush=True)

    # ---- U：任务检测器（真实-only A0，三 seed 集成；未见过任何合成图 → 无泄漏） ----
    U = {}
    u_cache = POOL / "_hdu_u_cache.json"
    if u_cache.exists() and not a.no_u:
        U = json.loads(u_cache.read_text()); print(f"[U] cache {len(U)}", flush=True)
    elif not a.no_u:
        from validator.hdu.utility import TaskUtility
        ws = [str(DOWN / "runs_v2" / n / "weights" / "last.pt") for n in a.u_weights.split(",")]
        tu = TaskUtility(ws)
        sc = tu.score([str(POOL / r["image"]) for r in pm], [r["bbox_px"] for r in pm])
        U = {r["sample_id"]: s for r, s in zip(pm, sc)}
        u_cache.write_text(json.dumps(U))
        print(f"[U] done {time.time()-t0:.0f}s", flush=True)

    rows = []
    for r, f, pr, wi in zip(pm, SF, p_real, w):
        h = H[r["sample_id"]]
        rows.append({"sample_id": r["sample_id"], "image": r["image"], "short_640": r["short_640"],
                     "old_stage": r["stage"], "old_passed": r["passed"], "gate_ok": r["gate_ok"],
                     "scene": r["scene"], "time_of_day": r["time_of_day"], "weather": r["weather"],
                     "h_pass": h["pass"], "h_fails": h["fails"], "h_flags": h["flags"],
                     "h_detail": {k: v for k, v in h.items() if k not in ("pass", "fails", "flags")},
                     "feat": {k: round(float(f[k]), 5) for k in FEATURE_NAMES},
                     "d_p_real": round(float(pr), 5), "d_realism": round(float(wi), 5),
                     **U.get(r["sample_id"], {})})
    (POOL / "hdu_labels.json").write_text(json.dumps({"thresholds": th.to_dict(), "critic": critic.report,
                                                       "gaps": gaps, "samples": rows}, indent=1))

    # ---------------- 报告 ----------------
    L = ["# HDU 离线重标注报告（relabel_hdu.py）", "",
         f"池 {len(rows)} · 真实 {len(RF)} · 耗时 {time.time()-t0:.0f}s", "",
         "## H 层", "", f"阈值：宽高比 ∈ [{th.h4_ar_lo:.3f}, {th.h4_ar_hi:.3f}]（真实 p1–p99）· 对比度 ≥ {th.h5_contrast_min:.3f}（真实 p1）· "
         f"背景 BRISQUE ≤ {th.h6_brisque_max:.1f}（真实 p99；真实中位 {np.median(rbq):.1f}；旧 V6 θ=45）", ""]
    nh = sum(r["h_pass"] for r in rows)
    L.append(f"过 H：**{nh}/{len(rows)}**（旧 V 全 PASS：{sum(r['old_stage']=='PASS' for r in rows)}）\n")
    fc = Counter(c for r in rows for c in r["h_fails"]); gc = Counter(c for r in rows for c in r["h_flags"])
    L += ["| 失败码（否决） | n |", "|:--|--:|"] + [f"| {k} | {v} |" for k, v in fc.most_common()] + [""]
    L += ["| 告警（不否决） | n |", "|:--|--:|"] + [f"| {k} | {v} |" for k, v in gc.most_common()] + [""]
    ct = defaultdict(lambda: [0, 0])
    for r in rows:
        ct[r["old_stage"]][0 if r["h_pass"] else 1] += 1
    L += ["旧 stage × H：", "", "| 旧 stage | 过 H | 不过 H |", "|:--|--:|--:|"] + \
         [f"| {k} | {v[0]} | {v[1]} |" for k, v in sorted(ct.items())] + [""]

    L += ["## D 层（可训练判别器 real vs syn）", "",
          f"判别特征 {CRITIC_DIMS}", "",
          f"袋外 AUC = **{critic.report['auc_oof']}**（0.5 = 不可分）；按 video 分组切折；温度 τ={critic.report.get('tau')}，ESS={critic.report.get('ess_frac')}·n", "",
          "置换重要性：" + "，".join(f"{n} {v}" for n, v in critic.report["importance"][:6]), ""]
    sel = {"pool 全体": rows, "旧 V PASS": [r for r in rows if r["old_stage"] == "PASS"],
           "过 H": [r for r in rows if r["h_pass"]]}
    nh_ = sum(r["h_pass"] for r in rows)
    if nh_ >= 600:
        for mode in (["H", "HD", "HU", "HDU"] if U else ["H", "HD"]):
            sel[f"选 600·{mode}(s0)"] = select(rows, 600, mode, seed=0)
    L += ["| 子集 | n | " + " | ".join(f"KS {d}" for d in D_DIMS) + " | KS 均 | MMD |",
          "|:--|--:|" + "--:|" * (len(D_DIMS) + 2)]
    for k, v in sel.items():
        bd = batch_distance(RF, [r["feat"] for r in v])
        L.append(f"| {k} | {len(v)} | " + " | ".join(str(bd[f'ks_{d}']) for d in D_DIMS) + f" | {bd['ks_mean']} | {bd['mmd']} |")
    L += ["", "渲染伪影维（不进判别器，反馈给生成端）：", "", "| 维 | real p10/50/90 | syn p10/50/90 |", "|:--|:--|:--|"]
    for d in RENDER_DIMS:
        L.append(f"| {d} | {np.percentile([r[d] for r in RF], [10,50,90]).round(2).tolist()} | {np.percentile([r[d] for r in SF], [10,50,90]).round(2).tolist()} |")
    L += ["", "分档缺口（real − syn 占比，|gap|≥0.10）：", "", "| 维 | 档 | 区间 | real | syn | gap |", "|:--|--:|:--|--:|--:|--:|"]
    L += [f"| {g['dim']} | {g['bin']} | [{g['lo']}, {g['hi']}) | {g['real']} | {g['syn']} | {g['gap']:+} |" for g in gaps if abs(g["gap"]) >= .10]
    L += ["", "realism 与旧 stage：", "", "| 旧 stage | n | realism 中位 | p_real 中位 |", "|:--|--:|--:|--:|"]
    for k in sorted(ct):
        v = [r for r in rows if r["old_stage"] == k]
        L.append(f"| {k} | {len(v)} | {np.median([r['d_realism'] for r in v]):.3f} | {np.median([r['d_p_real'] for r in v]):.3f} |")
    if U:
        L += ["", "## U 层（A0 任务检测器三 seed 集成）", "", "| 旧 stage | n | u_conf 中位 | A0 漏检率(conf<.25) |", "|:--|--:|--:|--:|"]
        for k in sorted(ct):
            v = [r for r in rows if r["old_stage"] == k]
            L.append(f"| {k} | {len(v)} | {np.median([r['u_conf'] for r in v]):.3f} | {np.mean([r['u_conf'] < .25 for r in v]):.3f} |")
        hp = [r for r in rows if r["h_pass"]]
        L.append(f"\n过 H 样本：u_conf 中位 {np.median([r['u_conf'] for r in hp]):.3f}，"
                 f"realism-u_hard Spearman ρ = {spearman([r['d_realism'] for r in hp], [r['u_hard'] for r in hp]):.3f}")
    (DOWN / "eval_v2" / "hdu_relabel_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


if __name__ == "__main__":
    raise SystemExit(main())
