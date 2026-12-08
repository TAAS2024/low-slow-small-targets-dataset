#!/usr/bin/env python3
"""eval_v2.py — 下游评测 + 按视频聚类的配对 bootstrap（2026-12-03）
=====================================================================
为什么不用 fppi_eval.py + compare_stats.py 做显著性
--------------------------------------------------
1. compare_stats 比较的是 conf=0.001 下逐图 FN 数：阈值这么低时几乎每个 GT 都被某个
   低分框命中，FN≈0，差异被压没；
2. 它按**单帧**做 bootstrap，而测试帧来自 91 段视频、同段内高度相关 → CI 过窄（伪显著）。

本脚本：
  eval   : 对测试集推理一次（conf≥0.001），逐检测框记录 (score, is_tp, video)，存 npz
  compare: 对两个 npz 做**按视频重采样的配对 bootstrap**（同一组视频同时喂给两臂），
           统计 ΔAP50 与 ΔRecall@conf0.25 的 95% CI。CI 跨 0 → "no measurable difference"。

用法
----
  python eval_v2.py eval --weights ../runs_v2/A2_s0/weights/best.pt --tag A2_s0
  python eval_v2.py compare --a A2_s0 --b A2nf_s0
  python eval_v2.py table                       # 汇总 eval_v2/*.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DOWN = Path(__file__).resolve().parent.parent
import os as _os
# [12-05] 跨域测试集开关：EVAL_TEST=dut_test EVAL_OUT=eval_dut（默认不变 = AntiUAV 91 clip）
TEST = DOWN / "data" / "test" / _os.environ.get("EVAL_TEST", "antiuav_rgbt_test")
OUT = DOWN / _os.environ.get("EVAL_OUT", "eval_v2")
N_BOOT, SEED, OP_CONF = 2000, 0, 0.25


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def cmd_eval(a) -> int:
    from ultralytics import YOLO
    man = json.loads((TEST / "manifest.json").read_text())["images"]
    stems = [r["stem"] for r in man if (TEST / "images" / f"{r['stem']}.jpg").exists()]
    vid = {r["stem"]: r["video"] for r in man}
    if a.limit:
        stems = stems[:a.limit]
    m = YOLO(a.weights)
    scores, tps, vids, gt_v = [], [], [], []
    det_img, gt_img, gt_s640, det_gt, det_s640 = [], [], [], [], []   # [12-03 分档评测] 检测框→图索引；GT→图索引/短边@640
    for i in range(0, len(stems), a.batch):
        chunk = stems[i:i + a.batch]
        res = m.predict([str(TEST / "images" / f"{s}.jpg") for s in chunk], imgsz=a.imgsz,
                        conf=0.001, iou=0.6, max_det=100, verbose=False, half=True)
        for s, r in zip(chunk, res):
            H, W = r.orig_shape
            g = np.loadtxt(TEST / "labels" / f"{s}.txt", ndmin=2)
            gx = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H,
                           (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H], 1)
            gt_v.extend([vid[s]] * len(gx))
            ii = i + chunk.index(s)
            gt_img.extend([ii] * len(gx))
            sc = 640.0 / max(H, W)
            gt_s640.extend((np.minimum(gx[:, 2] - gx[:, 0], gx[:, 3] - gx[:, 1]) * sc).tolist())
            d = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
            o = np.argsort(-c); d, c = d[o], c[o]
            used = np.zeros(len(gx), bool); tp = np.zeros(len(d), bool); mg = -np.ones(len(d), np.int64)
            g0 = len(gt_s640) - len(gx)
            if len(d) and len(gx):
                M = iou(d, gx)
                for k in range(len(d)):
                    j = int(np.argmax(np.where(used, -1, M[k])))
                    if not used[j] and M[k, j] >= 0.5:
                        used[j] = True; tp[k] = True; mg[k] = g0 + j
            scores.extend(c.tolist()); tps.extend(tp.tolist()); vids.extend([vid[s]] * len(d))
            det_img.extend([ii] * len(d)); det_gt.extend(mg.tolist())
            det_s640.extend((np.minimum(d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]) * sc).tolist())
        print(f"\r[eval] {min(i + a.batch, len(stems))}/{len(stems)}", end="", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{a.tag}.npz", score=np.array(scores, np.float32),
                        tp=np.array(tps, bool), vid=np.array(vids), gt_vid=np.array(gt_v),
                        n_img=len(stems), det_img=np.array(det_img, np.int32),
                        gt_img=np.array(gt_img, np.int32), gt_s640=np.array(gt_s640, np.float32),
                        det_gt=np.array(det_gt, np.int64), det_s640=np.array(det_s640, np.float32))
    r = summarize(np.array(scores), np.array(tps), len(gt_v))
    print(f"\n[eval] {a.tag}: {r}")
    return 0


def ap50(score, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-score); t = tp[o]
    ctp = np.cumsum(t); cfp = np.cumsum(~t)
    if len(t) == 0:
        return 0.0
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1)
    env = np.maximum.accumulate(prec[::-1])[::-1]   # 单调包络：recall≥r 处的最大精度
    x = np.linspace(0, 1, 101)                      # COCO 101 点
    idx = np.searchsorted(rec, x, side="left")
    p = np.where(idx < len(rec), env[np.minimum(idx, len(rec) - 1)], 0.0)
    return float(p.mean())


def summarize(score, tp, n_gt):
    m = score >= OP_CONF
    return {"AP50": round(ap50(score, tp, n_gt), 4),
            "R@0.25": round(float(tp[m].sum()) / max(n_gt, 1), 4),
            "P@0.25": round(float(tp[m].sum()) / max(int(m.sum()), 1), 4), "n_gt": int(n_gt)}


def load(tag):
    z = np.load(OUT / f"{tag}.npz")
    return z["score"], z["tp"], z["vid"], z["gt_vid"]


def by_video(tag):
    s, t, v, gv = load(tag)
    D = defaultdict(lambda: [[], [], 0])
    for a_, b_, c_ in zip(s, t, v):
        D[c_][0].append(a_); D[c_][1].append(b_)
    for c_ in gv:
        D[c_][2] += 1
    return {k: (np.array(x[0], np.float32), np.array(x[1], bool), x[2]) for k, x in D.items()}


def metrics_on(vd, keys):
    s = np.concatenate([vd[k][0] for k in keys]) if keys else np.zeros(0)
    t = np.concatenate([vd[k][1] for k in keys]) if keys else np.zeros(0, bool)
    n = sum(vd[k][2] for k in keys)
    return summarize(s, t, n)


def compare(ta, tb):
    A, B = by_video(ta), by_video(tb)
    vids = sorted(set(A) & set(B))
    base_a, base_b = metrics_on(A, vids), metrics_on(B, vids)
    rng = np.random.default_rng(SEED)
    d_ap, d_r = [], []
    for _ in range(N_BOOT):
        ks = [vids[i] for i in rng.integers(0, len(vids), len(vids))]
        ma, mb = metrics_on(A, ks), metrics_on(B, ks)
        d_ap.append(ma["AP50"] - mb["AP50"]); d_r.append(ma["R@0.25"] - mb["R@0.25"])

    def ci(x, point):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return {"delta": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "verdict": "improves" if lo > 0 else "degrades" if hi < 0 else "no measurable difference"}
    return {"pair": f"{ta} vs {tb}", "n_videos": len(vids), ta: base_a, tb: base_b,
            "AP50": ci(d_ap, base_a["AP50"] - base_b["AP50"]),
            "R@0.25": ci(d_r, base_a["R@0.25"] - base_b["R@0.25"]),
            "note": "按视频聚类配对 bootstrap，N=%d；CI 跨 0 只能写 no measurable difference" % N_BOOT}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval"); e.add_argument("--weights", required=True); e.add_argument("--tag", required=True)
    e.add_argument("--imgsz", type=int, default=640); e.add_argument("--batch", type=int, default=32)
    e.add_argument("--limit", type=int, default=0, help="只评前 N 张（冒烟用）")
    c = sub.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    sub.add_parser("table")
    a = ap.parse_args()
    if a.cmd == "eval":
        return cmd_eval(a)
    if a.cmd == "compare":
        r = compare(a.a, a.b)
        print(json.dumps(r, indent=1, ensure_ascii=False))
        (OUT / f"cmp_{a.a}__{a.b}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        return 0
    for f in sorted(OUT.glob("*.npz")):
        s, t, v, gv = load(f.stem)
        print(f.stem, summarize(s, t, len(gv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
