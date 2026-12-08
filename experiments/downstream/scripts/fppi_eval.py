#!/usr/bin/env python3
"""反无人机口径的下游评测：mAP50 / mAP50-95 / AP_S / R@FPPI=0.1 / 每帧误报数。

为什么不能直接用 ultralytics 的 mAP
-----------------------------------
1. `model.val()` 只给整体 mAP，不给 **AP_S**（COCO 的 area<32² 档）。
2. 反无人机真实部署看的是 **每帧误报率**，不是 mAP。R@FPPI=0.1 与
   「recall=0.8 时每帧误报几个」才是能写进论文的部署口径。
3. 跨库测试集没有统一 dataloader，需要自己算 GT 匹配。

面积口径
--------
目标尺寸按**送入网络的 imgsz 尺度**计算（归一化坐标 × imgsz），S 档定义为
`sqrt(area) < 32 px`，与 COCO 的 32² 一致。论文里必须写清是 imgsz 尺度，
不是原始 1920 尺度，否则读者会以为目标很大。

用法
----
  python fppi_eval.py --weights ../runs/A2_s0/weights/best.pt \
      --test-dir ../data/test/antiuav_rgbt_test --tag A2_s0_antiuav
  python fppi_eval.py --weights ... --test-dir ... --out ../eval/A2_s0_dronemmset.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SMALL_SIDE = 32.0


def load_gt(label_dir: Path, stems: list[str]) -> dict[str, np.ndarray]:
    gt = {}
    for s in stems:
        p = label_dir / f"{s}.txt"
        if not p.exists() or not p.stat().st_size:
            gt[s] = np.zeros((0, 4), dtype=np.float32)
            continue
        rows = []
        for line in p.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[1:5])
            rows.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        gt[s] = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)
    return gt


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def greedy_match(gt: np.ndarray, dt: np.ndarray, thr: float = 0.5):
    """dt 已按 conf 降序。返回 (tp_mask, n_fn)。"""
    n_gt = len(gt)
    if not len(dt):
        return np.zeros(0, dtype=bool), n_gt
    iou = iou_matrix(dt, gt)
    used = np.zeros(n_gt, dtype=bool)
    tp = np.zeros(len(dt), dtype=bool)
    for i in range(len(dt)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= thr and not used[j]:
            used[j] = True
            tp[i] = True
    return tp, int(n_gt - used.sum())


def pr_curve(gt, preds, thr=0.5):
    """返回按 conf 降序的 (tp_cum, fp_cum, conf, n_gt_total)。"""
    n_gt = sum(len(v) for v in gt.values())
    all_tp, all_conf = [], []
    for s, g in gt.items():
        dt = preds.get(s)
        if dt is None or not len(dt):
            continue
        order = np.argsort(-dt[:, 4])
        dt = dt[order]
        tp, _ = greedy_match(g, dt[:, :4], thr)
        # 补齐长度（无匹配的 dt 全记 FP）
        full = np.zeros(len(dt), dtype=bool)
        full[: len(tp)] = tp[: len(dt)]
        all_tp.append(full)
        all_conf.append(dt[:, 4])
    if not all_tp:
        return np.zeros(0), np.zeros(0), np.zeros(0), n_gt
    tp = np.concatenate(all_tp)
    conf = np.concatenate(all_conf)
    o = np.argsort(-conf)
    tp, conf = tp[o], conf[o]
    fp = ~tp
    return np.cumsum(tp), np.cumsum(fp), conf, n_gt


def ap_from_curve(tp_cum, fp_cum, n_gt):
    if n_gt == 0 or not len(tp_cum):
        return 0.0
    rec = tp_cum / n_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    # 单调化
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    idx = np.where(np.diff(rec) > 0)[0]
    if not len(idx):
        return float(prec[0])
    return float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))


def recall_at_fppi(tp_cum, fp_cum, n_images, n_gt, target_fppi):
    if n_gt == 0 or n_images == 0 or not len(tp_cum):
        return 0.0
    fppi = fp_cum / n_images
    ok = np.where(fppi <= target_fppi)[0]
    if not len(ok):
        return 0.0
    return float(tp_cum[ok[-1]] / n_gt)


def fp_per_image_at_recall(tp_cum, fp_cum, n_images, n_gt, target_recall):
    if n_gt == 0 or n_images == 0 or not len(tp_cum):
        return float("nan")
    rec = tp_cum / n_gt
    ok = np.where(rec >= target_recall)[0]
    if not len(ok):
        return float("nan")
    return float(fp_cum[ok[0]] / n_images)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="低阈值喂 PR 曲线")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from ultralytics import YOLO

    tdir = Path(a.test_dir).resolve()
    img_dir = tdir / "images"
    lbl_dir = tdir / "labels"
    if not img_dir.exists():
        print(f"[FATAL] 没有 {img_dir}", file=sys.stderr)
        return 1

    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    stems = [p.stem for p in files]
    gt = load_gt(lbl_dir, stems)
    n_img = len(stems)
    print(f"[eval] {tdir.name}: {n_img} 张, GT {sum(len(v) for v in gt.values())} 框")

    model = YOLO(a.weights)
    preds: dict[str, np.ndarray] = {}
    for i in range(0, n_img, a.batch):
        chunk = files[i:i + a.batch]
        res = model.predict([str(p) for p in chunk], imgsz=a.imgsz,
                            conf=a.conf, iou=0.7, verbose=False,
                            max_det=300, device=0)
        for p, r in zip(chunk, res):
            b = r.boxes
            if b is None or not len(b):
                preds[p.stem] = np.zeros((0, 5), dtype=np.float32)
                continue
            bb = np.concatenate([
                b.xyxyn.cpu().numpy().astype(np.float32),
                b.conf.cpu().numpy().astype(np.float32)[:, None],
            ], axis=1)
            preds[p.stem] = bb
        if (i // a.batch + 1) % 5 == 0:
            print(f"  {i + len(chunk)}/{n_img}", flush=True)

    # ── 全量口径 ──
    tp_c, fp_c, conf, n_gt = pr_curve(gt, preds, thr=0.5)
    out = {
        "tag": a.tag or tdir.name,
        "weights": str(a.weights),
        "n_images": n_img,
        "n_gt": int(n_gt),
        "mAP50": round(ap_from_curve(tp_c, fp_c, n_gt), 4),
        "R@FPPI=0.1": round(recall_at_fppi(tp_c, fp_c, n_img, n_gt, 0.1), 4),
        "R@FPPI=0.01": round(recall_at_fppi(tp_c, fp_c, n_img, n_gt, 0.01), 4),
        "FP/img@recall=0.8": round(fp_per_image_at_recall(tp_c, fp_c, n_img, n_gt, 0.8), 4),
    }

    # ── 小目标档：只看短边 < 32 px（imgsz 尺度）的 GT ──
    gt_s = {}
    for s, g in gt.items():
        if not len(g):
            gt_s[s] = g
            continue
        side = np.minimum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]) * a.imgsz
        gt_s[s] = g[side < SMALL_SIDE]
    n_gt_s = sum(len(v) for v in gt_s.values())
    tp_s, fp_s, _, _ = pr_curve(gt_s, preds, thr=0.5)
    out["n_gt_small"] = int(n_gt_s)
    out["AP_S(proxy)"] = round(ap_from_curve(tp_s, fp_s, n_gt_s), 4)
    out["R@FPPI=0.1_small"] = round(recall_at_fppi(tp_s, fp_s, n_img, n_gt_s, 0.1), 4)

    # ── mAP50-95：多阈值平均 ──
    aps = []
    for t in np.arange(0.5, 1.0, 0.05):
        tc, fc, _, ng = pr_curve(gt, preds, thr=float(t))
        aps.append(ap_from_curve(tc, fc, ng))
    out["mAP50-95"] = round(float(np.mean(aps)), 4)

    # ── 逐图明细（配对 bootstrap 需要）──
    per_img = {}
    for s in stems:
        g, dt = gt[s], preds.get(s, np.zeros((0, 5), np.float32))
        if len(dt):
            o = np.argsort(-dt[:, 4])
            dt = dt[o]
            tp, n_fn = greedy_match(g, dt[:, :4], 0.5)
            tp_n = int(tp.sum())
            fp_n = int(len(dt) - tp_n)
        else:
            tp_n, fp_n, n_fn = 0, 0, len(g)
        per_img[s] = {"tp": tp_n, "fp": fp_n, "fn": n_fn, "n_gt": len(g)}
    out["per_image"] = per_img

    print(json.dumps({k: v for k, v in out.items() if k != "per_image"}, indent=2))
    dest = Path(a.out) if a.out else (
        Path(__file__).resolve().parent.parent / "eval" / f"{out['tag']}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"[OK] -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
