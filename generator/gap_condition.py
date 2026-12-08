"""gap_condition.py — G 层：把 D 层诊断出的 real–syn 差距反馈成「生成条件」，而不是拿来筛样（12-05）

动机（16 号 §3.4）：筛选/加权只能在池里挑，池里没有的（宽扁侧视、暗场、低锐度、画面中部）
挑不出来 → 两套校验器都零增益。G 层把差距翻译成两类**可执行条件**：

  G-geom   （渲染前）目标几何从真实联合分布抽样：(cx, cy, log_ar)，
             宽高比通过对 drone_rgba 做各向异性缩放实现（近似低仰角侧视剪影）
  G-sensor （渲染后）成像链模型：去饱和 → 色调（gamma+增益）→ 目标-背景极性 → 光学模糊 → 噪声 → JPEG
             每张图的目标统计量取自一帧随机真实参考帧（逐样本配对，不是全局均值）→ 保留真实的多峰性

参数由 critic 闭环标定（calibrate_sensor.py）：最小化 D 判别器袋外 AUC，
这是「校验器→生成端」的反馈，而不是「校验器→丢样本」。
"""
from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_SENSOR = {
    "sat_follow": 1.0,      # 饱和度向参考帧靠拢的程度（0=不动，1=完全匹配）
    "tone_follow": 1.0,     # 亮度均值/对比度向参考帧靠拢的程度
    "pol_follow": 0.7,      # 目标极性向参考帧靠拢的程度
    "blur_sigma": (0.6, 1.6),   # 640 尺度下的高斯模糊 σ 范围
    "noise_sigma": (0.004, 0.02),
    "jpeg_q": (55, 85),
    "gamma_clip": (0.35, 5.0),
}


def _gray(x: np.ndarray) -> np.ndarray:
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _sat(x: np.ndarray) -> np.ndarray:
    mx, mn = x.max(-1), x.min(-1)
    return (mx - mn) / (mx + 1e-3)


class RealRef:
    """真实训练帧的目标级统计（来自 HDU 特征缓存），供逐样本抽参考。"""

    def __init__(self, feat_cache: str | Path, seed: int = 0):
        self.rows = json.loads(Path(feat_cache).read_text())["real"]
        self.rng = random.Random(seed)

    def draw(self) -> dict:
        return self.rng.choice(self.rows)


# ─────────────────────────── G-geom ───────────────────────────
def geom_condition(ref: dict, rng: random.Random, jitter: float = 0.04) -> dict:
    """真实帧的 (cx, cy, log_ar) + 小抖动 → 渲染条件。"""
    cx = float(np.clip(ref["cx"] + rng.uniform(-jitter, jitter), 0.06, 0.94))
    cy = float(np.clip(ref["cy"] + rng.uniform(-jitter, jitter), 0.06, 0.90))
    return {"nu": cx, "nv": cy, "log_ar": float(np.clip(ref["log_ar"], -0.4, 1.6))}


def warp_rgba_aspect(rgba: Image.Image, log_ar_target: float, max_squash: float = 3.0) -> Image.Image:
    """把 drone_rgba 的前景外接框各向异性缩放到目标宽高比（只压高度或只压宽度，不放大像素）。"""
    a = np.array(rgba)[..., 3]
    ys, xs = np.where(a > 64)
    if len(xs) == 0:
        return rgba
    crop = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    cur = math.log(w / h)
    f = math.exp(float(np.clip(log_ar_target - cur, -math.log(max_squash), math.log(max_squash))))
    nw, nh = (w, max(1, round(h / f))) if f >= 1 else (max(1, round(w * f)), h)
    return crop.resize((nw, nh), Image.LANCZOS)


# ─────────────────────────── G-sensor ───────────────────────────
def sensor_model(img: np.ndarray, box_xyxy, ref: dict, rng: random.Random,
                 p: dict | None = None, mask: np.ndarray | None = None) -> np.ndarray:
    """img: HxWx3 uint8 → uint8。box 用于目标极性调节（mask 若给则按 alpha 软混合）。"""
    p = {**DEFAULT_SENSOR, **(p or {})}
    x = img.astype(np.float32) / 255.0
    H, W = x.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
    bw, bh = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = max(0, x0 - bw), max(0, y0 - bh), min(W, x1 + bw), min(H, y1 + bh)

    # 1) 去饱和：环区饱和度向参考靠拢
    ring = np.ones((Y1 - Y0, X1 - X0), bool); ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    s_cur = float(_sat(x[Y0:Y1, X0:X1])[ring].mean()) if ring.any() else float(_sat(x).mean())
    s_tgt = float(ref["sat_ring"])
    k = 1.0 + p["sat_follow"] * (np.clip(s_tgt / max(s_cur, 1e-3), 0.0, 1.5) - 1.0)
    g = _gray(x)[..., None]
    x = np.clip(g + k * (x - g), 0, 1)

    # 2) 色调：gamma 匹配全图亮度均值，再以增益匹配全图亮度标准差
    gm = float(_gray(x).mean())
    m_tgt = float(np.clip(ref["img_mean"], 0.01, 0.95))
    m_tgt = gm + p["tone_follow"] * (m_tgt - gm)
    gam = float(np.clip(math.log(max(m_tgt, 1e-3)) / math.log(max(gm, 1e-3)), *p["gamma_clip"]))
    x = np.clip(x, 1e-4, 1) ** gam
    gg = _gray(x); m2, sd2 = float(gg.mean()), float(gg.std()) + 1e-4
    sd_tgt = sd2 + p["tone_follow"] * (float(ref["img_std"]) - sd2)
    x = np.clip(m2 + (x - m2) * float(np.clip(sd_tgt / sd2, 0.25, 1.6)), 0, 1)

    # 3) 目标极性：(框内均值 − 环均值) 向参考帧靠拢（真实暗场目标常为亮点、白天常为暗剪影）
    gg = _gray(x)
    box_m = float(gg[y0:y1, x0:x1].mean())
    ring_m = float(gg[Y0:Y1, X0:X1][ring].mean()) if ring.any() else box_m
    delta = p["pol_follow"] * ((ring_m + float(ref["polarity"])) - box_m)
    if mask is not None:
        wmask = (mask.astype(np.float32) / 255.0)[..., None]
    else:
        wmask = np.zeros((H, W, 1), np.float32); wmask[y0:y1, x0:x1] = 1.0
    x = np.clip(x + delta * wmask, 0, 1)

    # 4) 光学模糊（σ 以 640 长边计，换算到原分辨率）
    out = Image.fromarray((x * 255).astype(np.uint8))
    sig = rng.uniform(*p["blur_sigma"]) * max(W, H) / 640.0
    if sig > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(sig))
    # 5) 传感器噪声（亮度相关 + 固定底噪）
    y = np.asarray(out).astype(np.float32) / 255.0
    ns = rng.uniform(*p["noise_sigma"])
    nprng = np.random.default_rng(rng.randrange(1 << 30))
    y = np.clip(y + nprng.normal(0, 1, y.shape[:2])[..., None] * ns * (0.5 + np.sqrt(y)), 0, 1)
    # 6) JPEG 压缩
    buf = io.BytesIO()
    Image.fromarray((y * 255).astype(np.uint8)).save(buf, "JPEG", quality=rng.randint(*p["jpeg_q"]))
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
