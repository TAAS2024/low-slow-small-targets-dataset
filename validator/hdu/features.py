"""目标中心特征：真实帧与合成帧用**同一函数**、只依赖 (图像, bbox) 计算，保证 D 层可比。

所有尺度量归一到「长边 = 640」的坐标系（与下游 imgsz=640 一致）。
对比度口径沿用 14 号 §3：|mean(框内) − mean(外扩 k 倍环)| / (std(环) + 1)，灰度，k=1。
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "short_640",      # 目标短边（640 尺度）
    "log_ar",         # log(宽/高)：视角（平视扁平剪影 vs 俯视产品照）
    "contrast",       # 局部对比度（均值差，14 号 §3 口径）
    "rms_contrast",   # 结构对比度 sqrt(mean((框内−环均值)^2))/(环std+1)：浅灰目标在同亮度背景上均值差≈0 但可见
    "polarity",       # (框内均值 − 环均值)/255：暗目标为负
    "cx", "cy",       # 画面位置（归一化中心）
    "img_mean",       # 全图亮度 /255
    "img_std",        # 全图亮度标准差 /255
    "ring_std",       # 背景局部纹理（环 std /255）
    "sharp",          # 框内 Laplacian 方差 / (环 Laplacian 方差 + 1)，log
    "edge_ratio",     # 框边界带梯度 / 环梯度，log
    "sat_ring",       # 环区域饱和度均值（色调：雾、夜、晴）
]
D_DIMS = ["short_640", "log_ar", "contrast", "cx", "cy", "img_mean"]   # 14 号 §5.2 的 6 维（背景类别以 img_mean/ring_std 代）
# 选择型判别器只用「能靠挑样本改变」的维度；sharp/edge_ratio 是渲染管线系统性伪影（合成目标普遍更锐），
# 池里没有足够的「钝」样本可挑 → 放进判别器只会让 AUC→1、权重退化。它们进 render_gap 报告，反馈给生成端。
CRITIC_DIMS = D_DIMS + ["ring_std", "sat_ring", "polarity"]
RENDER_DIMS = ["sharp", "edge_ratio"]


def _gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _lap(g: np.ndarray) -> np.ndarray:
    out = np.zeros_like(g)
    out[1:-1, 1:-1] = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    return out


def _grad(g: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.hypot(gx, gy)


def target_features(rgb: np.ndarray, box_xyxy, k: float = 1.0) -> dict:
    """rgb: HxWx3 uint8；box_xyxy: 像素坐标 [x0,y0,x1,y1]。返回 FEATURE_NAMES 全部字段。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(W), x1), min(float(H), y1)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    g = _gray(rgb.astype(np.float32))
    X0, Y0 = int(max(0, x0 - k * w)), int(max(0, y0 - k * h))
    X1, Y1 = int(min(W, x1 + k * w)), int(min(H, y1 + k * h))
    big = g[Y0:Y1, X0:X1]
    m = np.ones_like(big, bool)
    bx0, by0, bx1, by1 = int(x0) - X0, int(y0) - Y0, int(np.ceil(x1)) - X0, int(np.ceil(y1)) - Y0
    m[by0:by1, bx0:bx1] = False
    box = big[~m]
    ring = big[m] if m.any() else big.ravel()
    lap = _lap(big); grd = _grad(big)
    band = np.zeros_like(m)
    t = max(1, int(round(min(w, h) * 0.15)))
    band[max(0, by0 - t):by1 + t, max(0, bx0 - t):bx1 + t] = True
    band[by0 + t:max(by0 + t, by1 - t), bx0 + t:max(bx0 + t, bx1 - t)] = False
    # 饱和度
    crop = rgb[Y0:Y1, X0:X1].astype(np.float32)
    mx, mn = crop.max(-1), crop.min(-1)
    sat = (mx - mn) / (mx + 1.0)
    s640 = 640.0 / max(W, H)
    return {
        "short_640": min(w, h) * s640,
        "log_ar": float(np.log(w / h)),
        "contrast": float(abs(box.mean() - ring.mean()) / (ring.std() + 1.0)),
        "rms_contrast": float(np.sqrt(np.mean((box - ring.mean()) ** 2)) / (ring.std() + 1.0)),
        "polarity": float((box.mean() - ring.mean()) / 255.0),
        "cx": (x0 + x1) / 2 / W,
        "cy": (y0 + y1) / 2 / H,
        "img_mean": float(g.mean() / 255.0),
        "img_std": float(g.std() / 255.0),
        "ring_std": float(ring.std() / 255.0),
        "sharp": float(np.log((lap[~m].var() + 1.0) / (lap[m].var() + 1.0))) if m.any() else 0.0,
        "edge_ratio": float(np.log((grd[band].mean() + 1.0) / (grd[m & ~band].mean() + 1.0))) if (m & ~band).any() else 0.0,
        "sat_ring": float(sat[m].mean()) if m.any() else float(sat.mean()),
    }


def to_matrix(rows: list[dict], names=FEATURE_NAMES) -> np.ndarray:
    return np.array([[r[n] for n in names] for r in rows], dtype=np.float64)
