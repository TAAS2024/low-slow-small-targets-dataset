"""
geometry_lss.py — LSS 生成器的成像几何单一口径
================================================
这一支不 import torch / cv2，可以被任何脚本（生成器、下游实验、敏感性扫描、
单元测试）直接复用，避免「尺度定律」在多个文件里各写一份而漂移。

尺度定律（论文 Eq. (3)）：

    s_px = f_px · L / d ,        f_px = f_mm / p_mm

f_px 是以像素计的焦距，L 是目标物理特征尺寸，d 是观测斜距。把相机常数与
目标常数并成一个标定常数 κ = f_px · L [px·m]，得

    s_px = κ / d

κ 的量纲反推（论文方法章的表）：κ=3600 只与「长焦地面观测站 f_px≈1.28e4 px
＋ L≈0.28 m 级消费级无人机」相容；对 1/2.3″ 消费级相机（f_px≈3.0e3）反推
L≈1.2 m，与真实无人机不符。所以论文必须声明成像配置，否则 κ 不可复算。

κ 本身是标定值不是理论值：源数据集（AntiUAV）只有 bbox、没有距离遥测，
κ 由真实 bbox 尺寸分位匹配得到（experiments/downstream/scripts/fit_size_plan.py
做的正是这个反解，存在「距离序列是 κ 的派生物」的循环性，论文里要讲明）。
敏感性由环境变量 CDFF_KAPPA 扫描。

两条历史路径已收口到 geometry_from_distance()：
  1. 轨迹路径 s = 3600/d 与 Web 快速重定位 s = 192·drone_scale 只在
     d ≈ 72.4 m 单点吻合；
  2. 深度通道 dval = clip(d/200, .15, .7) 的单调域只到 140 m，而尺寸通道
     的单调域到 300 m。d > 140 m 时 dval 恒 0.7 而 size 仍在下降，双通道
     在最需要它的远距离区间脱耦，会产出「越远越大/越远深度不变」这类
     物理不可能的样本。
"""

import os

import numpy as np


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


# ── 可标定 / 可配置 ────────────────────────────────────────
KAPPA = _env_float("CDFF_KAPPA", 3600.0)   # px·m，标定常数（敏感性见论文表）
DEPTH_MAP = os.environ.get("CDFF_DEPTH_MAP", "disparity").lower()

# ── 物理可视域边界（不是数据增强超参）────────────────────
SIZE_MIN_PX, SIZE_MAX_PX = 12, 96
DIST_NEAR_M = KAPPA / SIZE_MAX_PX          # κ=3600 时 37.5 m：再近则溢出 96 px
DIST_FAR_M = KAPPA / SIZE_MIN_PX           # κ=3600 时 300 m：再远则不足 12 px

# ── 深度条件图的归一化区间 ────────────────────────────────
DEPTH_MIN, DEPTH_MAX = 0.15, 0.7
DEPTH_REF_M = 200.0                        # 旧线性映射的参考距离，仅 legacy 用


def dval_from_distance(distance_m: float) -> float:
    """距离 → 深度条件值，与 size_px_from_distance 在同一距离域上严格同单调。

    disparity（默认）：深度按 1/d 刻度落位（视差刻度），与 s = κ/d 共用同一
        自变量；两者在 [DIST_NEAR_M, DIST_FAR_M] 上同时满量程、在域外同时
        饱和，因此不存在两通道脱耦的区间。
    linear（legacy）：历史上的 clip(d/200, .15, .7)，单调域仅 [30, 140] m。
        论文 §4 的归档产物由这一支生成，保留以便复跑；新跑一律用 disparity。
    """
    d = max(float(distance_m), 1e-6)
    if DEPTH_MAP == "linear":
        return float(np.clip(d / DEPTH_REF_M, DEPTH_MIN, DEPTH_MAX))
    inv_near, inv_far = 1.0 / DIST_NEAR_M, 1.0 / DIST_FAR_M
    t = (1.0 / d - inv_far) / (inv_near - inv_far)
    return float(np.clip(DEPTH_MIN + t * (DEPTH_MAX - DEPTH_MIN),
                         DEPTH_MIN, DEPTH_MAX))


def size_px_from_distance(distance_m: float) -> int:
    """距离 → 目标特征像素尺寸（尺度定律 s = κ/d 加物理可视域截断）。"""
    d = max(float(distance_m), 1e-6)
    return int(np.clip(KAPPA / d, SIZE_MIN_PX, SIZE_MAX_PX))


def distance_from_size_px(size_px: float) -> float:
    """size → 距离，size_px_from_distance 的逆，供前端比例尺反算。"""
    return KAPPA / float(np.clip(size_px, SIZE_MIN_PX, SIZE_MAX_PX))


def geometry_from_distance(distance_m: float) -> dict:
    """唯一几何入口：距离 → (size, dval)。所有生成路径都必须走这里。"""
    d = float(distance_m)
    if not np.isfinite(d) or d <= 0:
        raise ValueError(f"distance must be a positive finite number, got {distance_m!r}")
    s = KAPPA / d
    return {"distance": d,
            "size": size_px_from_distance(d),
            "dval": dval_from_distance(d),
            "inside_visibility": bool(SIZE_MIN_PX <= s <= SIZE_MAX_PX)}


def describe_validity(ks=None) -> str:
    """打印可视域边界，便于论文/README 引用同一组数。"""
    rows = ["kappa   d_near(m)   d_far(m)"]
    for k in (ks or [KAPPA]):
        rows.append(f"{k:>6.0f}   {k / SIZE_MAX_PX:>8.1f}   {k / SIZE_MIN_PX:>8.1f}")
    return "\n".join(rows)


if __name__ == "__main__":
    print(describe_validity([1800, 2700, 3600, 5400]))
    print()
    print(f"{'d(m)':>6} {'size_px':>8} {'dval(disp)':>11}")
    for d in (25, 37.5, 60, 100, 140, 160, 200, 300, 400):
        g = geometry_from_distance(d)
        print(f"{d:>6.1f} {g['size']:>8} {g['dval']:>11.4f}")
