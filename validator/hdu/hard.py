"""H 层 — 逐样本硬判据（否决）。原则：只杀「标签错 / 物理不可能 / 明显伪影」；「难」不是错。

H1  标签正确：贴入足迹（|合成 − 背景| > τ 的连通区）与标注框 IoU ≥ 0.8，框外泄漏 ≤ 5%
H2  目标身份：沿用 V4（rembg + CLIP，渲染前已执行；池内样本均已过 V4）→ 此处只透传
H3  伪影：目标被图像边界截断、足迹外差异（接缝/全局色偏）→ 否决；足迹多连通 → 仅告警（桨叶天然分离）
H4  几何：① E_scale（声明尺寸 vs 实测，沿用 V7 size）② 宽高比 ∈ 真实 [p1, p99] → 仅告警
         ③ 深度序：落点背景比目标更近且压在实体类上 → 仅告警（Midas 相对深度与 dval 绝对刻度不可直接比）
H5  可见性下限：RMS 结构对比度 ≥ 真实 p1（均值差口径会误杀浅灰目标，12-04 目检）（替代 V9 的否决职能；只杀物理不可见）
H6  背景损坏：背景 BRISQUE ≤ 真实帧 p99（V6 降级，阈值改用真实分布）

所有阈值写在 HardThresholds，由 calibrate_from_real() 用真实训练帧标定，结果落盘可复现。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# condition_generator_v7.SEG_COLORS：2 建筑 3 植被 4 地面 6 道路 → 「实体」类
SOLID_COLORS = [(128, 128, 128), (34, 139, 34), (210, 180, 140), (112, 128, 144)]


@dataclass
class HardThresholds:
    diff_tau: float = 25.0          # 足迹二值化阈值（灰度差）
    h1_iou_min: float = 0.50        # 否决线：严重错位（12-04 目检：IoU 0.65–0.8 的 67 张标签全对，差分足迹漏掉与背景同色的暗部）
    h1_leak_max: float = 0.10       # 否决线：足迹落在框外的比例
    h1_iou_warn: float = 0.80       # 告警线
    h1_leak_warn: float = 0.02
    h3_frag_max: float = 0.10       # 次大连通区 / 最大连通区
    h3_outside_diff: float = 2.0    # 足迹外（扩 1 倍框之外）平均灰度差：全局色偏/重绘
    h3_border_px: int = 1           # 框贴边 → 截断
    h4_scale_tol: float = 0.5       # 与 manifest theta0.size_tol 一致
    h4_ar_lo: float = 0.0           # 由真实 p1/p99 标定
    h4_ar_hi: float = 99.0
    h4_solid_frac: float = 0.5      # 足迹下实体类占比
    h4_depth_margin: float = 0.10   # 背景近度 − 目标近度 > margin 判「应被遮挡」
    h5_contrast_min: float = 0.0    # 由真实 p1 标定
    h6_brisque_max: float = 999.0   # 由真实 p99 标定
    source: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def calibrate_from_real(real_feats: list[dict], real_brisque: list[float] | None, th: HardThresholds,
                        p_lo: float = 1.0, p_hi: float = 99.0) -> HardThresholds:
    ar = np.exp([r["log_ar"] for r in real_feats])
    c = np.array([r["rms_contrast"] for r in real_feats])
    th.h4_ar_lo, th.h4_ar_hi = float(np.percentile(ar, p_lo)), float(np.percentile(ar, p_hi))
    th.h5_contrast_min = float(np.percentile(c, p_lo))
    src = {"n_real": len(real_feats), "ar_p": [p_lo, p_hi], "contrast_p": p_lo}
    if real_brisque:
        th.h6_brisque_max = float(np.percentile(real_brisque, p_hi))
        src.update(n_real_brisque=len(real_brisque), brisque_p=p_hi,
                   real_brisque_median=float(np.median(real_brisque)))
    th.source = src
    return th


def _components(mask: np.ndarray) -> list[int]:
    try:
        import cv2
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        return sorted((int(a) for a in stats[1:, 4]), reverse=True)
    except ImportError:  # pragma: no cover
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return sorted(np.bincount(lab.ravel())[1:].tolist(), reverse=True)


class HardChecker:
    def __init__(self, th: HardThresholds):
        self.th = th

    def footprint(self, syn_rgb: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
        d = np.abs(syn_rgb.astype(np.int16) - bg_rgb.astype(np.int16)).max(-1)
        return d.astype(np.float32)

    def check(self, *, syn_rgb: np.ndarray, bg_rgb: np.ndarray | None, box_xyxy, feats: dict,
              expected_px: float | None = None, bg_seg: np.ndarray | None = None,
              bg_depth: np.ndarray | None = None, target_nearness: float | None = None,
              bg_brisque: float | None = None) -> dict:
        th = self.th
        H, W = syn_rgb.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        out: dict = {"fails": []}

        out["flags"] = []

        def fail(code: str, **kw):
            out["fails"].append(code)
            out.update(kw)

        def flag(code: str, **kw):          # 告警不否决：判据不够可靠时只记录
            out["flags"].append(code)
            out.update(kw)

        # ---------- H1 / H3（需背景） ----------
        if bg_rgb is not None and bg_rgb.shape == syn_rgb.shape:
            d = self.footprint(syn_rgb, bg_rgb)
            fp = d > th.diff_tau
            tot = int(fp.sum())
            if tot == 0:
                fail("H1_NO_FOOTPRINT", h1_iou=0.0)
            else:
                ys, xs = np.nonzero(fp)
                # 必须用无损 final_rgb PNG 与 bg PNG 比（实测框外差恰为 0）；JPEG 会制造假足迹
                fx0, fx1 = xs.min(), xs.max(); fy0, fy1 = ys.min(), ys.max()
                ix = max(0.0, min(x1, fx1 + 1) - max(x0, fx0)); iy = max(0.0, min(y1, fy1 + 1) - max(y0, fy0))
                inter = ix * iy
                ua = (x1 - x0) * (y1 - y0) + (fx1 + 1 - fx0) * (fy1 + 1 - fy0) - inter
                iou = inter / max(ua, 1e-6)
                # 羽化容差：融合边缘会外溢 1–2 px（实测 leak 中位 3%），按框扩 max(2px, 10% 短边) 统计泄漏
                t = max(2, int(round(0.1 * min(x1 - x0, y1 - y0))))
                leak = 1.0 - fp[max(0, y0 - t):y1 + t, max(0, x0 - t):x1 + t].sum() / tot
                out.update(h1_iou=round(float(iou), 4), h1_leak=round(float(leak), 4))
                if iou < th.h1_iou_min or leak > th.h1_leak_max:
                    fail("H1_LABEL_MISMATCH")
                elif iou < th.h1_iou_warn or leak > th.h1_leak_warn:
                    flag("H1_LOOSE_BOX")
                comps = _components(fp[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4])
                frag = comps[1] / comps[0] if len(comps) > 1 and comps[0] > 0 else 0.0
                out["h3_frag"] = round(float(frag), 4)
                if frag > th.h3_frag_max and comps[1] >= 6:
                    flag("H3_FRAGMENTED")
                w, h = x1 - x0, y1 - y0
                m = np.ones((H, W), bool)
                m[max(0, y0 - h):y1 + h, max(0, x0 - w):x1 + w] = False
                od = float(d[m].mean()) if m.any() else 0.0
                out["h3_outside_diff"] = round(od, 3)
                if od > th.h3_outside_diff:
                    fail("H3_GLOBAL_SHIFT")
        else:
            out["h1_iou"] = None
        if x0 <= th.h3_border_px or y0 <= th.h3_border_px or x1 >= W - th.h3_border_px or y1 >= H - th.h3_border_px:
            fail("H3_TRUNCATED")

        # ---------- H4 几何 ----------
        if expected_px:
            realised = max(x1 - x0, y1 - y0)
            e = abs(realised - expected_px) / expected_px
            out["h4_scale_err"] = round(float(e), 4)
            if e > th.h4_scale_tol:
                fail("H4_SCALE")
        ar = float(np.exp(feats["log_ar"]))
        if not (th.h4_ar_lo <= ar <= th.h4_ar_hi):
            flag("H4_ASPECT", h4_ar=round(ar, 3))   # 12-04 目检：ar≈0.95 的正视角无人机画面正常 → 降为告警，分布偏差交 D 层
        if bg_seg is not None:
            sub = bg_seg[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
            solid = np.zeros(len(sub), bool)
            for c in SOLID_COLORS:
                solid |= np.all(sub == c, axis=1)
            sf = float(solid.mean()) if len(sub) else 0.0
            out["h4_solid_frac"] = round(sf, 3)
            if bg_depth is not None and target_nearness is not None:
                near = 1.0 - bg_depth[max(0, y0):y1, max(0, x0):x1].astype(np.float32) / 255.0
                bn = float(np.median(near)) if near.size else 0.0
                out["h4_bg_nearness"] = round(bn, 3)
                if sf >= th.h4_solid_frac and bn - target_nearness > th.h4_depth_margin:
                    flag("H4_EMBEDDED")

        # ---------- H5 可见性 ----------
        if feats["rms_contrast"] < th.h5_contrast_min:
            fail("H5_INVISIBLE")

        # ---------- H6 背景 ----------
        if bg_brisque is not None and bg_brisque > th.h6_brisque_max:
            fail("H6_BG_CORRUPT")

        out["pass"] = not out["fails"]
        return out
