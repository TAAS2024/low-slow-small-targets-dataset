"""
heldout_guard.py — 泛化守门（B 线 G6，05 规范 §6）
==================================================
目的：区分「生成器真的变好了」和「生成器学会骗过 V 了」(reward hacking)。

两件独立的东西
--------------
1. **探针集（hold set）**：每个 cycle 用**完全相同**的一组目标点 + 相同种子重渲染。
   探针不进 Φ 的统计、不进任何微调池、不影响参数控制器 —— 它的通过率变化
   只能来自生成器（参数 / 适配器）本身的变化，与采样分布 π 无关。
   这比「按组随机留出」更强：留出组每轮不同，波动里混着采样噪声（论文 P101）。

2. **独立裁判 HeldoutJudge**：与 V（BRISQUE + 一致性 + YOLOv8x）完全不同族：
   * clip_drone   CLIP ViT-L/14 零样本「无人机 vs 鸟/飞机/风筝/气球/背景」的 softmax 概率
                  —— 直接回答「像不像无人机」，这是 Tiger 最关心的那件事；
   * fidelity     目标区 composite→final 灰度 SSIM（重绘把剪影改了多少）。
   两者都不参与任何样本的接受/拒绝，只在 cycle 末做趋势判定。

判定（05 规范 §6.2，window 个 cycle 的差分）
-------------------------------------------
  V_in ↑ > δ 且 hold(V 通过率 或 clip_drone) 不降          → SAFE
  V_in ↑ > δ 且 hold 下降（V_hold ≤ 0 且 clip_drone 降 > ε） → HACKING → 回滚
  |V_in 变化| ≤ δ                                         → NEUTRAL
  V_in ↓ > δ                                              → REGRESS → 回滚
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path

import numpy as np


class GuardVerdict(str, Enum):
    SAFE = "SAFE"
    NEUTRAL = "NEUTRAL"
    SUSPECT = "SUSPECT"
    HACKING = "HACKING"
    REGRESS = "REGRESS"
    WARMUP = "WARMUP"


# ════════════════════════════════════════════════════════════════════
# 独立裁判
# ════════════════════════════════════════════════════════════════════

CLIP_LABELS = [
    ("drone", "a photo of a small quadcopter drone flying"),
    ("bird", "a photo of a bird flying"),
    ("airplane", "a photo of an airplane"),
    ("kite", "a photo of a kite"),
    ("balloon", "a photo of a balloon"),
    ("blob", "a blurry smudge"),
    ("background", "a photo of empty sky and landscape"),
]


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = a.mean(), b.mean()
    cov = ((a - ma) * (b - mb)).mean()
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) /
                 ((ma ** 2 + mb ** 2 + c1) * (a.var() + b.var() + c2)))


def crop_target(img: np.ndarray, bbox, pad_ratio: float = 0.6, min_side: int = 32):
    """以 GT 框为中心裁一块方形区域（含少量上下文）。img 为 HxWx3。"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(min_side, max(x2 - x1, y2 - y1) * (1 + 2 * pad_ratio))
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return img[b:d, a:c]


class HeldoutJudge:
    """CLIP 零样本 + 形状保持度。只读图像，不改任何东西。"""

    def __init__(self, clip_dir: str | Path, device: str = "cuda", offload: bool = True):
        """offload=True：模型常驻 CPU，只在 clip_probs 期间搬上 GPU（8 GB 卡上与
        SD+2×ControlNet+YOLO 共存所必需；实测常驻会把显存挤到 7.6 GB → VAE 解码溢出到共享内存卡死）。"""
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.offload = offload and self.device.startswith("cuda")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(str(clip_dir), dtype=dtype,
                                               local_files_only=True).eval()
        self.proc = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
        self._on(True)
        with torch.no_grad():
            t = self.proc(text=[p for _, p in CLIP_LABELS], return_tensors="pt",
                          padding=True).to(self.device)
            te = self.model.get_text_features(**t)
            self.text = (te / te.norm(dim=-1, keepdim=True)).float().cpu()
        self._on(False)

    def _on(self, up: bool) -> None:
        if not self.offload:
            if up:
                self.model.to(self.device)
            return
        self.model.to(self.device if up else "cpu")
        if not up:
            self.torch.cuda.empty_cache()

    def clip_probs(self, crops: list[np.ndarray]) -> np.ndarray:
        """返回 (N, len(CLIP_LABELS)) 的 softmax 概率。"""
        from PIL import Image
        torch = self.torch
        ims = [Image.fromarray(c).convert("RGB").resize((224, 224), Image.BICUBIC) for c in crops]
        self._on(True)
        try:
            with torch.no_grad():
                px = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(
                    self.device, self.model.dtype)
                ie = self.model.get_image_features(pixel_values=px)
                ie = (ie / ie.norm(dim=-1, keepdim=True)).float().cpu()
        finally:
            self._on(False)
        logits = 100.0 * ie @ self.text.T
        return logits.softmax(-1).numpy()

    def score_sample(self, final_rgb: np.ndarray, bbox, composite_rgb: np.ndarray | None = None) -> dict:
        crop = crop_target(final_rgb, bbox)
        p = self.clip_probs([crop])[0]
        out = {"clip_drone": round(float(p[0]), 4),
               "clip_top": CLIP_LABELS[int(p.argmax())][0]}
        if composite_rgb is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            g1 = composite_rgb[y1:y2 + 1, x1:x2 + 1].mean(-1)
            g2 = final_rgb[y1:y2 + 1, x1:x2 + 1].mean(-1)
            if g1.size and g1.shape == g2.shape:
                out["fidelity"] = round(_ssim_gray(g1, g2), 4)
        return out


def rebuild_composite(sample_dir: Path, bbox) -> np.ndarray | None:
    """用落盘的 bg.png + drone_rgba.png 按 GT 框重建 composite（不跑 GPU）。"""
    from PIL import Image
    bgp, rp = sample_dir / "bg.png", sample_dir / "drone_rgba.png"
    if not (bgp.exists() and rp.exists()):
        return None
    bg = Image.open(bgp).convert("RGB")
    rgba = Image.open(rp).convert("RGBA")
    al = np.array(rgba)[..., 3]
    ys, xs = np.where(al > 64)
    if not len(xs):
        return None
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    w, h = max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)
    rc = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)).resize((w, h), Image.BILINEAR)
    bg.paste(rc, (x1, y1), rc)
    return np.array(bg)


# ════════════════════════════════════════════════════════════════════
# 守门
# ════════════════════════════════════════════════════════════════════

@dataclass
class CycleStat:
    cycle: int
    v_in: float            # 反馈样本的首轮通过率（V）
    v_hold: float          # 探针集通过率（V）
    clip_hold: float       # 探针集 clip_drone 均值
    fid_hold: float | None = None
    adapter_hash: str = ""
    params: dict = field(default_factory=dict)


@dataclass
class GuardDecision:
    verdict: GuardVerdict
    d_in: float
    d_hold: float
    d_clip: float
    reason: str

    def to_dict(self):
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


class HeldoutGuard:
    def __init__(self, delta: float = 0.05, window: int = 1, clip_eps: float = 0.03,
                 log_path: str | Path | None = None):
        self.delta = float(delta)
        self.window = int(window)
        self.clip_eps = float(clip_eps)
        self.history: list[CycleStat] = []
        self.log_path = Path(log_path) if log_path else None

    def add(self, stat: CycleStat) -> None:
        self.history.append(stat)

    def judge(self, ref: CycleStat | None = None) -> GuardDecision:
        """把最新一轮与 ref（默认 window 轮之前、即上一个被接受的版本）比较。"""
        if len(self.history) < 2 and ref is None:
            return GuardDecision(GuardVerdict.WARMUP, 0, 0, 0, "only one cycle")
        cur = self.history[-1]
        ref = ref or self.history[max(0, len(self.history) - 1 - self.window)]
        # round：避免 0.55-0.50=0.05000000000000004 这种浮点边界误判
        d_in = round(cur.v_in - ref.v_in, 6)
        d_hold = round(cur.v_hold - ref.v_hold, 6)
        d_clip = round(cur.clip_hold - ref.clip_hold, 6)
        if d_in > self.delta:
            if d_hold <= 0 and d_clip < -self.clip_eps:
                v, why = GuardVerdict.HACKING, "V_in 上升但探针通过率与像无人机程度同时下降"
            elif d_hold < -self.delta or d_clip < -self.clip_eps:
                v, why = GuardVerdict.SUSPECT, "V_in 上升，探针一项下降"
            else:
                v, why = GuardVerdict.SAFE, "V_in 上升且探针不降"
        elif d_in < -self.delta:
            if d_hold > self.delta and d_clip >= -self.clip_eps:
                # 反馈样本变差但探针变好：π 移到了更难的层，生成器本身没有退化
                v, why = GuardVerdict.SAFE, "V_in 下降但探针上升（采样移向难层）"
            else:
                v, why = GuardVerdict.REGRESS, "V_in 下降且探针未上升"
        else:
            if d_hold < -self.delta or d_clip < -self.clip_eps:
                v, why = GuardVerdict.SUSPECT, "V_in 持平但探针下降"
            elif d_hold > self.delta or d_clip > self.clip_eps:
                v, why = GuardVerdict.SAFE, "V_in 持平，探针上升"
            else:
                v, why = GuardVerdict.NEUTRAL, "无可测变化"
        dec = GuardDecision(v, round(d_in, 4), round(d_hold, 4), round(d_clip, 4), why)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"cycle": cur.cycle, "ref_cycle": ref.cycle,
                                    "adapter_hash": cur.adapter_hash,
                                    **dec.to_dict()}, ensure_ascii=False) + "\n")
        return dec

    @staticmethod
    def must_rollback(dec: GuardDecision) -> bool:
        return dec.verdict in (GuardVerdict.HACKING, GuardVerdict.REGRESS)
