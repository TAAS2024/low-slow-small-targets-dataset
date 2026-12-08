"""
v2_bg_gate.py — V2 背景闸门（渲染前）：把 V6 的「背景决定型」失败前移
=====================================================================
2026-12-03 新增（架构升级 A4 臂）。

为什么需要
----------
A 线四臂实测（out_B_A2_v2 / A3_v2 / A2_failure，round0 共 240 条）：
  * 合成图 BRISQUE 与**背景图** BRISQUE 的 Pearson r = 0.9999；
  * 以「背景 BRISQUE > 45」预测 V6 失败：TP 32 / FP 0 / FN 0；
  * V6 失败样本换外观种子重试：0 / 189 次成功（四臂合计）。
即 V6（BRISQUE ≤ θ）在本管线里几乎完全由背景决定，目标渲染只贡献 <1 分。
把同一判据放到渲染前，用在背景上，可以：
  ① 省下注定失败的渲染（每次 ~18 s GPU）；
  ② 让重试预算只花在「换种子真的可能改变结果」的失败上（见 loop/retry_policy.py）。

边界（必须在论文里写明）
------------------------
* 这是**判据前移**，不是判据放松：最终样本仍要过完整 V（含 V6），θ 不变。
* 它不让生成器「变好」，只改变「哪些背景进入渲染」→ 会改变背景分布
  （BRISQUE 偏高的平滑天空等会被更多地剔除）。场景覆盖必须单独报告。
* 依赖方向：本文件属 validator/，不 import loop/ 或 experiments/（05 规范 §2）。
  质量打分器由调用方注入（与 V6 用同一个 RGBQualityChecker 实例 → 同一度量）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

V2_BG_LOW_QUALITY = "V2_BG_LOW_QUALITY"


@dataclass
class BgGateResult:
    ok: bool
    score: float
    thr: float
    code: str | None = None

    def to_dict(self) -> dict:
        return {"ok": self.ok, "score": round(self.score, 2), "thr": self.thr, "code": self.code}


@dataclass
class BackgroundGate:
    """背景 BRISQUE ≤ (θ_brisque − margin) 才放行。

    margin 的意义：合成会在目标附近引入少量高频（实测合成−背景 BRISQUE 差 |Δ|<1），
    留 1 分余量让「卡在阈值上」的背景也被前移拦截。margin 只影响渲染前的筛选，
    不影响最终判据。
    """
    scorer: Callable[[np.ndarray], float]
    thr: float = 45.0
    margin: float = 1.0
    cache: dict = field(default_factory=dict)

    def set_threshold(self, thr: float) -> None:
        """与 V6 的 brisque_thr 同步（棘轮收紧时由调用方在 cycle 边界调用）。"""
        self.thr = float(thr)

    def score(self, bg_path: str) -> float:
        if bg_path not in self.cache:
            from PIL import Image
            arr = np.array(Image.open(bg_path).convert("RGB"))
            self.cache[bg_path] = float(self.scorer(arr))
        return self.cache[bg_path]

    def check(self, bg_path: str) -> BgGateResult:
        s = self.score(bg_path)
        lim = self.thr - self.margin
        ok = s <= lim
        return BgGateResult(ok, s, lim, None if ok else f"{V2_BG_LOW_QUALITY}(brisque={s:.1f}>{lim:.1f})")
