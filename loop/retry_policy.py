"""
retry_policy.py — 失败码驱动的重试决策（架构升级 A4 臂，2026-12-03）
=====================================================================
把 router 的「阶段 → 动作」再往前走一步：**哪些失败值得用同一目标点换种子重试**。

证据（A 线 out_B_A2_v2 + out_B_A2_failure，前一轮失败 → 下一轮是否通过）：

    阶段  距离档        重试成功 / 次数
    V6    全部          0 / 126      ← 背景决定（见 validator/v2_bg_gate.py），换种子无用
    V7    全部          0 / 2
    V9    30–40 m      20 / 39  (0.51)
    V9    55–75 m      34 / 86  (0.40)
    V9    95–120 m     16 / 56  (0.29)
    V9    150–180 m    16 / 96  (0.17)

两层决策：
  1. 静态阶段过滤：只有换外观种子可能改变结果的阶段（V4/V5/V9）才有资格重试；
     V6/V7 由背景/条件决定，直接放弃该目标点。
  2. 在线学习的边际收益门槛（RetryStats）：按 (阶段, 距离粗档) 累计**本 run 自己**的
     重试结果，Beta(1,1) 后验均值 p̂ ≥ τ 才重试；样本不足 (n < n_min) 时默认重试（探索）。
     这是 Φ 的第二条反馈通道：失败码 → 「下一次尝试值不值」。
     距离只分 4 档（30–40 / 55–75 / 95–120 / 150–180 m）：09 §3.3 已证明 40 层 × 1.5
     样本/层的估计全是噪声，粗化是统计上的必要条件。

注意：这**不是**把 V9 当成「可修复」去训练（05 规范 §4.1 红线不变）——
重试只是重新抽外观种子，生成器参数与判据都不动；V9 依旧不进任何微调池。
依赖方向：只读 failure_code 字符串，不 import validator/。
"""
from __future__ import annotations

from collections import defaultdict

from .router import stage_of

# 换外观种子后结果可能改变的阶段
SEED_SENSITIVE = frozenset({"V4", "V5", "V9"})


def should_retry(failure_code: str | None, allow: frozenset = SEED_SENSITIVE) -> bool:
    st = stage_of(failure_code)
    if st == "PASS":
        return False
    return st in allow


def dist_band(d: float) -> int:
    d = float(d)
    return 0 if d <= 40 else 1 if d <= 75 else 2 if d <= 120 else 3


class RetryStats:
    """(阶段, 距离档) → 重试成功率的在线估计。"""

    def __init__(self, tau: float = 0.35, n_min: int = 5,
                 allow: frozenset = SEED_SENSITIVE):
        self.tau, self.n_min, self.allow = float(tau), int(n_min), allow
        self.tab: dict = defaultdict(lambda: [0, 0])   # key → [success, n]

    @staticmethod
    def key(failure_code, distance) -> tuple:
        return (stage_of(failure_code), dist_band(distance))

    def p_hat(self, key) -> float:
        s, n = self.tab[key]
        return (s + 1.0) / (n + 2.0)

    def decide(self, failure_code, distance) -> bool:
        if not should_retry(failure_code, self.allow):
            return False
        k = self.key(failure_code, distance)
        if self.tab[k][1] < self.n_min:
            return True
        return self.p_hat(k) >= self.tau

    def update(self, prev_failure_code, distance, passed: bool) -> None:
        k = self.key(prev_failure_code, distance)
        self.tab[k][0] += int(bool(passed))
        self.tab[k][1] += 1

    def snapshot(self) -> dict:
        return {f"{k[0]}|b{k[1]}": {"succ": v[0], "n": v[1], "p_hat": round(self.p_hat(k), 3)}
                for k, v in sorted(self.tab.items())}
