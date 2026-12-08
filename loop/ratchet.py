"""
ratchet.py — 判据棘轮 θ(k)（C 线 G7，论文 Eq.11 / Eq.12）
=========================================================
Eq.(11)  θ(k) = θ0                              k < k1
              = θ0 + (k-k1)/(k2-k1)·(θmax-θ0)   k1 ≤ k ≤ k2
              = θmax                            k > k2
Eq.(12)  若本轮批接受率 < collapse_rate（默认 10%）→ θ 回退到上一轮值（崩溃保护）

约束（论文 P088 / P099，05 规范红线 2）：
  * θ 只按 cycle 序号收紧，**不响应生成器输出**（否则变成对抗博弈）；
  * 只紧不松 —— 唯一例外是 Eq.(12) 的崩溃回退，且回退后不再低于已生效过的最松值。
  * 连续两次触发崩溃 → 冻结收紧（stalled=True），交给人检查生成器。

θmax 必须实测标定（04 计划 §3.3）：calibrate_theta_max() 在一批已打分样本上
离线扫描，取「再紧一步接受率就跌破 floor_rate」的点。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# 每个键「更紧」的方向：-1 表示数值越小越紧，+1 表示越大越紧
TIGHTER = {"brisque_thr": -1, "kl_thr": -1, "size_tol": -1, "iou_thr": +1, "conf_thr": +1}


def _clamp_tighter(key: str, new: float, old: float) -> float:
    """保证单调：new 不能比 old 更松。"""
    return min(new, old) if TIGHTER[key] < 0 else max(new, old)


@dataclass
class Ratchet:
    theta0: dict
    theta_max: dict
    k1: int = 1
    k2: int = 3
    collapse_rate: float = 0.10
    history: list = field(default_factory=list)
    stalled: bool = False
    _n_collapse_streak: int = 0
    log_path: str | None = None

    def __post_init__(self):
        if set(self.theta0) != set(self.theta_max):
            raise ValueError("theta0 / theta_max keys differ")
        for k in self.theta0:
            if k not in TIGHTER:
                raise KeyError(k)
            if TIGHTER[k] * (self.theta_max[k] - self.theta0[k]) < 0:
                raise ValueError(f"theta_max[{k}] is looser than theta0[{k}]")
        if self.k2 <= self.k1:
            raise ValueError("need k2 > k1")
        self.current = dict(self.theta0)

    def schedule(self, k: int) -> dict:
        """Eq.(11)：只依赖 cycle 序号 k。"""
        if k < self.k1:
            f = 0.0
        elif k > self.k2:
            f = 1.0
        else:
            f = (k - self.k1) / float(self.k2 - self.k1)
        return {key: self.theta0[key] + f * (self.theta_max[key] - self.theta0[key])
                for key in self.theta0}

    def step(self, k: int, batch_accept_rate: float | None) -> dict:
        """在 cycle k 开始前调用，返回本轮生效的 θ。

        batch_accept_rate：**上一轮**在其生效 θ 下的接受率（第 0 轮传 None）。
        """
        prev = dict(self.current)
        event = "schedule"
        if batch_accept_rate is not None and batch_accept_rate < self.collapse_rate \
                and self.history:
            # Eq.(12)：回退到上一轮的上一轮（上一次收紧被撤销）
            self._n_collapse_streak += 1
            back = self.history[-2]["theta"] if len(self.history) >= 2 else self.theta0
            self.current = dict(back)
            event = "collapse_rollback"
            if self._n_collapse_streak >= 2:
                self.stalled = True
                event = "collapse_stalled"
        else:
            self._n_collapse_streak = 0
            if not self.stalled:
                target = self.schedule(k)
                self.current = {key: _clamp_tighter(key, target[key], prev[key])
                                for key in target}
        rec = {"cycle": k, "theta": dict(self.current), "event": event,
               "prev_accept_rate": batch_accept_rate, "stalled": self.stalled}
        self.history.append(rec)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return dict(self.current)


# ════════════════════════════════════════════════════════════════════
# θmax 标定（离线、只读已打分记录）
# ════════════════════════════════════════════════════════════════════

def calibrate_theta_max(scores: list[dict], theta0: dict, floor_rate: float = 0.05,
                        steps: int = 40, margin: float = 0.5) -> dict:
    """逐键独立扫描：从 θ0 往紧的方向走，找接受率首次跌破 floor_rate 的点，
    再取 θ0 与该点之间的 margin 位置作为 θmax（不把天花板顶到全拒点）。

    scores：每条记录需含原始量 {"brisque", "kl", "size_err", "best_iou", "best_conf"}
    中的若干个，以及 "passed_other"（其它阶段是否通过；单键扫描时保持它们不变）。
    """
    raw_key = {"brisque_thr": "brisque", "kl_thr": "kl", "size_tol": "size_err",
               "iou_thr": "best_iou", "conf_thr": "best_conf"}
    out = {}
    for key, t0 in theta0.items():
        vals = [s[raw_key[key]] for s in scores if s.get(raw_key[key]) is not None]
        if not vals:
            out[key] = t0
            continue
        sign = TIGHTER[key]
        lo, hi = (min(vals), t0) if sign < 0 else (t0, max(vals))
        cliff = None
        for i in range(1, steps + 1):
            t = t0 + sign * abs(hi - lo) * i / steps
            ok = [(v <= t) if sign < 0 else (v >= t) for v in vals]
            if sum(ok) / len(vals) < floor_rate:
                cliff = t
                break
        cliff = cliff if cliff is not None else (lo if sign < 0 else hi)
        out[key] = round(t0 + margin * (cliff - t0), 4)
    return out


def save(r: Ratchet, path: str | Path) -> None:
    Path(path).write_text(json.dumps({"theta0": r.theta0, "theta_max": r.theta_max,
                                      "k1": r.k1, "k2": r.k2,
                                      "collapse_rate": r.collapse_rate,
                                      "history": r.history}, indent=1), encoding="utf-8")
