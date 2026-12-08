"""
param_controller.py — 「架构能调的失败 → 回写数值」（router.PARAM / BACKGROUND）
==============================================================================
Tiger 2026-12-02：失败码如果是架构能调整的，就把数值反馈回去完善。

可调参数（有界、预先声明；**没有任何对比度/亮度/锐度增强项**，所以从构造上
不可能「把目标画得更显眼」去讨好 V9）：

  blend_strength[d]   每个距离档的 ControlNet 重绘强度，∈ STRENGTH_LADDER
                      诊断（_reports/lora_diag）：重绘会改剪影、引入品红/青色伪色，
                      目标越小越严重 → V6(BRISQUE) 与近场 V9 失败的首要可调因子。
  bg_exclude          背景自身就不合格（bg BRISQUE 超阈）→ 排除，不再抽到（M2 排除队列）

更新规则（信号必须超过噪声地板，论文 P101）
  对每个距离档 d，统计上一 cycle 路由到 PARAM 的失败数 f_d 与尝试数 n_d：
    f_d ≥ min_count 且 f_d/n_d > 全局 PARAM 失败率 + margin → 强度下调一档
  若某档上次下调后，该档 PARAM 失败率不降反升（> 原值 + margin）→ 恢复上一档
  （单档单步，每 cycle 每档最多动一次 → 变化可归因）

状态全部落盘（JSON），由闭环驱动在 cycle 边界读写；validate() 不碰它。
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

STRENGTH_LADDER = (0.65, 0.55, 0.45, 0.35)   # 0.65 = V23 默认
DEFAULT_STRENGTH = STRENGTH_LADDER[0]


@dataclass
class ParamState:
    version: int = 0
    strength_idx: dict = field(default_factory=dict)      # str(distance) -> ladder idx
    last_rate: dict = field(default_factory=dict)         # str(distance) -> 上次 PARAM 失败率
    last_change: dict = field(default_factory=dict)       # str(distance) -> 上次改动的 version
    bg_exclude: list = field(default_factory=list)
    log: list = field(default_factory=list)

    # -- 查询 ----------------------------------------------------------
    def strength(self, distance) -> float:
        return STRENGTH_LADDER[int(self.strength_idx.get(str(distance), 0))]

    def as_dict(self) -> dict:
        return {"version": self.version,
                "strength": {d: STRENGTH_LADDER[i] for d, i in sorted(self.strength_idx.items(), key=lambda x: float(x[0]))},
                "n_bg_exclude": len(self.bg_exclude)}

    # -- 持久化 --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ParamState":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls(**json.loads(p.read_text(encoding="utf-8")))


def update(state: ParamState, records: list[dict], distances: list,
           min_count: int = 3, margin: float = 0.05) -> ParamState:
    """用一个 cycle 的**首轮**记录（含 fix_action）更新参数。返回同一个 state（原地）。

    records 每条需要：distance, fix_action, background（BACKGROUND 时用）。
    """
    n = defaultdict(int)
    f = defaultdict(int)
    for r in records:
        d = str(r["distance"])
        n[d] += 1
        if r.get("fix_action") == "param":
            f[d] += 1
        if r.get("fix_action") == "background" and r.get("background"):
            if r["background"] not in state.bg_exclude:
                state.bg_exclude.append(r["background"])
    tot_n = sum(n.values())
    g = sum(f.values()) / tot_n if tot_n else 0.0
    changes = {}
    for dist in distances:
        d = str(dist)
        if n[d] == 0:
            continue
        rate = f[d] / n[d]
        idx = int(state.strength_idx.get(d, 0))
        prev_rate = state.last_rate.get(d)
        changed_last = state.last_change.get(d) == state.version
        if changed_last and prev_rate is not None and rate > prev_rate + margin and idx > 0:
            # 上次下调让这一档变差了 → 撤销（只紧不松的是判据，不是生成参数）
            state.strength_idx[d] = idx - 1
            changes[d] = ("revert", STRENGTH_LADDER[idx], STRENGTH_LADDER[idx - 1], round(rate, 3))
        elif f[d] >= min_count and rate > g + margin and idx < len(STRENGTH_LADDER) - 1:
            state.strength_idx[d] = idx + 1
            changes[d] = ("lower", STRENGTH_LADDER[idx], STRENGTH_LADDER[idx + 1], round(rate, 3))
        state.last_rate[d] = round(rate, 4)
    state.version += 1
    for d in changes:
        state.last_change[d] = state.version
    state.log.append({"version": state.version, "global_param_fail_rate": round(g, 4),
                      "changes": changes, "n_bg_exclude": len(state.bg_exclude)})
    return state
