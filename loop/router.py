"""
router.py — 失败码 → 修复动作（B 线 G4，断裂点 D1 的连接件）
==============================================================
论文 P086：每个拒绝都要指名一个阶段；本模块把「指名」变成「动作」。

路由原则（2026-12-02 与 Tiger 对齐）
-----------------------------------
1. **架构能调的 → 回写数值**（PARAM / BACKGROUND / CONDITION）：
   失败原因落在我们自己能控制的生成参数上（重绘强度、频带移植、背景选择、
   条件注入），就把统计回写成下一 cycle 的参数值。
2. **LoRA 这类网络权重 → 只用「通过」的样本继续训练**（LORA_POSITIVE）：
   失败样本不进训练集（普通 LoRA 训练是「照着画」，喂失败图等于教它画失败图）。
3. **V9（检测器检不出）不当成可修复**：远场目标本来就小，让生成器去「讨好」
   检测器会学成更显眼、更不真实 —— reward hacking（05 规范 §4.1）。
   V9 只在**近场、目标足够大**时才视作「渲染走样」交给 PARAM 处理，且 PARAM
   的可调参数集合是预先声明、有界、且**不含任何对比度/亮度增强项**，
   所以从构造上就无法「把目标画得更显眼」。

依赖方向：loop/ 只读 failure_code 字符串，不 import validator/（05 规范 §2）。
"""
from __future__ import annotations

from enum import Enum


class FixAction(str, Enum):
    PARAM = "param"                 # 回写生成参数（重绘强度 / 频带移植）
    BACKGROUND = "background"       # 背景本身不合格 → 加入排除队列（M2）
    CONDITION = "condition"         # 条件/几何问题 → 记入条件修正队列
    PROMPT = "prompt"               # 解析/轨迹问题 → 记入 prompt schema 修正队列
    LORA_POSITIVE = "lora_positive" # 通过样本 → LoRA 续训正样本池
    NONE = "none"                   # 结构性问题，不修复，只统计


# 前缀 → 默认动作（论文 V 编号；stage_of() 已把 S6_/A4_/lighting(...) 规范化）
ROUTE_TABLE = {
    "V1": FixAction.PROMPT,
    "V2": FixAction.BACKGROUND,
    "V3": FixAction.CONDITION,
    "V4": FixAction.PARAM,          # 适配器渲染问题：先调渲染参数；权重只用正样本续训
    "V5": FixAction.PARAM,
    "V6": FixAction.PARAM,          # 复合质量；若背景自身就不合格则改判 BACKGROUND
    "V7": FixAction.CONDITION,
    "V8": FixAction.PROMPT,
    "V9": FixAction.NONE,           # 结构性（见模块说明 3）
}

# 近场判据：目标边长 ≥ 该像素数时，V9 失败才可能是「渲染走样」而非「太小」
V9_RENDER_MIN_PX = 48

_S7_DIMS = ("size", "lighting", "ir_bbox", "cross_modal", "no dimension")


def stage_of(code: str | None) -> str:
    """failure_code → 论文阶段名 "V1"…"V9"；通过返回 "PASS"；识别不了返回 "UNKNOWN"。

    验证器实际输出的码格式并不统一：
      S6_RGB_LOW_QUALITY(brisque=..)   S9_UNDETECTABLE (..)   A4_COLOR_CAST
      lighting(KL=..)  size(..)        ← S7 的码没有阶段前缀
    """
    c = str(code or "").strip()
    if not c or c.upper() == "PASS":
        return "PASS"
    head = c.split("_")[0].split("(")[0].split(" ")[0].upper()
    if len(head) == 2 and head[0] in "SVA" and head[1].isdigit():
        return "V" + head[1]
    if c.lower().startswith(_S7_DIMS):
        return "V7"
    return "UNKNOWN"


def route(failure_code: str | None, rec: dict | None = None,
          bg_quality_thr: float | None = None) -> FixAction:
    """单条记录的路由。

    rec 可选，用于两条细化规则：
      * V6 且背景自身 BRISQUE（rec["bg_brisque"]）也超阈值 → BACKGROUND
      * V9 且目标边长 ≥ V9_RENDER_MIN_PX → PARAM（近场渲染走样）
    """
    st = stage_of(failure_code)
    if st == "PASS":
        return FixAction.LORA_POSITIVE
    action = ROUTE_TABLE.get(st, FixAction.NONE)
    rec = rec or {}
    if st == "V6" and bg_quality_thr is not None:
        bq = rec.get("bg_brisque")
        if bq is not None and float(bq) > float(bg_quality_thr):
            return FixAction.BACKGROUND
    if st == "V9":
        px = rec.get("target_px") or 0
        if px and int(px) >= V9_RENDER_MIN_PX:
            return FixAction.PARAM
    return action


def summarize(records: list[dict]) -> dict:
    """一批记录的动作直方图（写进 curve.json）。"""
    out: dict[str, int] = {}
    for r in records:
        a = r.get("fix_action") or route(r.get("failure_code"), r).value
        out[a] = out.get(a, 0) + 1
    return out
