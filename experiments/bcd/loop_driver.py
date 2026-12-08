#!/usr/bin/env python3
"""
loop_driver.py — B 组：闭环多循环学习曲线（v2，修正版）
=========================================================
v1 的设计错误：把 A2 做成"按历史合格率重分配采样预算"——那是**分布偏移**，
不是纠错。真正对应"LoRA 生成不稳定 + 同组不一致"的闭环反馈应该是
**失败即换种子重试（拒绝采样）**。

v2 三个 arm（单一变量：反馈用在哪）
------------------------------------
  A1  open-loop        均匀分层采样，单次尝试，验证器只做事后统计
  A2  rejection        均匀分层采样 + 失败重试（换 appearance seed，最多 R 次）
                       反馈用在"纠错"：不合格样本重新采样
  A3  full closed-loop 在 A2 基础上，用累积样本训练 yield 预测器，
                       把重试预算按预测合格率分配到各分层（学"哪里值得多试"）
                       + 按实测合格率重分配采样权重
  A2U 消融            A2 但 π 恒为均匀（拆开「允许重试」与「重加权」，2026-12-03）
  A1G 分解臂           A1 + V2 背景闸门（无重试）—— 量出「闸门本身」的贡献
  A4L A4 + 在线边际收益门槛（retry_policy.RetryStats：按 (阶段,距离4档) 的
                       实测重试成功率 p̂ ≥ τ 才重试，τ 由 CDFF_RETRY_TAU，默认 0.35）
  A4  失败码驱动闭环   （2026-12-03 架构升级）π 恒为均匀（保覆盖）+
                       ① V2 背景闸门：渲染前用 V6 同一度量筛背景（V6 失败前移）
                       ② 重试只给换种子可能改变结果的失败（retry_policy：V4/V5/V9）

每个 cycle = 一批目标点；每 round = 一次尝试。指标核心是
**每个 attempt 换来多少"通过验证"的样本**（yield per attempt），
以及**每个合格样本的 GPU 秒数**。

⚠️ 诚信提示：A2/A3 接受的样本是"通过验证器筛选"的子集，
   其分布 ≠ 生成器的原始输出分布。论文中必须写明这一选择偏差。

用法
----
    python3 loop_driver.py --arm A1 --cycles 4 --per-cycle 60 --out_B/A1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
# 2026-12-02 修复：仓库重组后本文件位于 0-workspace/experiments/bcd，
# HERE.parent.parent 就是 0-workspace 本身；旧写法 ROOT/"0-workspace" 指向不存在的目录。
WS = HERE.parent.parent
sys.path.insert(0, str(WS))
import lss_paths  # noqa: E402
ROOT = lss_paths.PROJECT_ROOT
EVAL_DIR = WS / "experiments" / "new test"

for p in [str(HERE), str(WS), str(WS / "app"), str(WS / "generator"),
          str(WS / "loop"),
          str(WS / "validator"), str(WS / "validator" / "v6_quality"),
          str(WS / "validator" / "v7_consistency"), str(EVAL_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import harness  # noqa: E402
from adapters import to_validator_sample  # noqa: E402
from eval_core import brisque_score, compute_alignment  # noqa: E402

DIST_BINS = harness.DISTANCES
WEATHERS = harness.WEATHERS
STRATA = [(d, w) for d in DIST_BINS for w in WEATHERS]
FLOOR_RATIO = 0.3
# mode="failure" 下被视作「可修复」的验证阶段：适配器渲染（V4）与复合质量（V6）
# 可以靠换种子/微调解决；V9（目标缺失）是结构性问题，重采样解决不了，故不加权。
REPAIRABLE_STAGES = ("V4", "V6")

# 2026-12-02 修复：验证器实际吐出的 failure_code 是 "S6_RGB_LOW_QUALITY(...)"、
# "S9_UNDETECTABLE (...)"，而 S7 的码根本没有阶段前缀（"lighting(KL=..)"、
# "size(...)"）。旧实现用 code.split("_")[0] ∈ {"V4","V6"} 匹配 → 恒为 0，
# mode=failure 实际退化为均匀采样。这里统一把 code 规范化为论文阶段名 V1–V9。
_S7_DIMS = ("size", "lighting", "ir_bbox", "cross_modal", "no dimension")


def stage_of(code: str | None) -> str:
    """failure_code → 论文阶段名（"V6" / "V7" / "V9" / …；无法识别返回 "UNKNOWN"）。"""
    c = str(code or "").strip()
    if not c or c == "PASS":
        return "PASS"
    head = c.split("_")[0].split("(")[0].upper()
    if len(head) == 2 and head[0] in "SV" and head[1].isdigit():
        return "V" + head[1]
    if head.startswith("A") and head[1:2].isdigit():      # S4 的 A4_* 码
        return "V" + head[1]
    if c.lower().startswith(_S7_DIMS):
        return "V7"
    return "UNKNOWN"


# ════════════════════════════════════════════════════════════════════════
# 采样策略
# ════════════════════════════════════════════════════════════════════════

def uniform_weights() -> dict:
    u = 1.0 / len(STRATA)
    return {s: u for s in STRATA}


def reallocate(weights: dict, pass_stats: dict, alpha: float = 2.0,
               beta: float = 1.0, mode: str | None = None,
               fail_hist: dict | None = None) -> dict:
    """按反馈重分配采样预算（带覆盖下限，防止坍塌到近场）。

    mode="rate"（默认）：实测合格率高的分层获得更多预算。
        这是论文 Section 4.6 报告的全部结果所用的规则，也是唯一被正文声明的
        规则——它优化的是「单位预算的产出」，不是「难例优先」。

    mode="failure"（实验开关，正文未声明任何结果）：把预算推向失败更多、
    且失败集中在可修复阶段的分层。`fail_hist[s]` 是该分层各验证阶段失败计数
    （Counter 或 dict，键为 "V4"/"V6"/… ）。可修复阶段默认取适配器/复合阶段
    （V4、V6），结构性问题（V9 目标缺失）不加权，因为重采样解决不了它。

    两种模式共享同一个 30% 覆盖下限与同一套平滑，因此 `mode` 是唯一变量。
    """
    mode = (mode or os.environ.get("CDFF_ALLOC_MODE", "rate")).lower()
    tot_p = sum(v[0] for v in pass_stats.values())
    tot_n = sum(v[1] for v in pass_stats.values())
    g = (tot_p + alpha) / (tot_n + 2 * alpha) if tot_n else 0.5

    if mode == "rate":
        raw = {}
        for s in STRATA:
            p, n = pass_stats.get(s, (0, 0))
            rate = (p + alpha) / (n + 2 * alpha) if n else g
            raw[s] = weights.get(s, 1.0 / len(STRATA)) * (max(rate / max(g, 1e-6), 1e-3) ** beta)
    elif mode == "failure":
        fixable = REPAIRABLE_STAGES
        mass = {}
        for s in STRATA:
            h = (fail_hist or {}).get(s) or {}
            m = sum(c for k, c in h.items() if stage_of(k) in fixable)
            mass[s] = float(m)
        tot_f = sum(mass.values())
        raw = {}
        for s in STRATA:
            share = (mass[s] + alpha) / (tot_f + alpha * len(STRATA)) if tot_f else 1.0 / len(STRATA)
            base = 1.0 / len(STRATA)
            raw[s] = weights.get(s, base) * (max(share / base, 1e-3) ** beta)
    else:
        raise ValueError(f"unknown CDFF_ALLOC_MODE={mode!r} (rate|failure)")

    floor = FLOOR_RATIO / len(STRATA)
    raw = {s: max(v, floor) for s, v in raw.items()}
    z = sum(raw.values())
    return {s: v / z for s, v in raw.items()}


# ════════════════════════════════════════════════════════════════════════
# 学习型 yield 预测器（A3）—— 只用生成前已知量，无信息泄漏
# ════════════════════════════════════════════════════════════════════════

def _featurize(rec: dict) -> np.ndarray:
    d = float(rec["distance"]) / 200.0
    tod = [1.0 if rec["time_of_day"] == t else 0.0 for t in harness.TIMES]
    wx = [1.0 if rec["weather"] == w else 0.0 for w in WEATHERS]
    return np.array([d, d * d] + tod + wx, dtype=np.float64)


class YieldPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.n_train = 0

    def fit(self, recs: list, labels: list) -> None:
        y = np.asarray(labels, dtype=np.int64)
        if len(y) < 20 or len(set(y.tolist())) < 2:
            return
        X = np.stack([_featurize(r) for r in recs])
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(X)
        m = LogisticRegression(max_iter=3000)
        m.fit(self.scaler.transform(X), y)
        self.model, self.n_train = m, len(y)

    def prob(self, recs: list) -> np.ndarray:
        if self.model is None:
            return np.full(len(recs), 0.5)
        X = np.stack([_featurize(r) for r in recs])
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]


# ════════════════════════════════════════════════════════════════════════
# 目标点规划
# ════════════════════════════════════════════════════════════════════════

def plan_cycle(weights: dict, n: int, rng: random.Random,
               used_bg: set, cycle: int) -> list:
    strata = list(weights.keys())
    p = np.array([weights[s] for s in strata], dtype=np.float64)
    p /= p.sum()
    rng_np = np.random.RandomState(rng.randrange(2 ** 31))

    quota = Counter()
    for _ in range(n):
        quota[strata[int(rng_np.choice(len(strata), p=p))]] += 1

    items, idx = [], 0
    for (dist, weather), k in quota.items():
        for _ in range(k):
            scene = harness.SCENES[idx % len(harness.SCENES)]
            items.append({
                "scene": scene,
                "background": _pick_bg(scene, rng, used_bg),
                "time_of_day": harness.TIMES[idx % len(harness.TIMES)],
                "weather": weather,
                "distance": dist,
                "action": harness.ACTIONS[idx % len(harness.ACTIONS)],
                "norm_u": round(rng.uniform(0.12, 0.88), 4),
                "norm_v": round(rng.uniform(0.10, 0.68), 4),
            })
            idx += 1
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["trajectory"] = [{"t": 0, "action": it["action"],
                             "distance": it["distance"],
                             "norm_u": it["norm_u"], "norm_v": it["norm_v"]}]
        it["gid"] = f"k{cycle}_{i:04d}"
    return items


def _pick_bg(scene: str, rng: random.Random, used_bg: set) -> str:
    files = harness.pool_for(scene)
    for _ in range(60):
        c = files[rng.randrange(len(files))]
        if str(c) not in used_bg:
            used_bg.add(str(c))
            return str(c)
    return str(files[rng.randrange(len(files))])


# ════════════════════════════════════════════════════════════════════════
# 验证 + 指标
# ════════════════════════════════════════════════════════════════════════

def build_pipeline():
    from validator_pipeline import ValidatorPipeline
    from quality_validator import QualityValidator
    from consistency_validator import ConsistencyValidator
    from v8_trajectory_validator import TrajectoryValidator
    from v9_detection_validator import DetectionValidator
    from failure_buffer import FailureBuffer
    s3 = DetectionValidator(model_path=str(ROOT / "0-model" / "yolov8x.pt"),
                            device="cuda:0")
    return ValidatorPipeline(
        s0=QualityValidator(), s1=ConsistencyValidator(),
        s2=TrajectoryValidator(), s3=s3,
        failure_buffer=FailureBuffer(path=str(HERE / "failure_log.jsonl"),
                                     threshold=50))


def _gid_of(sample_id: str) -> str:
    """从 sample_id 反推 gid。

    harness.generate_batch() 不回传 gid（其条目 schema 里没有该字段），
    因此 score_records 拿到的 e["gid"] 恒为 None。若不还原，
    `accepted.setdefault(None, x)` 会把整批已接受样本塌缩成 1 条，
    且 status 字典键全为 None 导致下一轮重试名单永远不收敛。
    sample_id 形如 "k{cycle}_{i:04d}_r{rnd}" → gid 为 "k{cycle}_{i:04d}"。
    """
    return sample_id.rsplit("_r", 1)[0]


def score_records(pipe, cycle_dir: Path, entries: list) -> list[dict]:
    out = []
    for e in entries:
        s = to_validator_sample(e, cycle_dir)
        r = pipe.validate(s)
        H, W = s["rgb"].shape[:2]
        rec = {
            "sample_id": e["sample_id"],
            "gid": e.get("gid") or _gid_of(e["sample_id"]),
            "distance": e["distance"], "weather": e["weather"],
            "time_of_day": e["time_of_day"], "scene": e["scene"],
            "passed": bool(r.passed), "failure_code": r.failure_code,
            "score": round(float(r.total_score), 4),
            "attempt_seed": e.get("gen_seed"),
        }
        if e.get("bbox"):
            al = compute_alignment(np.asarray(e["bbox"], dtype=np.float64), W, H,
                                   e["nu"], e["nv"], float(e["target_px"]))
            rec["pos_err_px"] = round(float(al.get("pos_err_px", np.nan)), 3)
            rec["iou"] = round(float(al.get("iou", np.nan)), 4)
        rec["brisque"] = round(float(brisque_score(s["rgb"])), 2)
        out.append(rec)
    return out


# ════════════════════════════════════════════════════════════════════════
# 单 cycle：带拒绝采样的多轮生成
# ════════════════════════════════════════════════════════════════════════

def run_cycle(engine, pipe, arm: str, items: list, cdir: Path,
              max_retries: int, cycle: int, predictor, seed_base: int,
              skip_cnet: bool, retry_filter=None, retry_stats=None) -> dict:
    """round 0 = 全部目标点；后续 round 只重试上一轮失败的。

    A3 的差异：重试预算按预测 yield 分配——预测必失败的组不浪费重试额度。
    """
    pending = list(items)
    attempts = 0
    accepted: dict[str, dict] = {}
    round_log = []
    all_scored: list[dict] = []
    t0 = time.time()

    for rnd in range(max_retries + 1):
        if not pending:
            break
        batch = []
        for i, it in enumerate(pending):
            b = dict(it)
            b["sample_id"] = f"{it['gid']}_r{rnd}"
            b["trajectory"] = [dict(it["trajectory"][0])]
            batch.append(b)

        # 每轮换 appearance seed → 同一"目标点"但无人机外观不同（拒绝采样）
        prev = engine.override_gen_seed
        engine.override_gen_seed = int(seed_base + cycle * 1_000_003 + rnd * 7_919)
        try:
            entries = harness.generate_batch(
                engine, batch, cdir, skip_cnet=skip_cnet, flush_every=10,
                start_session=100000 + cycle * 10_000 + rnd * 1_000)
        finally:
            engine.override_gen_seed = prev
        attempts += len(entries)

        scored = score_records(pipe, cdir, entries)
        for x in scored:
            x["round"] = rnd
        all_scored.extend(scored)
        if retry_stats is not None and rnd > 0:
            prev_code = {x["gid"]: x["failure_code"] for x in all_scored if x["round"] == rnd - 1}
            for x in scored:
                retry_stats.update(prev_code.get(x["gid"]), x["distance"], x["passed"])
        ok = [x for x in scored if x["passed"]]
        bad = [x for x in scored if not x["passed"]]
        for x in ok:
            accepted.setdefault(x["gid"], x)

        round_log.append({
            "round": rnd, "attempts": len(entries),
            "passed": len(ok), "failed": len(bad),
            "pass_rate": round(len(ok) / max(len(entries), 1), 4),
            "failure_hist": dict(Counter(x["failure_code"] or "PASS" for x in scored)),
        })
        print(f"  [cycle {cycle}] round {rnd}: {len(entries)} attempts → "
              f"{len(ok)} pass ({len(ok)/max(len(entries),1)*100:.1f}%)",
              flush=True)

        # 下一轮要重试谁。
        # 注意：status 的键必须是 sample_id（形如 k0_0001_r0），不能是 gid。
        # 2026-11-30 修复：此处原为 {x["gid"]: x}，而查找用的是 f"{gid}_r{rnd}"，
        # 两把键永远对不上，pending 从未被过滤 → 每轮都把全部目标点重跑一遍。
        # 所有 2026-11-30 之前归档的 run（out_B_A2 / out_B_A3）因此是
        # best-of-(max_retries+1) 独立抽样，而非“只重试失败点”。
        # 论文中的 A2/A3 数字来自这些归档 run，不得用本修复后的行为去解释。
        status = {x["sample_id"]: x for x in scored}
        pending = [it for it in pending
                   if not status.get(f"{it['gid']}_r{rnd}", {}).get("passed", False)]

        # A4：失败码驱动——只重试「换种子可能改变结果」的失败（V6/V7 背景/条件决定，放弃）
        if retry_filter is not None and pending and rnd < max_retries:
            before = len(pending)
            if retry_stats is not None:
                pending = [it for it in pending
                           if retry_stats.decide(status.get(f"{it['gid']}_r{rnd}", {}).get("failure_code"),
                                                 it["distance"])]
            else:
                pending = [it for it in pending
                           if retry_filter(status.get(f"{it['gid']}_r{rnd}", {}).get("failure_code"))]
            if len(pending) < before:
                print(f"  [cycle {cycle}] A4 retry filter: {before} → {len(pending)}", flush=True)

        # A3：按预测 yield 裁剪重试名单（预测无望的不再浪费 GPU）
        if arm == "A3" and predictor is not None and predictor.model is not None \
                and pending and rnd < max_retries:
            p = predictor.prob(pending)
            keep = [it for it, pi in zip(pending, p) if pi >= 0.15]
            if keep and len(keep) < len(pending):
                print(f"  [cycle {cycle}] A3 curriculum: retry set "
                      f"{len(pending)} → {len(keep)} (预测无望者放弃)", flush=True)
                pending = keep
            elif not keep:
                pending = pending[: max(1, len(pending) // 3)]

    gen_sec = time.time() - t0
    acc = list(accepted.values())
    res = {
        "cycle": cycle,
        "n_targets": len(items),
        "attempts": attempts,
        "n_accepted": len(acc),
        "yield_per_attempt": round(len(acc) / max(attempts, 1), 4),
        "acceptance_over_targets": round(len(acc) / max(len(items), 1), 4),
        "gen_sec": round(gen_sec, 1),
        "sec_per_accepted": round(gen_sec / max(len(acc), 1), 1),
        "rounds": round_log,
        "per_sample": all_scored,
    }
    if acc:
        res["brisque_mean"] = round(float(np.mean([x["brisque"] for x in acc])), 2)
        res["iou_mean"] = round(float(np.mean([x["iou"] for x in acc if x.get("iou")])), 4)
        res["failure_hist_accepted"] = None
    return res


# ════════════════════════════════════════════════════════════════════════
# 主
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A2U", "A4", "A4L", "A1G"])
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--per-cycle", type=int, default=60)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-cnet", action="store_true")
    a = ap.parse_args()

    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    max_retries = 0 if a.arm in ("A1", "A1G") else a.max_retries

    print(f"[B] arm={a.arm} cycles={a.cycles} per_cycle={a.per_cycle} "
          f"max_retries={max_retries}", flush=True)
    engine = harness.load_engine()
    pipe = build_pipeline()

    gate, retry_filter, retry_stats = None, None, None
    if a.arm in ("A4", "A4L", "A1G"):
        from v2_bg_gate import BackgroundGate
        from loop.retry_policy import should_retry
        # 与 V6 共用同一打分器实例 → 同一度量；阈值同步 θ_brisque
        gate = BackgroundGate(scorer=pipe.s0.rgb.brisque_score,
                              thr=pipe.get_thresholds()["brisque_thr"], margin=1.0)
        retry_filter = should_retry if a.arm in ("A4", "A4L") else None
        if a.arm == "A4L":
            from loop.retry_policy import RetryStats
            retry_stats = RetryStats(tau=float(os.environ.get("CDFF_RETRY_TAU", "0.35")))

    weights = uniform_weights()
    used_bg: set = set()
    rng = random.Random(a.seed)
    predictor = YieldPredictor() if a.arm == "A3" else None
    hist: list[dict] = []

    curve = {"arm": a.arm, "cycles": a.cycles, "per_cycle": a.per_cycle,
             "max_retries": max_retries, "seed": a.seed, "results": [],
             "note": ("A2/A3 接受的样本经过验证器筛选，分布 ≠ 生成器原始输出分布；"
                      "这是拒绝采样的固有选择偏差，论文须写明。"
                      "【S9 循环论证】验证器末级为 DetectionValidator(YOLOv8x, conf_thr=0.25)，"
                      "判定规则为「存在未检测到的 GT 即 FAIL」。A1 实测 S9_UNDETECTABLE 占失败"
                      "总数约 70%，即闭环信号主要由「该图能否被 YOLOv8x 检出」驱动，"
                      "而非通用图像质量。因此："
                      "(a) 本组数据不得用于评估或报告 YOLOv8x 及其同族模型的召回率，"
                      "否则构成验证器与评测器同一的循环论证；"
                      "(b) 下游检测可用性只能以留出的真实数据评估（见 4.5.8 节）；"
                      "(c) 论文表述应说明闭环优化的是「面向既定检测器的可检出性」，"
                      "不可泛化为「生成质量提升」。")}

    for k in range(a.cycles):
        cdir = out / f"cycle_{k}"
        cdir.mkdir(parents=True, exist_ok=True)
        w_used = dict(weights)
        items = plan_cycle(weights, a.per_cycle, rng, used_bg, k)
        print(f"[B] cycle {k}: {len(items)} targets", flush=True)

        gate_log = None
        if gate is not None:
            # V2 背景闸门：同一场景内重抽背景，直到过闸（上限 30 次；仍不过则保留并记账）
            tg = time.time()
            n_chk = n_rej = n_stuck = 0
            for it in items:
                for _ in range(30):
                    n_chk += 1
                    r = gate.check(it["background"])
                    if r.ok:
                        break
                    n_rej += 1
                    it["background"] = _pick_bg(it["scene"], rng, used_bg)
                else:
                    n_stuck += 1
            gate_log = {"checked": n_chk, "rejected": n_rej, "stuck": n_stuck,
                        "thr": gate.thr - gate.margin, "sec": round(time.time() - tg, 1)}
            print(f"  [cycle {k}] V2 bg gate: {gate_log}", flush=True)

        res = run_cycle(engine, pipe, a.arm, items, cdir, max_retries, k,
                        predictor, a.seed * 99991, a.skip_cnet,
                        retry_filter=retry_filter, retry_stats=retry_stats)
        if retry_stats is not None:
            res["retry_stats"] = retry_stats.snapshot()
        if gate_log is not None:
            res["bg_gate"] = gate_log
            # 算力口径：闸门耗时计入每接受样本成本
            res["sec_per_accepted_incl_gate"] = round(
                (res["gen_sec"] + gate_log["sec"]) / max(res["n_accepted"], 1), 1)
        res["weights_used"] = {f"{s[0]}|{s[1]}": round(v, 5) for s, v in w_used.items()}

        # ── 反馈：累积历史 → 训练预测器（A3）+ 重分配采样权重（A2/A3）──
        ps = res.pop("per_sample")
        # 升级：逐样本评分落盘（仅日志，不参与任何计算；供 C 线 θmax 标定 / 失败码统计）
        with open(cdir / "scored.jsonl", "w", encoding="utf-8") as f:
            for x in ps:
                f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        hist.extend(ps)
        r0 = [x for x in ps if x.get("round") == 0]
        per_stratum = defaultdict(lambda: [0, 0])
        for x in r0:
            st = (x["distance"], x["weather"])
            per_stratum[st][1] += 1
            per_stratum[st][0] += int(x["passed"])
        res["round0_pass_rate"] = round(
            sum(1 for x in r0 if x["passed"]) / max(len(r0), 1), 4)
        res["round0_failure_hist"] = dict(Counter(
            x["failure_code"] or "PASS" for x in r0))

        if predictor is not None and a.arm == "A3":
            before = predictor.n_train
            predictor.fit(hist, [int(x["passed"]) for x in hist])
            if predictor.n_train != before:
                print(f"  [cycle {k}] yield predictor trained on "
                      f"{predictor.n_train} samples", flush=True)

        # 每个分层的阶段失败直方图，仅供 CDFF_ALLOC_MODE=failure 使用；
        # 默认 rate 模式下 reallocate 完全不读它，结果与历史完全一致。
        fail_hist = defaultdict(Counter)
        for x in r0:
            if not x.get("passed"):
                fail_hist[(x["distance"], x["weather"])][x.get("failure_code") or "UNKNOWN"] += 1

        if a.arm in ("A2", "A3"):
            weights = reallocate(weights, dict(per_stratum),
                                 fail_hist=dict(fail_hist))
        else:
            weights = uniform_weights()

        curve["results"].append(res)
        cum_att = sum(x["attempts"] for x in curve["results"])
        cum_acc = sum(x["n_accepted"] for x in curve["results"])
        curve["cumulative"] = {"attempts": cum_att, "accepted": cum_acc,
                               "yield": round(cum_acc / max(cum_att, 1), 4)}
        (out / "curve.json").write_text(
            json.dumps(curve, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[B] cycle {k}: accepted {res['n_accepted']}/{res['n_targets']} "
              f"attempts={res['attempts']} yield={res['yield_per_attempt']} "
              f"{res['sec_per_accepted']}s/样本", flush=True)
        print(f"[B] cumulative: {cum_acc} accepted / {cum_att} attempts "
              f"= {curve['cumulative']['yield']}", flush=True)

    print(f"[B] done → {out/'curve.json'}", flush=True)


if __name__ == "__main__":
    main()
