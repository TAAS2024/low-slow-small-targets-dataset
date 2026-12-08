#!/usr/bin/env python3
"""
closed_loop_driver.py — 新一轮架构升级：L0–L4 全层闭环（B 线 + C 线）
=====================================================================
与 loop_driver.py（V23 的 A1/A2/A3，原样保留可复现）的区别：

  cycle k:
    ① θ_k = ratchet.step(k, 上一轮接受率)          → pipe.set_thresholds(θ_k)   [C, L4]
    ② 探针集（固定目标点+固定种子）用当前 G 渲染、V(θ0) 判、裁判 CLIP 打分  [B, guard]
    ③ 反馈集：plan_cycle(π_k) → 生成（V4 原图闸门有界重抽）→ V(θ_k) 判 → 失败重试 [L1, L2]
    ④ router：每条记录 failure_code → fix_action                               [D1]
    ⑤ param_controller：PARAM/BACKGROUND 失败 → 回写下一轮各距离档重绘强度/背景排除 [L3a]
    ⑥ fine_tuner：通过样本（三道门）入正样本池；池满 → 续训 LoRA → weight_swap    [L3b]
       下一 cycle 的探针结果出来后 heldout_guard 判定：HACKING/REGRESS → rollback
    ⑦ Φ：π_{k+1} = reallocate(π_k, mode=failure, 失败码已规范化)               [L1]

探针集永远用 θ0 判（不随棘轮变），所以「探针通过率」只反映生成器变化。
所有改动的可追溯字段：manifest 里的 adapter_hash / fix_params_version /
blend_strength / gen_seed_used / raw_gate_log；cycle 级写 curve.json。

用法
----
  python3 closed_loop_driver.py --cycles 6 --per-cycle 60 --out out_C_closed_v1
  --no-finetune / --no-ratchet / --no-params / --no-rawgate  逐项消融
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
sys.path.insert(0, str(HERE))
import loop_driver as LD  # noqa: E402  (同时完成 sys.path 设置)

WS = LD.WS
for p in (str(WS), str(WS / "loop")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import harness  # noqa: E402
import lss_paths  # noqa: E402
from loop import router, param_controller as PC  # noqa: E402
from loop.heldout_guard import (HeldoutGuard, HeldoutJudge, CycleStat,  # noqa: E402
                                rebuild_composite, GuardVerdict)
from loop.ratchet import Ratchet  # noqa: E402
from loop.fine_tuner import FineTuner  # noqa: E402
from loop import weight_swap  # noqa: E402

GEN_PROMPT_DEFAULT = None  # 延迟取自 lora_inpainter_v7.build_gen_prompt


# ════════════════════════════════════════════════════════════════════
# 探针集（hold set）
# ════════════════════════════════════════════════════════════════════

def make_probe(n: int, seed: int) -> list[dict]:
    """固定的 n 个目标点：距离 8 档 × 天气轮转，背景固定，种子固定。永不进 Φ / 微调池。"""
    rng = random.Random(10_000 + seed)
    items = []
    for i in range(n):
        dist = LD.DIST_BINS[i % len(LD.DIST_BINS)]
        weather = LD.WEATHERS[(i // len(LD.DIST_BINS)) % len(LD.WEATHERS)]
        scene = harness.SCENES[(i * 7) % len(harness.SCENES)]
        files = harness.pool_for(scene)
        it = {"scene": scene, "background": str(files[rng.randrange(len(files))]),
              "time_of_day": harness.TIMES[i % len(harness.TIMES)], "weather": weather,
              "distance": dist, "action": "hover",
              "norm_u": round(rng.uniform(0.15, 0.85), 4), "norm_v": round(rng.uniform(0.12, 0.65), 4),
              "probe_seed": 50_000 + i * 131}
        it["trajectory"] = [{"t": 0, "action": "hover", "distance": dist,
                             "norm_u": it["norm_u"], "norm_v": it["norm_v"]}]
        it["gid"] = f"probe_{i:03d}"
        items.append(it)
    return items


# ════════════════════════════════════════════════════════════════════
# 生成 + 判定 + 裁判
# ════════════════════════════════════════════════════════════════════

def apply_params(items: list[dict], ps: PC.ParamState | None) -> None:
    for it in items:
        if ps is not None:
            it["blend_strength"] = ps.strength(it["distance"])
            it["fix_params_version"] = ps.version


def gen_and_score(engine, pipe, judge, items, cdir, rnd_tag, seed_fn, start_session):
    """逐条生成（每条可有自己的种子），打分。返回 scored 记录列表。"""
    scored = []
    for j, it in enumerate(items):
        b = dict(it)
        b["sample_id"] = f"{it['gid']}_{rnd_tag}"
        b["trajectory"] = [dict(it["trajectory"][0])]
        engine.override_gen_seed = int(seed_fn(it))
        try:
            ents = harness.generate_batch(engine, [b], cdir, flush_every=1,
                                          start_session=start_session + j)
        finally:
            engine.override_gen_seed = None
        if not ents:
            continue
        e = ents[0]
        rec = LD.score_records(pipe, cdir, [e])[0]
        rec.update({k: e.get(k) for k in ("target_px", "gen_seed_used", "raw_gate_log",
                                         "blend_strength", "adapter_hash", "fix_params_version",
                                         "background")})
        rec["stage"] = router.stage_of(rec["failure_code"])
        rec["fix_action"] = router.route(rec["failure_code"], rec).value
        rec["raw_path"] = str(cdir / e["drone_raw"]) if e.get("drone_raw") else None
        if judge is not None and e.get("bbox"):
            fin = np.array(Image.open(cdir / e["rgb"]).convert("RGB"))
            comp = rebuild_composite(cdir / "samples" / e["sample_id"], e["bbox"])
            rec.update(judge.score_sample(fin, e["bbox"], comp))
        scored.append(rec)
    return scored


# ════════════════════════════════════════════════════════════════════
# 主
# ════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--per-cycle", type=int, default=60)
    ap.add_argument("--probe", type=int, default=24)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-finetune", action="store_true")
    ap.add_argument("--no-ratchet", action="store_true")
    ap.add_argument("--no-params", action="store_true")
    ap.add_argument("--no-rawgate", action="store_true")
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--ft-min-pos", type=int, default=40)
    ap.add_argument("--k1", type=int, default=2)
    ap.add_argument("--k2", type=int, default=5)
    a = ap.parse_args()

    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"[C] closed loop → {out}", flush=True)

    # ── 生成端 ──
    engine = harness.load_engine()
    inp = engine.inp
    if not a.no_rawgate:
        from v4_raw_gate import RawGate
        inp.raw_gate = RawGate.from_pretrained()
        inp.raw_gate_tries = 4
    from lora_inpainter_v7 import build_gen_prompt
    slot = weight_swap._slot(engine)
    engine.adapter_hash = slot.current_hash

    # ── 校验端（V）与独立裁判 ──
    pipe = LD.build_pipeline()
    theta0 = pipe.get_thresholds()
    judge = HeldoutJudge(lss_paths.MODEL_DIR / "clip-vit-large-patch14")
    guard = HeldoutGuard(delta=0.05, window=1, clip_eps=0.03, log_path=out / "guard.jsonl")

    # ── 棘轮：θmax 在 θ0 基础上的温和收紧（由 calibrate_theta_max 在 A1_v2 上实测，见 RESULTS）──
    theta_max_path = HERE / "_reports" / "theta_max.json"
    theta_max = (json.loads(theta_max_path.read_text()) if theta_max_path.exists()
                 else {**theta0, "brisque_thr": theta0["brisque_thr"] - 5.0,
                       "conf_thr": theta0["conf_thr"] + 0.05})
    theta_max = {k: theta_max.get(k, v) for k, v in theta0.items()}
    ratchet = None if a.no_ratchet else Ratchet(theta0, theta_max, k1=a.k1, k2=a.k2,
                                                log_path=str(out / "ratchet.jsonl"))
    ps = None if a.no_params else PC.ParamState()
    tuner = None if a.no_finetune else FineTuner(
        base_adapter=slot.current_path, out_dir=out / "adapters",
        replay_dirs=[(lss_paths.PROJECT_ROOT / "0-database" / "kohya_dataset"
                      / "11_drn3_pocket_uav" / "10_Pocket_UAV", 1)],
        steps=a.ft_steps, min_pos=a.ft_min_pos, seed=a.seed)

    probe = make_probe(a.probe, a.seed)
    weights = LD.uniform_weights()
    used_bg: set = set()
    rng = random.Random(a.seed)
    curve = {"config": vars(a), "theta0": theta0, "theta_max": theta_max, "results": []}
    pending_swap = None          # (prev_stat, meta) 等下一轮探针来裁决
    prev_accept = None
    accepted_ref: CycleStat | None = None

    for k in range(a.cycles):
        cdir = out / f"cycle_{k}"
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        res = {"cycle": k, "adapter_hash": slot.current_hash,
               "params": ps.as_dict() if ps else None}

        # ① 棘轮
        if ratchet:
            th = ratchet.step(k, prev_accept)
            res["theta"] = th
            res["ratchet_event"] = ratchet.history[-1]["event"]
        else:
            th = theta0

        # ② 探针（θ0 判）
        pipe.set_thresholds(theta0)
        apply_params(probe, ps)
        pr = gen_and_score(engine, pipe, judge, probe, cdir, "probe",
                           lambda it: it["probe_seed"], 300_000 + k * 1_000)
        v_hold = float(np.mean([x["passed"] for x in pr])) if pr else 0.0
        clip_hold = float(np.mean([x.get("clip_drone", 0) for x in pr])) if pr else 0.0
        fid = [x["fidelity"] for x in pr if x.get("fidelity") is not None]
        res["probe"] = {"pass_rate": round(v_hold, 4), "clip_drone": round(clip_hold, 4),
                        "fidelity": round(float(np.mean(fid)), 4) if fid else None,
                        "stage_hist": dict(Counter(x["stage"] for x in pr))}
        print(f"[C] cycle {k} probe: V_hold={v_hold:.3f} clip={clip_hold:.3f}", flush=True)

        # ③ 反馈集（θ_k 判；失败重试）
        pipe.set_thresholds(th)
        items = LD.plan_cycle(weights, a.per_cycle, rng, used_bg, k)
        if ps:   # 背景排除队列
            for it in items:
                tries = 0
                while it["background"] in ps.bg_exclude and tries < 20:
                    it["background"] = LD._pick_bg(it["scene"], rng, used_bg)
                    tries += 1
        apply_params(items, ps)
        pending, acc, all_scored, attempts = list(items), {}, [], 0
        for rnd in range(a.max_retries + 1):
            if not pending:
                break
            sc = gen_and_score(engine, pipe, judge, pending, cdir, f"r{rnd}",
                               lambda it, r=rnd: a.seed * 99991 + k * 1_000_003 + r * 7_919
                               + int(it["gid"].split("_")[1]) * 13,
                               100_000 + k * 10_000 + rnd * 1_000)
            for x in sc:
                x["round"] = rnd
            attempts += len(sc)
            all_scored.extend(sc)
            ok_g = {x["gid"] for x in sc if x["passed"]}
            for x in sc:
                if x["passed"]:
                    acc.setdefault(x["gid"], x)
            pending = [it for it in pending if it["gid"] not in ok_g]
            print(f"  [cycle {k}] round {rnd}: {len(sc)} → {len(ok_g)} pass", flush=True)

        r0 = [x for x in all_scored if x["round"] == 0]
        v_in = float(np.mean([x["passed"] for x in r0])) if r0 else 0.0
        prev_accept = v_in
        res.update({
            "n_targets": len(items), "attempts": attempts, "n_accepted": len(acc),
            "acceptance_over_targets": round(len(acc) / max(len(items), 1), 4),
            "yield_per_attempt": round(len(acc) / max(attempts, 1), 4),
            "round0_pass_rate": round(v_in, 4),
            "round0_stage_hist": dict(Counter(x["stage"] for x in r0)),
            "round0_action_hist": router.summarize(r0),
            "clip_drone_accepted": round(float(np.mean([x.get("clip_drone", 0) for x in acc.values()])), 4) if acc else None,
            "raw_gate_rejects": sum(sum(1 for g in (x.get("raw_gate_log") or []) if not g["ok"]) for x in all_scored),
            "weights_used": {f"{s[0]}|{s[1]}": round(v, 5) for s, v in weights.items()},
        })

        # ⑥a 守门：裁决上一轮的权重替换
        stat = CycleStat(k, v_in, v_hold, clip_hold, res["probe"]["fidelity"], slot.current_hash,
                         res["params"] or {})
        guard.add(stat)
        if pending_swap is not None:
            dec = guard.judge(ref=accepted_ref)
            res["guard"] = dec.to_dict()
            meta_path = pending_swap
            if HeldoutGuard.must_rollback(dec):
                prev = weight_swap.rollback(engine)
                engine.adapter_hash = slot.current_hash
                res["guard"]["action"] = f"rollback → {prev}"
                (out / "logs").mkdir(exist_ok=True)
                (out / "logs" / f"rollback_c{k}_{dec.verdict.value}.json").write_text(
                    json.dumps({"cycle": k, **dec.to_dict(), "restored": prev}, indent=1))
            else:
                tuner.commit(slot.current_path)
                accepted_ref = stat
                res["guard"]["action"] = "keep"
            pending_swap = None
            print(f"[C] cycle {k} guard: {res['guard']}", flush=True)
        elif accepted_ref is None:
            accepted_ref = stat

        # ⑤ 参数回写
        if ps:
            PC.update(ps, r0, LD.DIST_BINS)
            ps.save(out / "param_state.json")
            res["param_update"] = ps.log[-1]

        # ⑥b 正样本入池 + 续训
        if tuner:
            prompt = build_gen_prompt("afternoon")[0]
            n_new = 0
            for x in acc.values():
                if x.get("raw_path"):
                    n_new += tuner.offer(x, x["raw_path"], build_gen_prompt(x["time_of_day"])[0] or prompt)
            res["pos_pool"] = len(tuner.pool)
            if tuner.ready() and k < a.cycles - 1:
                print(f"[C] cycle {k}: fine-tune on {len(tuner.pool)} positives ...", flush=True)
                # 训练子进程要整张卡 + 再载一份 SD：生成管线必须**彻底释放**后重建。
                # 不能 .to("cpu")——7 GB RAM 接不住（12-02 冒烟 rc=137 的成因），
                # 且会拖走共享 vae/text_encoder（见 harness.load_engine 补丁 1 注释）。
                import gc
                import torch
                slot.detach()
                inp.unload()
                gc.collect()
                torch.cuda.empty_cache()
                meta, ft_err = None, None
                try:
                    meta = tuner.run(k)
                    res["finetune"] = {kk: meta[kk] for kk in ("n_pos", "new_hash", "steps", "train_sec", "pos_by_distance")}
                except Exception as e:  # 训练失败不终止闭环：本轮不换权重，记录原因
                    ft_err = f"{type(e).__name__}: {e}"
                    res["finetune"] = {"error": ft_err}
                    print(f"[C] cycle {k}: fine-tune FAILED → {ft_err}", flush=True)
                finally:
                    # 以「当前（未换）适配器」重建，保持 slot 的回滚栈语义不变
                    inp.lora_path = slot.current_path
                    inp.load()
                    slot.attach(inp.pipe_txt.unet)
                    torch.cuda.empty_cache()
                if meta is not None:
                    weight_swap.swap(engine, meta["new_adapter"])
                    engine.adapter_hash = slot.current_hash
                    pending_swap = meta["new_adapter"]

        # ⑦ Φ
        fail_hist = defaultdict(Counter)
        per_stratum = defaultdict(lambda: [0, 0])
        for x in r0:
            st = (x["distance"], x["weather"])
            per_stratum[st][1] += 1
            per_stratum[st][0] += int(x["passed"])
            if not x["passed"]:
                fail_hist[st][x["failure_code"] or "UNKNOWN"] += 1
        weights = LD.reallocate(weights, dict(per_stratum), mode="failure", fail_hist=dict(fail_hist))

        res["sec"] = round(time.time() - t0, 1)
        curve["results"].append(res)
        with open(out / "samples.jsonl", "a", encoding="utf-8") as f:
            for x in pr + all_scored:
                f.write(json.dumps({"cycle": k, **x}, ensure_ascii=False, default=str) + "\n")
        (out / "curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=1, default=str))
        print(f"[C] cycle {k}: acc {len(acc)}/{len(items)} att={attempts} "
              f"yield={res['yield_per_attempt']} r0={v_in:.3f} V_hold={v_hold:.3f} "
              f"clip={clip_hold:.3f} adapter={slot.current_hash} {res['sec']}s", flush=True)

    if ratchet:
        from loop.ratchet import save
        save(ratchet, out / "ratchet.json")
    print(f"[C] done → {out/'curve.json'}", flush=True)


if __name__ == "__main__":
    main()
